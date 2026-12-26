"""Generic training infrastructure: loss, dataset, dataloaders, and trainer."""

import contextlib
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.evaluation.metrics import metric_arrays
from src.shared.aggregate_targets import infer_position, predictions_to_fantasy_points
from src.shared.count_math import (
    _count_loss_inputs,
    _log1p_div_minus_one,
    _log_exprel,
    _nb2_zero_mass_terms,
)
from src.shared.position_config import DEFAULT_SELECTION_METRIC
from src.shared.utils import (
    amp_dtype,
    cuda_graph_enabled,
    cuda_graph_full_enabled,
    cuda_graph_opt_enabled,
)

SUPPORTED_HEAD_LOSSES = ("huber", "mse", "poisson_nll", "hurdle_negbin", "hurdle_poisson")
SELECTION_HISTORY_KEYS = {
    "fantasy_rmse_ppr": "val_fantasy_rmse_ppr",
    "weighted_rmse": "val_rmse_weighted",
    "weighted_mae": "val_mae_weighted",
}
_TRUE_ENV = {"1", "true", "yes", "on"}
_CUDA_GRAPH_RESTORE_BN_ENV = "FF_CUDA_GRAPH_RESTORE_BN"


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE_ENV


def _snapshot_batchnorm_state(module: nn.Module) -> list[tuple[nn.Module, dict[str, torch.Tensor]]]:
    """Clone BatchNorm running buffers so CUDA-graph warmup can be made symmetric."""
    snapshot: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
    for child in module.modules():
        if not isinstance(child, nn.modules.batchnorm._BatchNorm):
            continue
        state = {
            name: buf.detach().clone()
            for name in ("running_mean", "running_var", "num_batches_tracked")
            if (buf := getattr(child, name, None)) is not None
        }
        if state:
            snapshot.append((child, state))
    return snapshot


def _restore_batchnorm_state(
    snapshot: list[tuple[nn.Module, dict[str, torch.Tensor]]],
) -> None:
    for module, state in snapshot:
        for name, saved in state.items():
            getattr(module, name).copy_(saved)


def _optimizer_is_fused_capturable(optimizer) -> bool:
    """True iff every param group runs fused + capturable AdamW.

    The optimizer-tail CUDA graph (Lever A3, :class:`_GraphedFullStep`) bakes
    the AdamW step; ``capturable=True`` keeps its step counter + LR on-device so
    the step is graph-safe, and ``fused=True`` collapses the update to one
    kernel. ``_run_nn_training`` sets both together under the same A3 gate; this
    is the trainer-side defensive precondition so a non-capturable optimizer
    never reaches capture.
    """
    groups = getattr(optimizer, "param_groups", None)
    if not groups:
        return False
    return all(g.get("fused") and g.get("capturable") for g in groups)


def _stirling_correction(x: torch.Tensor) -> torch.Tensor:
    """Six Bernoulli terms; callers shift gamma arguments to at least nine."""
    inv = x.reciprocal()
    sq = inv.square()
    return inv * (
        1 / 12
        + sq * (-1 / 360 + sq * (1 / 1260 + sq * (-1 / 1680 + sq * (1 / 1188 - sq * 691 / 360360))))
    )


def _nb2_log_positive_ratio(
    y: torch.Tensor, mu: torch.Tensor, log_alpha: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    """Log(P_NB(y)/P_NB(1)) without subtracting nearly equal lgamma values.

    Write the gamma ratio as Gamma(b+n)/Gamma(b), b=1+1/alpha,
    n=y-1. Eight recurrence shifts put both arguments >= 9, where the
    six-term Stirling remainder is below 4e-15. Expand their difference
    with log1p before evaluation. The shift count is numerical precision,
    not a bound on y; this has fixed tensor shapes for capture and vmap.
    """
    beta = torch.exp(-log_alpha)
    base = 1 + beta
    shifted = base + 8
    n = y - 1
    q = n / shifted
    remainder = n * _log1p_div_minus_one(q) + (n - 0.5) * torch.log1p(q)
    remainder = remainder + _stirling_correction(shifted + n) - _stirling_correction(shifted)
    offsets = torch.arange(8, device=mu.device, dtype=mu.dtype)
    recurrence = torch.log1p(n.unsqueeze(-1) / (base.unsqueeze(-1) + offsets)).sum(-1)

    log_mu = mu.log()
    log_alpha_mu = log_alpha + log_mu
    log_p = -torch.logaddexp(torch.zeros_like(log_alpha_mu), -log_alpha_mu)
    # Combine log(9+1/alpha) + log(alpha*mu/(1+alpha*mu)) analytically
    # near the Poisson limit, so log(alpha) cannot cancel its own gradient.
    poisson_limit = (
        log_mu - r + torch.logaddexp(torch.zeros_like(log_alpha), log_alpha + math.log(9))
    )
    combined = torch.where(beta >= 1, poisson_limit, shifted.log() + log_p)
    return n * combined + remainder - recurrence - torch.lgamma(y + 1)


def _nb2_log_prob(
    y: torch.Tensor, mu: torch.Tensor, log_alpha: torch.Tensor, *, truncated: bool
) -> torch.Tensor:
    mu, log_alpha, r, z = _nb2_zero_mass_terms(mu, log_alpha, alpha_already_clamped=not truncated)
    safe_y = torch.where(y > 0, y, torch.ones_like(y))
    # P1 | Y>0 = exprel(-r) / exprel(z). This avoids both
    # subtraction of P0 from one and cancellation of 1/mu gradients.
    log_p1 = _log_exprel(-r) - _log_exprel(z) if truncated else mu.log() - r - z
    positive = log_p1 + _nb2_log_positive_ratio(safe_y, mu, log_alpha, r)
    # Missing counts stay missing. Negative counts have no probability mass,
    # and only an actual zero in the ordinary NB distribution contributes P0.
    nonpositive = torch.where(y.isnan(), y, -torch.inf)
    if not truncated:
        nonpositive = torch.where(y == 0, -z, nonpositive)
    return torch.where(y > 0, positive, nonpositive)


def negbin2_log_prob(y: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Log-pmf of NB-2: mean ``mu``, ``var = mu + alpha*mu^2``; supports y=0."""
    y, mu, alpha = _count_loss_inputs(y, mu, alpha)
    return _nb2_log_prob(y, mu, alpha.clamp_min(1e-6).log(), truncated=False)


def ztnb2_log_prob(y: torch.Tensor, mu: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    """Zero-truncated NB-2 log-pmf. Only valid for ``y >= 1``.

    ``log P(Y=k | Y>0, mu, alpha) = log P_NB(k) - log(1 - P_NB(0))``.
    """
    y, mu, log_alpha = _count_loss_inputs(y, mu, log_alpha)
    return _nb2_log_prob(y, mu, log_alpha, truncated=True)


def ztp_log_prob(y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Zero-truncated Poisson log-pmf. Only valid for ``y >= 1``.

    ``log P(Y=k | Y>0, mu) = k*log(mu) - mu - lgamma(k+1) - log(1 - exp(-mu))``.
    Mirrors ztnb2 but without the dispersion parameter — appropriate when
    empirical var/mean ≈ 1 (e.g. RB rushing_tds ≈ 1.16, fumbles_lost ≈ 1.01).
    """
    y, mu = _count_loss_inputs(y, mu)
    mu = mu.clamp_min(1e-10)
    safe_y = torch.where(y > 0, y, torch.ones_like(y))
    # P1 | Y>0 = 1/exprel(mu); higher counts differ by mu**(y-1)/y!.
    log_p = -_log_exprel(mu) + (safe_y - 1) * mu.log() - torch.lgamma(safe_y + 1)
    return torch.where(y > 0, log_p, torch.full_like(log_p, float("-inf")))


def hurdle_negbin_value_loss(preds: dict, targets: dict, name: str) -> torch.Tensor:
    """Zero-truncated NB-2 NLL on positive samples, scaled by fraction positive.

    The gate component (BCE on ``y > 0``) is emitted separately by
    ``MultiTargetLoss`` via its ``gated_targets`` loop, so this function only
    returns the conditional-value contribution. Scaling by ``frac_pos`` makes
    the magnitude directly comparable to the full-batch Huber/Poisson losses
    on neighbouring heads (same per-sample basis over the batch of N).

    Requires ``preds[f"{name}_value_mu"]`` and ``preds[f"{name}_value_log_alpha"]``.
    """
    y = targets[name]
    mu = preds[f"{name}_value_mu"]
    log_alpha = preds[f"{name}_value_log_alpha"]
    pos_mask = y > 0
    if pos_mask.any():
        ztnb_nll = -ztnb2_log_prob(y[pos_mask], mu[pos_mask], log_alpha[pos_mask]).mean()
        frac_pos = pos_mask.float().mean()
        return frac_pos * ztnb_nll
    return torch.zeros((), device=y.device, dtype=y.dtype)


def hurdle_poisson_value_loss(preds: dict, targets: dict, name: str) -> torch.Tensor:
    """Zero-truncated Poisson NLL on positives, scaled by fraction positive.

    Mirrors ``hurdle_negbin_value_loss`` but uses ZTP (no dispersion). Gate
    component (BCE on ``y > 0``) is added separately via
    ``MultiTargetLoss.gated_targets``. Requires ``preds[f"{name}_value_mu"]``;
    ``log_alpha`` is unused (GatedHead emits it regardless but ZTP ignores it).
    """
    y = targets[name]
    mu = preds[f"{name}_value_mu"]
    pos_mask = y > 0
    if pos_mask.any():
        ztp_nll = -ztp_log_prob(y[pos_mask], mu[pos_mask]).mean()
        frac_pos = pos_mask.float().mean()
        return frac_pos * ztp_nll
    return torch.zeros((), device=y.device, dtype=y.dtype)


def hurdle_negbin_value_loss_capturable(preds: dict, targets: dict, name: str) -> torch.Tensor:
    """Branch-free ``hurdle_negbin_value_loss`` for CUDA-graph capture.

    The branchy original's ``if pos_mask.any():`` is a host-side, data-
    dependent branch — it forces a GPU→CPU sync AND aborts graph capture.
    Algebraic identity used here:
    ``frac_pos * mean_over_pos(nll) == masked_nll_sum / N``, and the
    no-positives case degenerates to the same 0. Masked-out lanes are fed
    ``y=1`` substitutes so the log-prob stays finite before the mask zeroes
    it (``0 * inf`` would poison the sum).
    """
    y = targets[name]
    mu = preds[f"{name}_value_mu"]
    log_alpha = preds[f"{name}_value_log_alpha"]
    mask = (y > 0).to(y.dtype)
    y_safe = torch.where(y > 0, y, torch.ones_like(y))
    log_prob = ztnb2_log_prob(y_safe, mu, log_alpha)
    return -(log_prob * mask).sum() / y.shape[0]


def hurdle_poisson_value_loss_capturable(preds: dict, targets: dict, name: str) -> torch.Tensor:
    """Branch-free ``hurdle_poisson_value_loss`` — same identity as
    :func:`hurdle_negbin_value_loss_capturable`, ZTP value family."""
    y = targets[name]
    mu = preds[f"{name}_value_mu"]
    mask = (y > 0).to(y.dtype)
    y_safe = torch.where(y > 0, y, torch.ones_like(y))
    log_prob = ztp_log_prob(y_safe, mu)
    return -(log_prob * mask).sum() / y.shape[0]


class MultiTargetLoss(nn.Module):
    """Per-head dispatchable loss for a multi-head network.

    Each target is assigned a loss family via ``head_losses[name]``; supported
    values are in ``SUPPORTED_HEAD_LOSSES``:
      - ``"huber"`` — standard Huber loss with per-target delta.
      - ``"mse"`` — plain ``MSELoss`` (squared error). Unlike Huber it does not
        cap large-residual gradients, so it chases the heavy upper tail (elite
        weeks) instead of shrinking toward the mean; ``huber_deltas`` is ignored
        for these heads. Pair with a per-target ``loss_weights`` of ``1/delta``
        (gradient-matched to the old ``2/delta`` Huber weighting at the
        characteristic error) so the head does not dominate the combined loss.
      - ``"poisson_nll"`` — ``PoissonNLLLoss(log_input=False)``. Treats the head
        output as the rate lambda directly; requires a non-negative clamp on
        that head (``MultiHeadNet`` provides this via ``non_negative_targets``).
      - ``"hurdle_negbin"`` — zero-truncated NB-2 NLL on positives only (value
        component). The gate component (BCE on ``y>0``) is added through the
        ``gated_targets`` mechanism. Requires the target's head to emit
        ``{name}_gate_logit``, ``{name}_value_mu``, and ``{name}_value_log_alpha``
        in the prediction dict — ``GatedHead`` does this.
      - ``"hurdle_poisson"`` — same hurdle structure as ``hurdle_negbin`` but
        with a zero-truncated Poisson value loss (no dispersion). Appropriate
        when empirical var/mean ≈ 1 (TD heads, fumbles_lost). Consumes
        ``{name}_value_mu`` and the gate logit; ``{name}_value_log_alpha`` is
        emitted by ``GatedHead`` but ignored by this loss.

    ``poisson_targets`` is a back-compat shorthand accepted alongside
    ``head_losses``: each listed target is treated as if it had
    ``head_losses[t] = "poisson_nll"``. Prefer ``head_losses`` for new code.

    ``gated_targets`` is the list of target names whose heads emit a
    ``{name}_gate_logit`` key; they receive an additional
    ``gate_weight * BCE(gate_logit, (target > 0))`` component. Must be a
    superset of the hurdle targets (``"hurdle_negbin"`` / ``"hurdle_poisson"``)
    so the hurdle gate is trained.

    Loss:
        sum(weight[t] * loss_fn[t](pred[t], target[t]) for t in targets)
        + sum(gate_weight * BCE(gate_logit_t, (target_t > 0)) for t in gated_targets)
    """

    def __init__(
        self,
        target_names: list[str],
        loss_weights: dict[str, float],
        huber_deltas: dict[str, float] = None,
        head_losses: dict[str, str] | None = None,
        gate_weight: float = 1.0,
        gated_targets: list[str] | None = None,
        poisson_targets: list[str] | None = None,
    ):
        super().__init__()
        self.target_names = target_names
        self.gated_targets = list(gated_targets) if gated_targets else []
        self.loss_weights = {n: loss_weights.get(n, 1.0) for n in target_names}
        self.gate_weight = gate_weight
        if huber_deltas is None:
            huber_deltas = {}
        if head_losses is None:
            head_losses = {}
        if poisson_targets:
            head_losses = {**head_losses, **{t: "poisson_nll" for t in poisson_targets}}
        self.head_losses = {n: head_losses.get(n, "huber") for n in target_names}

        unknown = {n: lt for n, lt in self.head_losses.items() if lt not in SUPPORTED_HEAD_LOSSES}
        if unknown:
            raise ValueError(
                f"Unsupported head_losses (supported: {SUPPORTED_HEAD_LOSSES}): {unknown}"
            )

        # Hurdle families need the gate pathway: preds must carry value_mu
        # (and value_log_alpha for NegBin), which only GatedHead emits (enabled
        # for targets in gated_targets). Catch the misconfiguration at
        # construction time rather than crashing with a KeyError on the first batch.
        hurdle_set = {
            n for n, lt in self.head_losses.items() if lt in ("hurdle_negbin", "hurdle_poisson")
        }
        gated_set = set(self.gated_targets)
        missing_gates = hurdle_set - gated_set
        if missing_gates:
            raise ValueError(
                f"head_losses='hurdle_negbin' or 'hurdle_poisson' requires the "
                f"target to also be in gated_targets (so GatedHead emits "
                f"value_mu). Missing from gated_targets: {sorted(missing_gates)}"
            )

        # Hurdle families need the full preds dict (value_mu, optionally
        # value_log_alpha), so they're dispatched inline in ``forward`` rather
        # than through loss_fns.
        def _plain_loss_fn(lt: str, name: str) -> nn.Module:
            if lt == "poisson_nll":
                return nn.PoissonNLLLoss(log_input=False, full=False)
            if lt == "mse":
                return nn.MSELoss()
            return nn.HuberLoss(delta=huber_deltas.get(name, 1.0))

        self.loss_fns = nn.ModuleDict(
            {
                name: _plain_loss_fn(lt, name)
                for name, lt in self.head_losses.items()
                if lt in ("huber", "mse", "poisson_nll")
            }
        )

    def _compute_loss_components(self, preds: dict, targets: dict, *, capturable=False) -> tuple:
        """Return the weighted loss and its scalar tensor components on device.

        CUDA graphs and stacked fits need branch-free hurdle functions. Choose
        those implementations before the loop, keeping accumulation order and
        gate weighting identical across training and validation.
        """
        negbin = hurdle_negbin_value_loss_capturable if capturable else hurdle_negbin_value_loss
        poisson = hurdle_poisson_value_loss_capturable if capturable else hurdle_poisson_value_loss
        components = {}
        # Keep the reduction FP32 even under autocast. Device-native zeros
        # avoid the pageable host copy from torch.tensor(0.0) during capture.
        combined = torch.zeros((), device=next(iter(preds.values())).device, dtype=torch.float32)
        for name in self.target_names:
            lt = self.head_losses[name]
            if lt == "hurdle_negbin":
                loss = negbin(preds, targets, name)
            elif lt == "hurdle_poisson":
                loss = poisson(preds, targets, name)
            else:
                loss = self.loss_fns[name](preds[name], targets[name])
            components[f"loss_{name}"] = loss
            combined = combined + self.loss_weights[name] * loss

        for gated_name in self.gated_targets:
            gate_key = f"{gated_name}_gate_logit"
            if gate_key in preds:
                gate_loss = F.binary_cross_entropy_with_logits(
                    preds[gate_key], (targets[gated_name] > 0).float()
                )
                combined = combined + self.gate_weight * gate_loss
                components[f"loss_gate_{gated_name}"] = gate_loss

        components["loss_combined"] = combined
        return combined, components

    def forward(self, preds: dict, targets: dict) -> tuple:
        combined, tensor_components = self._compute_loss_components(preds, targets)
        # Preserve the historical float-valued ``components`` contract that
        # ``tests/shared/test_position_models.py::PositionModelChecks::test_loss_components_and_gradients``
        # depends on. The val branch in ``MultiHeadTrainer.train`` calls
        # ``_compute_loss_components`` directly to keep tensors on-device.
        components = {k: v.item() for k, v in tensor_components.items()}
        return combined, components

    def compute_combined_capturable(self, preds: dict, targets: dict) -> torch.Tensor:
        """Scalar objective for CUDA train graphs and vectorized seed fits."""
        combined, _ = self._compute_loss_components(preds, targets, capturable=True)
        return combined


def _row_count(features, targets) -> int:
    """Validate row alignment before sampling on either backend."""
    if not features:
        raise ValueError("Batches require at least one feature tensor")
    n = len(features[0])
    for value in features[1:]:
        if len(value) != n:
            raise ValueError(f"Feature tensors must share N: got {len(value)} vs {n}")
    for name, value in targets.items():
        if len(value) != n:
            raise ValueError(f"Target '{name}' shape {len(value)} != N={n}")
    return n


class _GPUResidentBatcher:
    """Batch fixed-shape, device-resident inputs without per-sample collation.

    Eager iteration and graph capture share a permutation. The latter gathers
    rows inside the captured step and only needs the index tensors.
    """

    def __init__(
        self,
        feature_tensors: tuple,
        y_dict: dict,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
    ):
        self._n = _row_count(feature_tensors, y_dict)
        self._device = feature_tensors[0].device
        self.features = feature_tensors
        self.y_dict = y_dict
        self._batch_size = int(batch_size)
        self._shuffle = bool(shuffle)
        self._drop_last = bool(drop_last)

    def __len__(self) -> int:
        """Number of batches yielded per pass — mirrors ``DataLoader.__len__``."""
        if self._drop_last:
            return self._n // self._batch_size
        return (self._n + self._batch_size - 1) // self._batch_size

    def index_batches(self):
        """Draw on the CPU RNG, then copy once per epoch.

        A device-local randperm uses a different stream and would change
        the batch order and optimization trajectory for the same seed.
        """
        if self._n == 0:
            return
        if self._shuffle:
            perm = torch.randperm(self._n).to(self._device)
        else:
            perm = torch.arange(self._n, device=self._device)
        last = (self._n // self._batch_size) * self._batch_size if self._drop_last else self._n
        for i in range(0, last, self._batch_size):
            yield perm[i : i + self._batch_size]

    def __iter__(self):
        for idx in self.index_batches():
            features = tuple(t.index_select(0, idx) for t in self.features)
            targets = {k: v.index_select(0, idx) for k, v in self.y_dict.items()}
            yield (*features, targets)


class _GraphedTrainStep(nn.Module):
    """Batch gather + model forward + combined loss as ONE graphable callable.

    ``make_graphed_callables`` captures this module's forward+backward, so the
    train step's eager remainder shrinks to: the idx slice handoff, one graph
    replay, and the GradScaler/clip/optimizer tail. The wrapped model module
    itself stays eager — validation, prediction, and ``state_dict`` are
    untouched (unlike the model-only capture, which patches
    ``model.forward``).

    The resident feature/target tensors are held by reference (plain attrs,
    NOT registered buffers — they are the batcher's storage, not state to
    serialize) and must keep stable addresses for the capture's lifetime;
    ``_GPUResidentBatcher`` never reallocates them after construction. The
    gather runs on whatever index tensor is copied into the graph's static
    input each replay, so shuffled epochs work unchanged.
    """

    def __init__(self, model: nn.Module, criterion: nn.Module, features: tuple, y_dict: dict):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self._features = features
        self._y_dict = y_dict

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        feats = tuple(t.index_select(0, idx) for t in self._features)
        y = {k: v.index_select(0, idx) for k, v in self._y_dict.items()}
        preds = self.model(*feats)
        return self.criterion.compute_combined_capturable(preds, y)


class _GraphedValPass:
    """One CUDA graph over ALL K full-size validation batches, replayed once
    per epoch.

    The val batcher is ``shuffle=False, drop_last=False``, so batch i is
    always rows ``[i*bs, (i+1)*bs)`` of the resident tensors — the gather is
    baked as ``narrow`` views (zero gather kernels, no per-replay inputs).
    Inside the capture: zero the FP32 accumulators, then per batch
    eval-forward + capturable loss components + accumulate + write preds into
    preallocated FP32 buffers (``narrow().copy_()``, D2D). The 0–1 ragged
    tail batch stays on the eager body via :meth:`tail_batches`.

    Pointer semantics: the graph bakes buffer/param ADDRESSES, so replays read
    each epoch's updated weights and BatchNorm running stats in place (nothing
    reallocates those storages mid-training; the early-stop best-state restore
    is an in-place ``load_state_dict`` after the loop). Eval-mode kernels are
    baked at capture: dropout is identity and BN reads (never updates) its
    running stats, so warmup mutates nothing and no BN snapshot is needed.
    """

    def __init__(self, model, criterion, val_loader, target_names, device):
        self._model = model
        self._criterion = criterion
        self._feats = val_loader.features
        self._y = val_loader.y_dict
        self._target_names = list(target_names)
        self._device = device
        self._bs = val_loader._batch_size
        n = self._feats[0].shape[0]
        self.k = n // self._bs
        self._n_fixed = self.k * self._bs
        self._rem = n - self._n_fixed
        self.loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        self.comp_sums: dict[str, torch.Tensor] = {}
        self.pred_bufs = {
            t: torch.zeros(self._n_fixed, device=device, dtype=torch.float32)
            for t in self._target_names
        }
        # Static read-only views; row order matches pred_bufs so the epoch-end
        # MAE cat sees aligned (pred, target) pairs.
        self.target_prefix = {t: self._y[t].narrow(0, 0, self._n_fixed) for t in self._target_names}
        self._graph: torch.cuda.CUDAGraph | None = None

    def _run_body(self) -> None:
        self.loss_sum.zero_()
        for acc in self.comp_sums.values():
            acc.zero_()
        for i in range(self.k):
            offs = i * self._bs
            feats = tuple(t.narrow(0, offs, self._bs) for t in self._feats)
            y_batch = {k: v.narrow(0, offs, self._bs) for k, v in self._y.items()}
            preds = self._model(*feats)
            combined, comps = self._criterion._compute_loss_components(
                preds, y_batch, capturable=True
            )
            self.loss_sum += combined.float()
            for key, val in comps.items():
                self.comp_sums[key] += val.float()
            for t in self._target_names:
                self.pred_bufs[t].narrow(0, offs, self._bs).copy_(preds[t].float())

    def build(self, autocast_factory) -> None:
        """Discover component keys eagerly, warm up on a side stream, capture.

        ``autocast_factory`` is a zero-arg callable returning the capture
        autocast context (``cache_enabled=False`` — weight casts must happen
        inside the graph so replays re-read the live FP32 params).
        """
        with torch.no_grad(), autocast_factory():
            f0 = tuple(t.narrow(0, 0, self._bs) for t in self._feats)
            y0 = {k: v.narrow(0, 0, self._bs) for k, v in self._y.items()}
            _, comps = self._criterion._compute_loss_components(
                self._model(*f0), y0, capturable=True
            )
        self.comp_sums = {
            key: torch.zeros((), device=self._device, dtype=torch.float32) for key in comps
        }
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                with torch.no_grad(), autocast_factory():
                    self._run_body()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), autocast_factory(), torch.cuda.graph(graph):
            self._run_body()
        self._graph = graph

    def replay(self) -> None:
        self._graph.replay()

    def tail_batches(self):
        """Yield the 0-1 leftover ragged batch in the eager body's tuple shape."""
        if self._rem == 0:
            return
        offs = self._n_fixed
        feats = tuple(t.narrow(0, offs, self._rem) for t in self._feats)
        y_batch = {k: v.narrow(0, offs, self._rem) for k, v in self._y.items()}
        yield (*feats, y_batch)


class _GraphedFullStep:
    """The WHOLE train iteration — gather + forward + backward + combined-loss
    AND the per-step tail (zero_grad / clip / AdamW step / loss copy) — captured
    into ONE manual ``torch.cuda.CUDAGraph`` and replayed per step (Lever A3).

    A2 (``_maybe_graph_full_step``) graphs only {gather+fwd+bwd+loss} via
    ``make_graphed_callables`` and leaves the optimizer tail eager (8.6% RB /
    12.7% WR / 24.2% QB of attn-NN step time). ``make_graphed_callables`` can't
    include the optimizer, and its output callable CANNOT be re-captured inside
    an outer graph ("Cannot prepare for replay during capturing stage"), so A3
    re-captures the step EAGERLY: it runs a fresh, un-graphed
    :class:`_GraphedTrainStep` (the identical gather+fwd+loss ops) plus an eager
    ``loss.backward()`` + clip + ``optimizer.step()`` inside one manual capture,
    in the ``_GraphedValPass`` style (static I/O buffers, side-stream warmup).
    The A2 ``make_graphed_callables`` build still runs first — A3 reuses it ONLY
    to reproduce A2-only's BatchNorm warmup perturbation (below), then captures
    its own graph and the train loop replays A3 instead of A2's ``_graphed_step``.

    Unlocked by the FP32 production default (#1311): with no ``GradScaler`` the
    optimizer has no data-dependent inf/NaN skip branch, so the step is
    capture-safe and the trajectory is **bit-identical to A2-only** (validated
    Δ=0 micro-test + the end-to-end gate). Two mechanisms hold that:

    - **LR refresh:** ``AdamW(capturable=True)`` keeps each param group's ``lr``
      as a device tensor the graph bakes by address. A per-epoch
      ``scheduler.step()`` (cosine: constant within an epoch) may rebind
      ``param_group['lr']`` to a NEW tensor → replays would read a STALE baked
      LR. :meth:`refresh_lr_from_scheduler` writes the scheduler's fresh value
      INTO the baked tensor in place and restores the binding.
    - **Warmup snapshot/reset:** the priming step, side-stream warmup, and
      capture each run REAL optimizer steps, mutating weights, BN running stats,
      and Adam moments. :meth:`build` snapshots params + BN at the point A2's
      build left them (A2-only's step-0 state: initial params, warmup-perturbed
      BN), then after capture restores params + BN and resets the optimizer
      moments to the pristine step-0 values — so the first real replay
      reproduces A2-only's first real step exactly.
    """

    def __init__(self, eager_step, model, optimizer, batch_size, device, autocast_factory):
        # ``eager_step`` is a fresh, UN-graphed _GraphedTrainStep (plain ops).
        self._eager_step = eager_step
        self._model = model
        self.optimizer = optimizer
        self._device = device
        self._autocast_factory = autocast_factory
        # Stable param list (gradient-bearing only) reused for clip + the
        # snapshot/reset; materialized ONCE so addresses stay constant for the
        # capture's lifetime.
        self._params = [p for p in model.parameters() if p.requires_grad]
        # Static graph I/O: the per-replay index input and the loss output.
        self._idx_static = torch.empty(batch_size, dtype=torch.long, device=device)
        self._loss_static = torch.zeros((), dtype=torch.float32, device=device)
        # The baked LR tensors, discovered post-capture (capturable AdamW stores
        # ``lr`` as a device tensor); the train loop's between-epoch refresh
        # writes into these in place. One per param group (production uses one).
        self._baked_lr_tensors: list[torch.Tensor] = []
        self._graph: torch.cuda.CUDAGraph | None = None

    def _run_body(self) -> None:
        # In-place grad zero (NOT set_to_none): the grad buffers must keep stable
        # addresses across replays. Numerically identical to set_to_none here —
        # backward OVERWRITES (does not accumulate into) the grads each step, so
        # a pre-zeroed buffer and a freshly-allocated one both end identical.
        for p in self._params:
            if p.grad is not None:
                p.grad.zero_()
        loss = self._eager_step(self._idx_static)  # gather + fwd + combined loss (eager)
        loss.backward()
        # foreach clip with a capture-safe clamp; ``error_if_nonfinite=False``
        # avoids the host ``.isfinite()`` sync that would abort capture (FP32 has
        # no overflow skip path, so there is nothing to assert on anyway).
        torch.nn.utils.clip_grad_norm_(self._params, max_norm=1.0, error_if_nonfinite=False)
        self.optimizer.step()
        self._loss_static.copy_(loss.detach())

    def build(self) -> None:
        """Snapshot, prime, side-stream warmup, capture, then reset to step 0.

        ``build`` is called right after A2's ``make_graphed_callables`` build, so
        the model is already at A2-only's step-0 state (initial params,
        warmup-perturbed BN). Snapshot that, allocate the capturable AdamW state
        with one priming step, warm up + capture (more real steps), then restore
        params + BN to the snapshot and reset the optimizer moments — so the
        first real replay continues from A2-only's exact step-0 state.
        """
        param_snapshot = [p.detach().clone() for p in self._params]
        bn_snapshot = _snapshot_batchnorm_state(self._model)

        original_lrs = [group["lr"] for group in self.optimizer.param_groups]
        captured = False
        try:
            # LR LOAD-BEARING: force each param group's ``lr`` to a DEVICE TENSOR
            # before capture. Fused+capturable AdamW happily reads a Python-float lr
            # and the graph would then bake that VALUE constant (replays stuck on the
            # build-time LR; the cosine schedule would silently no-op → ~1% trajectory
            # fork vs A2-only). A device tensor is read on-device each replay, so
            # refresh_lr_from_scheduler() can update the schedule in place. The value
            # is unchanged (same float), so the captured steps stay bit-identical to
            # the A2-only eager tail at the initial LR (verified 1-epoch Δ=0). FP32
            # dtype matches AdamW's expectation for the capturable lr tensor.
            self._baked_lr_tensors = []
            for g in self.optimizer.param_groups:
                lr = g["lr"]
                lr_t = (
                    lr
                    if torch.is_tensor(lr)
                    else torch.tensor(float(lr), device=self._device, dtype=torch.float32)
                )
                g["lr"] = lr_t
                self._baked_lr_tensors.append(lr_t)

            # Priming step — allocate capturable AdamW's state tensors (step,
            # exp_avg, exp_avg_sq) BEFORE capture, on a valid arange batch (RNG-free,
            # like A2's capture sample_idx).
            self._idx_static.copy_(torch.arange(self._idx_static.numel(), device=self._device))
            with self._autocast_factory():
                self._run_body()

            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    with self._autocast_factory():
                        self._run_body()
            torch.cuda.current_stream().wait_stream(side)

            graph = torch.cuda.CUDAGraph()
            with self._autocast_factory(), torch.cuda.graph(graph):
                self._run_body()
            self._graph = graph

            captured = True
        finally:
            # Warmup executes real updates. A failed capture must not leak them
            # into the A2 eager-tail fallback; retain the success reset unchanged.
            if not captured and self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            # Restore params + BN to the pre-build state and reset the optimizer
            # moments to the pristine step-0 values (the state tensors keep their
            # baked addresses; only their VALUES are reset).
            for p, saved in zip(self._params, param_snapshot, strict=True):
                p.detach().copy_(saved)
            _restore_batchnorm_state(bn_snapshot)
            for p in self._params:
                st = self.optimizer.state.get(p)
                if not st:
                    continue
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    buf = st.get(key)
                    if torch.is_tensor(buf):
                        buf.zero_()
                step = st.get("step")
                if torch.is_tensor(step):
                    step.zero_()
                elif step is not None:
                    st["step"] = 0
            # ``_baked_lr_tensors`` was populated at the top of build() (the lr
            # tensors the graph captured); the train loop refreshes them in place.
            if not captured:
                self._graph = None
                self._baked_lr_tensors = []
                for group, lr in zip(self.optimizer.param_groups, original_lrs, strict=True):
                    group["lr"] = lr

    def refresh_lr_from_scheduler(self) -> None:
        """Write the scheduler's current LR into the baked device LR tensors.

        Called after each per-epoch ``scheduler.step()``: the scheduler assigns
        ``param_group['lr']`` a fresh Python float (computed from the float
        ``base_lrs`` it captured at construction), REPLACING the device tensor the
        graph baked. Copy that float INTO the baked tensor in place and restore
        the binding, so the captured graph (which reads the tensor's address each
        replay) uses the new epoch's LR. Param groups and ``_baked_lr_tensors``
        share construction order, so the match is positional (robust whether the
        scheduler left a float or the baked tensor in place).
        """
        if not self._baked_lr_tensors:
            return
        for g, baked in zip(self.optimizer.param_groups, self._baked_lr_tensors, strict=True):
            lr = g["lr"]
            if lr is baked:
                continue  # scheduler did not rebind (e.g. ReduceLROnPlateau, no change)
            baked.copy_(torch.as_tensor(float(lr), device=baked.device, dtype=baked.dtype))
            g["lr"] = baked

    def replay(self, idx: torch.Tensor) -> None:
        self._idx_static.copy_(idx, non_blocking=True)
        self._graph.replay()

    def loss_value(self) -> torch.Tensor:
        return self._loss_static


def _gpu_resident_device(device=None) -> torch.device | None:
    """Only an explicit CUDA trainer should receive resident batches."""
    return device if getattr(device, "type", None) == "cuda" else None


class MultiTargetDataset(Dataset):
    """Store one feature matrix or the model's ordered, pre-padded input tuple.

    History builders supply boolean masks. Numeric features and all raw-stat
    targets use FP32, independently of any training-time autocast policy.
    """

    def __init__(self, X: np.ndarray | tuple[np.ndarray, ...], y_dict: dict):
        arrays = X if isinstance(X, tuple) else (X,)
        self.features = tuple(
            torch.as_tensor(
                x, dtype=torch.bool if i > 0 and np.asarray(x).dtype == np.bool_ else torch.float32
            )
            for i, x in enumerate(arrays)
        )
        self.targets = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in y_dict.items()}
        self._n = _row_count(self.features, self.targets)

    def __len__(self):
        return self._n

    def __getitem__(self, idx):
        features = tuple(x[idx] for x in self.features)
        targets = {k: v[idx] for k, v in self.targets.items()}
        return (*features, targets)


def make_dataloaders(X_train, y_train_dict, X_val, y_val_dict, batch_size=256, device=None):
    """Shuffle and drop incomplete batches for training only, across all models."""
    gpu = _gpu_resident_device(device)

    def loader(inputs, targets, *, train):
        data = MultiTargetDataset(inputs, targets)
        if gpu is not None:
            # Transfer once per fit. Graphs reuse the same tensor storage.
            return _GPUResidentBatcher(
                tuple(x.contiguous().to(gpu) for x in data.features),
                {k: v.contiguous().to(gpu) for k, v in data.targets.items()},
                batch_size=batch_size,
                shuffle=train,
                drop_last=train,
            )
        return DataLoader(
            data, batch_size=batch_size, shuffle=train, drop_last=train, pin_memory=True
        )

    return loader(X_train, y_train_dict, train=True), loader(X_val, y_val_dict, train=False)


class MultiHeadTrainer:
    """Train any multi-head network with batches of (*model_inputs, targets)."""

    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        criterion,
        device,
        target_names,
        patience=15,
        scheduler_per_batch=False,
        log_every=10,
        epoch_callback=None,
        use_amp=False,
        selection_metric=None,
        allow_cuda_graph=True,
        refit=False,
        require_checkpoint=False,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device = device
        # Entropy is read outside forward, so neither the full step nor the
        # model-only fallback can capture its gradient with the predictions.
        self._allow_cuda_graph = (
            allow_cuda_graph
            and getattr(device, "type", None) == "cuda"
            and not getattr(model, "attn_entropy_coeff", 0.0)
        )
        self.target_names = target_names
        self.patience = patience
        self.scheduler_per_batch = scheduler_per_batch
        self.log_every = log_every
        self.selection_position = infer_position(target_names)
        if selection_metric is None:
            # Standalone raw-head probes have no PPR scoring formula.
            selection_metric = (
                DEFAULT_SELECTION_METRIC if self.selection_position is not None else "weighted_rmse"
            )
        if selection_metric not in SELECTION_HISTORY_KEYS:
            raise ValueError(f"Unknown NN selection metric: {selection_metric}")
        self.selection_metric = selection_metric
        self.require_checkpoint = require_checkpoint
        if selection_metric == "fantasy_rmse_ppr" and self.selection_position is None:
            raise ValueError(
                "Fantasy-point selection requires a complete known position target set"
            )
        self.best_epoch = None
        # Optional ``fn(epoch: int, selection_score: float) -> None`` invoked
        # once per epoch right after the epoch's ``selection_metric`` score is
        # computed (the quantity checkpoint selection uses). Used by
        # ``src/tuning/tune_nn.py`` to feed Optuna's pruner the trial's val
        # trajectory; if the callback raises (e.g. ``optuna.TrialPruned``) the
        # exception propagates and stops training. Default ``None`` keeps the
        # base behaviour for every other caller.
        self.epoch_callback = epoch_callback
        self.refit = refit
        self.best_val_metric = float("inf")
        self.best_model_state = None
        self.epochs_without_improvement = 0
        # AMP dtype on the forward + loss path, chosen by ``amp_dtype()``
        # (src/shared/utils.py) — one source of truth for every host:
        #
        #   - CUDA, default (auto): None → AMP OFF. The NN trains in FP32 storage
        #     with TF32 matmuls (sm_80+); no GradScaler. Flipped from the old
        #     FP16-autocast default 2026-06-22 (#1311) — TF32 keeps FP16's 10-bit
        #     matmul mantissa + the full FP32 exponent so accuracy is neutral,
        #     while dropping FP16 autocast's per-op cast kernels on this
        #     launch-bound model.
        #   - CUDA, FF_AMP_DTYPE=fp16 (opt-in): float16 + GradScaler. The proven
        #     mixed-precision path and the pre-2026-06-22 default; still the speed
        #     path on the T4 (sm_75 has FP16 Tensor Cores ~65 TFLOPS vs ~8 FP32,
        #     and no TF32 to accelerate the FP32 default).
        #   - CUDA, FF_AMP_DTYPE=bf16 (opt-in, sm_80+ only): bfloat16, no
        #     GradScaler (BF16 keeps the FP32 exponent range). amp_dtype()
        #     refuses BF16 on T4 (degrades to FP16) so the opt-in can't
        #     reintroduce the #293/#301 T4 hang; a 5080 A/B also showed BF16
        #     *regresses* high-magnitude heads (QB passing_yards +2.2-3.1%).
        #   - Non-CUDA (CPU/MPS — local Mac dev, CI) or FF_AMP_DTYPE=fp32:
        #     amp_dtype() is None → AMP off, byte-identical to the FP32 path.
        #
        # GradScaler handles FP16 gradient underflow (dynamic loss scale,
        # auto-adjusting on inf/NaN); it is enabled ONLY for the float16 path.
        # For the BF16 opt-in and the no-AMP path it is constructed with
        # enabled=False so the .scale/.unscale_/.step/.update calls in the loop
        # are no-ops and a single code path covers all three dtypes. The
        # optimizer step and parameter master copies stay in FP32 in every case.
        self._amp_dtype = (
            amp_dtype() if (bool(use_amp) and getattr(device, "type", None) == "cuda") else None
        )
        self._use_amp = self._amp_dtype is not None
        self._scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self._use_amp and self._amp_dtype is torch.float16,
        )
        # Flipped True once make_graphed_callables has wrapped self.model
        # (FF_CUDA_GRAPH path); guards _maybe_graph_model against re-capturing.
        self._graphed = False
        # Set to the captured _GraphedTrainStep when FULL-STEP capture engages
        # (FF_CUDA_GRAPH_FULL path); the train loop then iterates index
        # batches and the model-only capture is skipped.
        self._graphed_step = None
        # Graphed VAL pass (same FF_CUDA_GRAPH_FULL regime): built lazily at
        # the first val epoch when the train-side full-step capture engaged;
        # a build failure flips the _failed latch -> permanent eager val.
        self._graphed_val = None
        self._graphed_val_failed = False
        # Set to the captured _GraphedFullStep when OPTIMIZER-TAIL capture
        # engages (Lever A3, FF_CUDA_GRAPH_OPT path); the train loop then
        # replays the whole iteration (including the optimizer step) and skips
        # the eager tail. A build failure flips _graphed_opt_failed and keeps
        # the A2 eager tail.
        self._graphed_opt = None
        self._graphed_opt_failed = False

    def _autocast(self, *, capture=False):
        """Captured forwards must reread the updated weights on every replay."""
        if not self._use_amp:
            return contextlib.nullcontext()
        return torch.amp.autocast(
            device_type="cuda", dtype=self._amp_dtype, cache_enabled=False if capture else None
        )

    def _capture(self, module, args):
        """Warm up and capture a model or a full training step."""
        snapshot = (
            _snapshot_batchnorm_state(self.model)
            if _env_truthy(_CUDA_GRAPH_RESTORE_BN_ENV)
            else None
        )
        try:
            with self._autocast(capture=True):
                return torch.cuda.make_graphed_callables(
                    module, args, num_warmup_iters=3, allow_unused_input=True
                )
        except Exception as e:
            if not isinstance(module, _GraphedTrainStep):
                raise
            print(
                f"[cuda-graph] full-step capture failed ({e!r}); "
                "falling back to model-only capture",
                flush=True,
            )
            return None
        finally:
            if snapshot is not None:
                _restore_batchnorm_state(snapshot)

    def _model_inputs(self, batch) -> tuple:
        """Use the same positional inputs in eager execution and graph capture."""
        return tuple(x.to(self.device, non_blocking=True) for x in batch[:-1])

    def _forward_batch(self, batch) -> tuple[dict, dict]:
        features = self._model_inputs(batch)
        targets = {k: v.to(self.device, non_blocking=True) for k, v in batch[-1].items()}
        return self.model(*features), targets

    def _maybe_graph_val(self, val_loader) -> None:
        """Lazily capture the val pass (same FF_CUDA_GRAPH_FULL regime).

        Engages only when the train-side full-step capture engaged (which
        already implies the knob, CUDA, sm_80+, and a resident train loader —
        and the nested-K trainer never reaches here since its
        ``_maybe_graph_full_step`` no-ops), the val loader is a resident
        in-order batcher with at least one full-size batch, and no prior
        build failed. Called from the val section AFTER ``model.eval()`` so
        eval-mode kernels are what gets captured. Failure logs and latches
        permanent eager fallback — never fails the trial.
        """
        if (
            self._graphed_val is not None
            or self._graphed_val_failed
            or self._graphed_step is None
            or not isinstance(val_loader, _GPUResidentBatcher)
            or val_loader._shuffle
            or val_loader._drop_last
            or val_loader._n < val_loader._batch_size
        ):
            return
        try:
            gv = _GraphedValPass(
                self.model, self.criterion, val_loader, self.target_names, self.device
            )
            gv.build(lambda: self._autocast(capture=True))
        except Exception as e:
            print(
                f"[cuda-graph] val capture failed ({e!r}); keeping the eager val pass",
                flush=True,
            )
            torch.cuda.synchronize()
            self._graphed_val_failed = True
            return
        self._graphed_val = gv

    def _maybe_graph_full_step(self, train_loader) -> bool:
        """Autodetect-ON FULL-STEP capture for CUDA sm_80+ (``FF_CUDA_GRAPH_FULL``
        is a force-off override on the base sm_80+ gate): one graph covering
        batch gather + model forward + combined loss via :class:`_GraphedTrainStep`.

        Strictly wider capture than :meth:`_maybe_graph_model` — the eager
        per-step remainder drops from {gather, forward-replay, criterion
        (~dozens of launches), backward-replay} to {idx handoff, one
        fwd+bwd replay} plus the shared GradScaler/clip/optimizer tail.
        Returns True when engaged (sets ``self._graphed_step``); the train
        loop then iterates ``index_batches()``, and the model-only capture
        MUST be skipped (capturing a wrapper around an already-graphed model
        would nest replays inside a capture — invalid).

        Engagement requirements, all config-static:
        - ``cuda_graph_full_enabled()`` and a CUDA-device trainer;
        - a ``_GPUResidentBatcher`` train loader with ``drop_last`` (static
          shapes; the resident tensors give the gather stable storage);
        - the attention entropy regulariser dormant (``attn_entropy_coeff``
          0/absent) — its side-channel buffer read is not validated under
          this capture;
        - capture itself succeeding — any failure logs and falls back to the
          model-only path, so a position that can't capture still trains.
        """
        if (
            self._graphed
            or self._graphed_step is not None
            or not self._allow_cuda_graph
            or not cuda_graph_full_enabled()
            or not isinstance(train_loader, _GPUResidentBatcher)
            or not train_loader._drop_last
        ):
            return False
        step = _GraphedTrainStep(
            self.model, self.criterion, train_loader.features, train_loader.y_dict
        )
        step.train()
        # arange, not a sampled permutation slice: valid indices with the
        # static train batch shape, and it consumes NO RNG (the model-only
        # capture's ``next(iter(train_loader))`` draws a permutation; this
        # path keeps capture RNG-free so epoch batch order matches the eager
        # iterator at the same seed).
        sample_idx = torch.arange(train_loader._batch_size, device=self.device)
        graphed = self._capture(step, (sample_idx,))
        if graphed is None:
            return False
        self._graphed_step = graphed
        self._graphed = True
        return True

    def _maybe_graph_full_opt(self, train_loader) -> bool:
        """Lever A3: extend A2's full-step capture to bake the optimizer tail.

        Engages only ON TOP of A2 (``self._graphed_step`` set) and captures the
        whole iteration — gather + forward + backward + combined loss + zero_grad
        + clip + ``AdamW.step`` + loss copy — into one manual
        :class:`_GraphedFullStep` graph, so the eager per-step tail disappears.
        Returns True when engaged (sets ``self._graphed_opt``); the train loop
        then replays it instead of calling A2's ``_graphed_step``.

        STRICTLY INERT (bit-identical to A2-only; no rebaseline). The FP32
        production default removed ``GradScaler`` (no inf/NaN skip branch), so
        the requirements force the only regime where that holds:
        - A2 engaged (``_graphed_step`` set) on a CUDA-device trainer;
        - ``cuda_graph_opt_enabled()`` (A3 ⊆ A2 ⊆ base gate);
        - a per-EPOCH scheduler (``not scheduler_per_batch``) — OneCycleLR
          mutates the LR every step, which the baked single-LR-tensor graph
          can't track (the ``capturable`` wiring in ``_run_nn_training`` also
          disables it there, this is the defensive mirror);
        - AMP off (``not self._use_amp``) and the GradScaler disabled — A3 only
          covers the no-skip FP32 path;
        - the optimizer fused + capturable (so its step is graph-safe; a
          defensive precondition — ``_run_nn_training`` sets these together).
        Any capture failure logs, synchronizes, latches ``_graphed_opt_failed``,
        and falls back to A2's eager tail — never fails the run.
        """
        if (
            self._graphed_opt is not None
            or self._graphed_opt_failed
            or self._graphed_step is None
            or not self._allow_cuda_graph
            or not cuda_graph_opt_enabled()
            or self.scheduler_per_batch
            or self._use_amp
            or self._scaler.is_enabled()
            or not isinstance(train_loader, _GPUResidentBatcher)
            or not train_loader._drop_last
        ):
            return False
        # Defensive: the capturable AdamW step is what makes the optimizer
        # graph-safe (on-device step counter + LR). ``_run_nn_training`` sets
        # fused+capturable together under the same A3 gate; bail rather than
        # capture a non-capturable optimizer.
        if not _optimizer_is_fused_capturable(self.optimizer):
            return False
        try:
            eager_step = _GraphedTrainStep(
                self.model, self.criterion, train_loader.features, train_loader.y_dict
            )
            eager_step.train()
            gfs = _GraphedFullStep(
                eager_step,
                self.model,
                self.optimizer,
                train_loader._batch_size,
                self.device,
                # A3 is FP32-only (gated on ``not self._use_amp``), so the
                # capture autocast is a nullcontext — mirrors the AMP-off branch
                # of _GraphedValPass.build's factory.
                contextlib.nullcontext,
            )
            gfs.build()
        except Exception as e:
            print(
                f"[cuda-graph] optimizer-tail capture failed ({e!r}); keeping the A2 eager tail",
                flush=True,
            )
            torch.cuda.synchronize()
            self._graphed_opt_failed = True
            return False
        print(
            "[cuda-graph] optimizer-tail capture engaged (Lever A3); "
            "the per-step tail is now graphed",
            flush=True,
        )
        self._graphed_opt = gfs
        return True

    def _maybe_graph_model(self, train_loader) -> None:
        """Autodetect-ON for CUDA sm_80+ (``FF_CUDA_GRAPH`` is the force-off
        override): replace ``self.model`` with a CUDA graph capture of its
        forward+backward, replayed each train step.

        The tiny attention model is GPU-launch-bound; capturing collapses its
        per-step kernel launches into one replay. ``make_graphed_callables``
        patches ``model.forward`` in place (so ``.train()`` / ``.eval()`` /
        ``.parameters()`` keep working) and routes ``model.eval()`` back to the
        original eager forward — so the un-graphed, ragged-last-batch validation
        pass is unaffected and only the fixed-shape (``drop_last=True``) train
        forward is graphed. GradScaler / optimizer step stay OUTSIDE the graph
        (they have data-dependent inf/NaN control flow); only fwd+bwd are captured.

        Inert by construction — replay runs the same eager kernels, no Inductor
        fusion. With dropout live the replay's RNG stream diverges from the
        un-graphed run (capture warmup iters + offset stepping), so flag-on MAE
        differs from eager by seed-noise, not 0 — see the two-part A/B gate in
        todo/gpu_launch_bound_levers.md.
        """
        if self._graphed or not self._allow_cuda_graph or not cuda_graph_enabled():
            return
        sample_args = self._model_inputs(next(iter(train_loader)))
        self.model.train()
        self.model = self._capture(self.model, sample_args)
        self._graphed = True

    def _advance_epoch_schedule(self, validation_loss):
        if self.scheduler_per_batch:
            return
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(validation_loss)
        else:
            self.scheduler.step()
        # A captured AdamW reads a baked LR tensor. Mirror any scheduler
        # rebind into that tensor before the next epoch's replays.
        if self._graphed_opt is not None:
            self._graphed_opt.refresh_lr_from_scheduler()

    def train(self, train_loader, val_loader, n_epochs) -> dict:
        refit = self.refit
        if refit:
            if val_loader is not None or self.epoch_callback is not None:
                raise ValueError("A fixed NN refit cannot use validation or pruning")
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                raise ValueError("A plateau scheduler requires a separate validation set")
            if type(n_epochs) is not int or n_epochs < 1:
                raise ValueError("Invalid fixed NN refit budget")
        empty_training_error = (
            "Training loader produced no batches; provide more training rows or "
            "use a smaller batch size when drop_last=True."
        )
        try:
            train_batches = len(train_loader)
        except TypeError:
            train_batches = None  # Unsized iterators are checked before validation below.
        if train_batches == 0:
            raise ValueError(empty_training_error)
        # CUDA graph capture, widest applicable scope first: autodetect-ON
        # full-step (gather+fwd+loss; FF_CUDA_GRAPH_FULL=0 forces eager)
        # subsumes the autodetect-ON model-only capture (FF_CUDA_GRAPH=0 forces
        # eager); no-op otherwise.
        if self._maybe_graph_full_step(train_loader):
            # A2 engaged: try to also capture the optimizer tail (Lever A3).
            # Inert on the FP32 path; falls back to A2's eager tail otherwise.
            self._maybe_graph_full_opt(train_loader)
        else:
            self._maybe_graph_model(train_loader)
        # FF_NN_FIXED_EPOCHS=<N> (test-only): train exactly N epochs, never
        # early-stop, keep last-epoch weights (skip best-val restore). Makes
        # model selection independent of the (graph-perturbed) val curve, so a
        # CUDA-graph A/B isolates trajectory divergence from best-epoch-selection
        # drift. Unset / non-positive → normal early-stopping behaviour.
        _fixed_raw = os.environ.get("FF_NN_FIXED_EPOCHS", "").strip()
        _fixed_n = int(_fixed_raw) if _fixed_raw.isdigit() and int(_fixed_raw) > 0 else 0
        _fixed_epochs = refit or _fixed_n > 0
        if _fixed_n and not refit:
            n_epochs = _fixed_n
        history = {
            k: []
            for k in [
                "train_loss",
                "val_loss",
                "val_rmse_weighted",
                "val_mae_weighted",
                "val_selection_metric",
                "epoch_sec",
                "peak_mem_gb",
                *[f"val_loss_{t}" for t in self.target_names],
                *[f"val_rmse_{t}" for t in self.target_names],
                *[f"val_mae_{t}" for t in self.target_names],
            ]
        }
        if self.selection_position is not None:
            for fmt in ("ppr", "half_ppr", "standard"):
                history[f"val_fantasy_rmse_{fmt}"] = []
                history[f"val_fantasy_mae_{fmt}"] = []
        # Keep loss-weighted raw-stat errors alongside the default PPR RMSE
        # so histories stay comparable across selectors.
        loss_weights = getattr(self.criterion, "loss_weights", None) or {}
        weight_sum = sum(loss_weights.get(t, 1.0) for t in self.target_names) or 1.0
        _cuda = torch.cuda.is_available() and self.device.type == "cuda"
        # Hoisted out of the batch loop: the model's optional attention-entropy
        # method is a fixed attribute; only the *call* (which reads the latest
        # attention weights) needs to happen per batch.
        entropy_fn = getattr(self.model, "attention_entropy_loss", None)
        # get_scale() forces a CPU-GPU sync, so only read the skip signal on the
        # per-batch-scheduler path (OneCycleLR) that actually needs it; the
        # disabled scaler (FP32 default / BF16 / CPU) reports a constant 1.0.
        need_scale_state = self.scheduler_per_batch
        global_step = 0

        for epoch in range(n_epochs):
            if _cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            _epoch_t0 = time.perf_counter()
            # --- Training pass ---
            self.model.train()
            # FP32 GPU-resident accumulator avoids a per-batch
            # cudaStreamSynchronize from ``loss.item()``. We cast to FP32 on
            # accumulation (PR #301 made ``loss`` FP16 under AMP) to preserve
            # precision over many batches. Single sync at end of epoch via
            # ``.item()`` below.
            epoch_train_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            n_train_batches = 0

            # Full-step graph path iterates bare index tensors (the gather
            # happens inside the captured graph); eager / model-only-graph
            # paths iterate sliced batches. Same RNG consumption either way.
            # A3 (optimizer-tail graph) replays the WHOLE iteration including the
            # optimizer step, so it iterates bare index tensors like A2 but skips
            # the eager tail entirely. A2 (full-step) iterates index tensors and
            # runs the eager tail; the model-only / eager paths iterate sliced
            # batches. Same RNG consumption (one randperm/pass) in every case.
            opt_step = self._graphed_opt
            full_step = self._graphed_step
            batch_iter = (
                train_loader.index_batches()
                if (opt_step is not None or full_step is not None)
                else train_loader
            )
            for batch in batch_iter:
                if opt_step is not None:
                    # ``batch`` is the bare idx from index_batches(); the replay
                    # runs zero_grad/fwd/bwd/clip/AdamW.step/loss-copy as one
                    # graph. epoch_train_loss reads the static FP32 loss buffer
                    # (on-GPU; .item() deferred to the epoch-end sync below).
                    opt_step.replay(batch)
                    epoch_train_loss += opt_step.loss_value()
                    n_train_batches += 1
                    global_step += 1
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    if full_step is not None:
                        loss = full_step(batch)
                    else:
                        preds, y_batch = self._forward_batch(batch)
                        # _compute_loss_components, NOT forward(): forward()'s
                        # float components dict costs one .item() GPU sync per
                        # target/gate head (~7-9 syncs per step) and this branch
                        # discards it. The val branch below already calls the
                        # tensor-returning path for the same reason.
                        loss, _ = self.criterion._compute_loss_components(preds, y_batch)
                    # Attention entropy regulariser (additive). ``entropy_fn``
                    # is hoisted above the epoch loop; it returns ``None`` when
                    # the feature is off.
                    if entropy_fn is not None:
                        entropy_term = entropy_fn()
                        if entropy_term is not None:
                            loss = loss + entropy_term
                # GradScaler is enabled ONLY for the opt-in FP16 path
                # (FF_AMP_DTYPE=fp16), to keep gradients in representable range.
                # In every other case — the FP32+TF32 default (AMP off), CPU /
                # MPS, AND the BF16 opt-in on sm_80+ (BF16 keeps the FP32 exponent
                # range so no scaling is needed) — GradScaler is constructed with
                # enabled=False and these scaler.* methods are pass-through
                # no-ops, so the path is bit-identical to a plain
                # loss.backward() + optimizer.step().
                #
                # scaler.unscale_() must run BEFORE clip_grad_norm_ so the
                # clip threshold (max_norm=1.0) is applied to real-scale
                # gradients, not the loss-scaled magnitudes.
                self._scaler.scale(loss).backward()
                self._scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                # GradScaler.step skips ``optimizer.step()`` on inf/NaN grads
                # (and ``update()`` backs the scale off). ``get_scale()`` forces
                # a CPU-GPU sync, so read it ONLY on the per-batch-scheduler path
                # that actually needs the skip signal: advancing a per-batch
                # schedule (OneCycleLR) on a skipped step would drift its
                # warmup/cooldown. A strict scale *decrease* across step+update
                # is GradScaler's "I skipped" signal. The default
                # ``cosine_warm_restarts`` is scheduler_per_batch=False, so
                # step()/update() still run every batch but we pay ZERO
                # get_scale() syncs (was 2/batch here, both discarded). When the
                # scaler is disabled (BF16 / CPU / use_amp=False) get_scale() is
                # a constant 1.0 anyway, so behaviour is identical either way.
                scale_before = self._scaler.get_scale() if need_scale_state else None
                self._scaler.step(self.optimizer)
                self._scaler.update()
                scale_after = self._scaler.get_scale() if need_scale_state else None
                skipped_step = (
                    bool(scale_after < scale_before)
                    if scale_before is not None and scale_after is not None
                    else False
                )
                if self.scheduler_per_batch and not skipped_step:
                    self.scheduler.step()
                global_step += 1

                # ``loss.detach().float()`` keeps the accumulator on-GPU and
                # in FP32; no host sync per batch (cf. ``loss.item()``).
                epoch_train_loss += loss.detach().float()
                n_train_batches += 1

            # Unsized or exhausted iterators must not validate/save an untrained model.
            if n_train_batches == 0:
                raise ValueError(empty_training_error)
            # Single end-of-epoch sync (forces accumulator off-GPU).
            avg_train_loss = (epoch_train_loss / n_train_batches).item()
            history["train_loss"].append(avg_train_loss)

            if refit:
                if not np.isfinite(avg_train_loss):
                    raise FloatingPointError("Non-finite training loss during refit")
                self._advance_epoch_schedule(None)
                history["epoch_sec"].append(time.perf_counter() - _epoch_t0)
                history["peak_mem_gb"].append(
                    torch.cuda.max_memory_allocated(self.device) / 1024**3 if _cuda else 0.0
                )
                continue

            # --- Validation pass ---
            self.model.eval()
            self._maybe_graph_val(val_loader)
            all_preds = {k: [] for k in self.target_names}
            all_targets = {k: [] for k in self.target_names}
            # FP32 GPU-resident accumulator: see train-pass comment above.
            epoch_val_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            # Per-target tensor accumulators (on-device, FP32) so we can mirror
            # the train branch's "single end-of-epoch sync" pattern. PR #305
            # explicitly left the val per-batch ``.item()`` syncs in place; this
            # commit completes the migration by calling
            # ``MultiTargetLoss._compute_loss_components`` (tensor-valued
            # components) instead of ``forward`` (float-valued).
            val_components_accum: dict[str, torch.Tensor] = {}
            n_val_samples = 0

            with torch.no_grad():
                if self._graphed_val is not None:
                    # One replay covers the K full-size batches; only the
                    # ragged tail (if any) runs the eager body below. The
                    # accumulator/pred-buffer values are consumed before the
                    # next epoch's replay overwrites them (the epoch-end cat/
                    # .item() syncs below).
                    gval = self._graphed_val
                    gval.replay()
                    # The graph sums means of equally sized full batches.
                    # Convert that prefix to a sample sum before adding its tail.
                    epoch_val_loss = epoch_val_loss + gval.loss_sum * gval._bs
                    for k, acc in gval.comp_sums.items():
                        if k not in val_components_accum:
                            val_components_accum[k] = torch.zeros(
                                (), device=self.device, dtype=torch.float32
                            )
                        val_components_accum[k] = val_components_accum[k] + acc * gval._bs
                    n_val_samples += gval._n_fixed
                    for k in self.target_names:
                        all_preds[k].append(gval.pred_bufs[k])
                        all_targets[k].append(gval.target_prefix[k])
                    val_batch_iter = gval.tail_batches()
                else:
                    val_batch_iter = val_loader
                for batch in val_batch_iter:
                    with self._autocast():
                        preds, y_batch = self._forward_batch(batch)
                        loss, components = self.criterion._compute_loss_components(preds, y_batch)

                    n_batch_samples = y_batch[self.target_names[0]].shape[0]
                    epoch_val_loss = epoch_val_loss + loss.detach().float() * n_batch_samples
                    for k, v in components.items():
                        if k not in val_components_accum:
                            val_components_accum[k] = torch.zeros(
                                (), device=self.device, dtype=torch.float32
                            )
                        val_components_accum[k] = (
                            val_components_accum[k] + v.detach().float() * n_batch_samples
                        )
                    n_val_samples += n_batch_samples

                    for k in self.target_names:
                        # Defer device→host transfer to one ``torch.cat(...)``
                        # per target at end of epoch (see below). Detach to
                        # drop autograd refs; ``.float()`` upcasts FP16 preds
                        # so the eventual ``numpy()`` round-trip is FP32.
                        all_preds[k].append(preds[k].detach().float())
                        all_targets[k].append(y_batch[k].detach())

            # Single end-of-epoch sync (forces accumulator off-GPU). Guard
            # against an empty loader. Weight each observation equally rather
            # than giving a short final batch the weight of a full batch.
            avg_val_loss = (epoch_val_loss / n_val_samples).item() if n_val_samples > 0 else 0.0
            history["val_loss"].append(avg_val_loss)

            # Per-target val losses — single host sync per target per epoch
            # (was per-batch via ``.item()`` inside ``MultiTargetLoss.forward``).
            for t in self.target_names:
                key = f"loss_{t}"
                if key in val_components_accum and n_val_samples > 0:
                    history[f"val_loss_{t}"].append(
                        (val_components_accum[key] / n_val_samples).item()
                    )
                else:
                    history[f"val_loss_{t}"].append(0.0)

            # Per-target errors — single GPU→CPU transfer per target per epoch
            # (was per-batch). ``all_preds[k]`` / ``all_targets[k]`` are lists
            # of GPU tensors accumulated above; ``torch.cat`` stays on-device
            # and the trailing ``.cpu().numpy()`` is the only host transfer.
            # Same empty-batch guard as the loss accumulators above:
            # ``torch.cat([])`` raises, and a NaN feeds into the early-stop
            # comparison as ``inf < float('inf')`` = False, silently disabling
            # the early-stop reset and the best-checkpoint save.
            val_preds = {}
            val_targets = {}
            valid_heads = n_val_samples > 0
            for k in self.target_names:
                if n_val_samples > 0:
                    y_pred_all = torch.cat(all_preds[k]).cpu().numpy()
                    y_true_all = torch.cat(all_targets[k]).cpu().numpy()
                # D/ST tier conversion can map NaN and infinity to finite bonuses.
                # Reject the entire epoch before scoring any fantasy format.
                if not n_val_samples or not (
                    np.isfinite(y_pred_all).all() and np.isfinite(y_true_all).all()
                ):
                    valid_heads = False
                    history[f"val_mae_{k}"].append(float("inf"))
                    history[f"val_rmse_{k}"].append(float("inf"))
                    continue
                y_true_all, y_pred_all = metric_arrays(y_true_all, y_pred_all)
                val_preds[k] = y_pred_all
                val_targets[k] = y_true_all
                errors = y_pred_all - y_true_all
                history[f"val_mae_{k}"].append(np.mean(np.abs(errors)))
                # Pool every validation row before taking the root; averaging
                # batch RMSEs would overweight a short final batch.
                history[f"val_rmse_{k}"].append(np.sqrt(np.mean(np.square(errors))))

            for metric in ("rmse", "mae"):
                if not valid_heads:
                    history[f"val_{metric}_weighted"].append(float("inf"))
                    continue
                weighted = (
                    sum(
                        loss_weights.get(t, 1.0) * history[f"val_{metric}_{t}"][-1]
                        for t in self.target_names
                    )
                    / weight_sum
                )
                history[f"val_{metric}_weighted"].append(float(weighted))
            if self.selection_position is not None:
                for fmt in ("ppr", "half_ppr", "standard"):
                    if valid_heads:
                        pred_points = predictions_to_fantasy_points(
                            self.selection_position, val_preds, fmt
                        )
                        actual_points = predictions_to_fantasy_points(
                            self.selection_position, val_targets, fmt
                        )
                        errors = pred_points - actual_points
                        rmse = float(np.sqrt(np.mean(np.square(errors))))
                        mae = float(np.mean(np.abs(errors)))
                    else:
                        rmse = mae = float("inf")
                    history[f"val_fantasy_rmse_{fmt}"].append(rmse)
                    history[f"val_fantasy_mae_{fmt}"].append(mae)
            selection_score = history[SELECTION_HISTORY_KEYS[self.selection_metric]][-1]
            if not np.isfinite(selection_score):
                selection_score = float("inf")
            history["val_selection_metric"].append(selection_score)
            if self.epoch_callback is not None:
                # Raises (e.g. optuna.TrialPruned) propagate up to whoever
                # called trainer.train() — that is the intended control flow
                # for tuner-driven pruning. Do NOT swallow. The callback
                # receives the checkpoint-selection score (``selection_metric``)
                # so a tuner prunes on the quantity it selects on; the plateau
                # scheduler below still steps on ``avg_val_loss``.
                self.epoch_callback(epoch, selection_score)

            # Per-epoch wall-clock is a host-side measurement; the
            # ``.item()`` on the loss accumulators and the ``.cpu().numpy()``
            # for MAE above are the only end-of-epoch syncs and they
            # implicitly bound the GPU work, so _epoch_sec captures the
            # correct boundary. Explicit torch.cuda.synchronize() here was
            # hanging on Batch g4dn instances (suspected interaction with
            # PR #267's ThreadPoolExecutor overlap and the nvidia-smi
            # sidecar's NVML polling); not needed for the investigation's
            # accuracy.
            _epoch_sec = time.perf_counter() - _epoch_t0
            _peak_mem_gb = torch.cuda.max_memory_allocated(self.device) / 1024**3 if _cuda else 0.0
            history["epoch_sec"].append(_epoch_sec)
            history["peak_mem_gb"].append(_peak_mem_gb)

            # --- LR Scheduler ---
            self._advance_epoch_schedule(avg_val_loss)

            # Early stopping and checkpoint selection use the same score.
            # Strict improvement keeps the earliest epoch in a tie.
            if np.isfinite(selection_score) and selection_score < self.best_val_metric:
                self.best_val_metric = selection_score
                self.best_epoch = epoch + 1
                self.best_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
                if not _fixed_epochs and self.epochs_without_improvement >= self.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    if self.best_model_state is not None:
                        self.model.load_state_dict(self.best_model_state)
                    else:
                        print("  WARNING: no valid checkpoint saved (non-finite validation score)")
                    break

            # --- Logging ---
            if (epoch + 1) % self.log_every == 0:
                target_errors = " | ".join(
                    f"{t}: RMSE={history[f'val_rmse_{t}'][-1]:.3f}, "
                    f"MAE={history[f'val_mae_{t}'][-1]:.3f}"
                    for t in self.target_names
                )
                print(
                    f"Epoch {epoch + 1:3d} | "
                    f"Train: {avg_train_loss:.4f} | "
                    f"Val: {avg_val_loss:.4f} | "
                    f"{self.selection_metric}: {selection_score:.3f} | "
                    f"epoch_sec={_epoch_sec:.2f} peak_mem_gb={_peak_mem_gb:.3f} | "
                    f"{target_errors}"
                )
        else:
            # Loop completed all n_epochs without early stopping. Without this,
            # the caller would get the last-epoch weights instead of the best
            # checkpoint, silently degrading model quality.
            if not _fixed_epochs and self.best_model_state is not None:
                self.model.load_state_dict(self.best_model_state)

        if refit:
            self.model.eval()
            history["checkpoint_selection"] = {
                "metric": "fixed_refit",
                "epoch": n_epochs,
                "fixed_epochs": True,
                "score": None,
                "validation_curve": [],
                "validation_metrics": {},
            }
            return history
        selected_epoch = len(history["val_selection_metric"]) if _fixed_epochs else self.best_epoch
        # Low-level diagnostics and unscored tuning need the missing score
        # to describe or prune a bad trial. Never score or save its weights.
        if self.require_checkpoint and (
            not selected_epoch
            or not np.isfinite(history["val_selection_metric"][selected_epoch - 1])
        ):
            raise RuntimeError("No finite validation checkpoint selected for scoring or export")
        history["checkpoint_selection"] = {
            "metric": self.selection_metric,
            "scoring_format": "ppr" if self.selection_metric == "fantasy_rmse_ppr" else None,
            "epoch": selected_epoch,
            "score": (
                history["val_selection_metric"][selected_epoch - 1]
                if selected_epoch is not None and selected_epoch > 0
                else None
            ),
            "fixed_epochs": _fixed_epochs,
            "validation_metrics": {
                key: values[selected_epoch - 1]
                for key, values in history.items()
                if selected_epoch is not None
                and selected_epoch > 0
                and key.startswith("val_fantasy_")
            },
            "validation_curve": [
                v if np.isfinite(v) else None for v in history["val_selection_metric"]
            ],
        }
        return history


def plot_training_curves(history: dict, target_names: list[str], save_path: str) -> None:
    """Multi-panel figure for multi-head training."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Overall loss
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Combined Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()

    # Panel 2: Per-target val losses
    for t in target_names:
        key = f"val_loss_{t}"
        if key in history:
            axes[1].plot(history[key], label=t.replace("_", " ").title())
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Per-Target Loss")
    axes[1].set_title("Per-Target Validation Loss")
    axes[1].legend()

    # Older saved histories may predate per-target RMSE.
    metric = "rmse" if any(f"val_rmse_{t}" in history for t in target_names) else "mae"
    for t in target_names:
        key = f"val_{metric}_{t}"
        if key in history:
            axes[2].plot(history[key], label=t.replace("_", " ").title())
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel(metric.upper())
    axes[2].set_title(f"Per-Target Validation {metric.upper()}")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
