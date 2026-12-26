"""Pure evaluation contracts and metrics, independent of execution entrypoints."""

# These labels are also used by the serving image, which does not install sklearn.
MODELS = {
    "Ridge": "pred_ridge_total",
    "NN": "pred_nn_total",
    "Attention NN": "pred_attn_nn_total",
    "LightGBM": "pred_lgbm_total",
}
MODEL_COLUMNS = {**MODELS, "TabPFN": "pred_tabpfn_total"}
