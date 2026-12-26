"""Unit tests for ``src.shared.feature_cache``."""

from __future__ import annotations

import os
import pickle
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from src.shared import feature_cache


def _toy_df(seed: int = 0) -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0 + seed]})


def _toy_cfg(name: str = "fnA") -> dict:
    """Minimal cfg matching the keys ``cache_key`` reads."""

    def filter_fn(df):
        return df

    filter_fn.__qualname__ = f"toy.{name}.filter_fn"

    def compute_targets_fn(df):
        return df

    compute_targets_fn.__qualname__ = f"toy.{name}.compute_targets_fn"

    def get_feature_columns_fn():
        return ["a", "b"]

    get_feature_columns_fn.__qualname__ = f"toy.{name}.get_feature_columns_fn"

    def add_features_fn(*args, **kwargs):
        return args

    add_features_fn.__qualname__ = f"toy.{name}.add_features_fn"

    def fill_nans_fn(*args):
        return args

    fill_nans_fn.__qualname__ = f"toy.{name}.fill_nans_fn"

    return {
        "filter_fn": filter_fn,
        "compute_targets_fn": compute_targets_fn,
        "get_feature_columns_fn": get_feature_columns_fn,
        "add_features_fn": add_features_fn,
        "fill_nans_fn": fill_nans_fn,
        "specific_features": ["a"],
        "targets": ["y"],
        "attn_history_stats": ["a"],
        "opp_attn_history_stats": [],
        "attn_static_features": ["a"],
    }


@pytest.fixture(autouse=True)
def _clear_cache(tmp_path, monkeypatch):
    """Isolate every test with a per-test cache dir + clean LRU."""
    monkeypatch.setattr(feature_cache, "CACHE_ROOT", tmp_path / "features")
    feature_cache.clear_in_memory_cache()
    monkeypatch.delenv("FF_FEATURE_CACHE_DISABLE", raising=False)
    yield
    feature_cache.clear_in_memory_cache()


@pytest.mark.unit
class TestCacheKey:
    def test_callback_identity_includes_exception_handlers(self):
        def select(row):
            try:
                return row["missing"]
            except KeyError:
                return 0

        assert select({}) == 0
        before = feature_cache._callable_fingerprint(select)
        # Hold bytecode, constants, and function name fixed. Only the handler changes.
        select.__code__ = select.__code__.replace(co_exceptiontable=b"")
        with pytest.raises(KeyError):
            select({})
        assert feature_cache._callable_fingerprint(select) != before

    def test_callback_identity_includes_complex_constants(self):
        def phase(week):
            return week * (1 + 2j)

        before = feature_cache._callable_fingerprint(phase)
        assert phase(2) == 2 + 4j
        assert feature_cache._callable_fingerprint(phase) == before
        phase.__code__ = (lambda week: week * (1 + 3j)).__code__
        assert feature_cache._callable_fingerprint(phase) != before

    def test_callback_identity_survives_string_interning(self):
        def select(row):
            return row["feature cache test column"][1:5:2]

        before = feature_cache._callable_fingerprint(select)
        column = sys.intern(next(c for c in select.__code__.co_consts if isinstance(c, str)))
        assert select({column: "abcdef"}) == "bd"
        assert feature_cache._callable_fingerprint(select) == before

    @pytest.mark.parametrize("position", ["K", "DST"])
    def test_deferred_native_fill_tracks_the_bound_function(self, position):
        from src.shared.position_data import with_fold_imputation

        cfg = with_fold_imputation(position, _toy_cfg())
        same = with_fold_imputation(position, _toy_cfg())
        other = with_fold_imputation(position, _toy_cfg("changed"))
        before = feature_cache.preparation_identity(position, cfg)
        assert "0x" not in str(feature_cache._callable_fingerprint(cfg["fill_nans_fn"]))
        assert feature_cache.preparation_identity(position, same) == before
        same["fill_nans_fn"] = other["fill_nans_fn"]
        assert feature_cache.preparation_identity(position, same) != before

    @pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
    def test_production_recipes_have_stable_complete_identity(self, position):
        from src.shared.registry import get_config

        cfg = get_config(position)
        df = _toy_df()
        assert feature_cache._config_fingerprint(cfg)["feature_cols"] == list(
            cfg["get_feature_columns_fn"]()
        )
        assert feature_cache.cache_key(position, df, df, None, cfg) == feature_cache.cache_key(
            position, df.copy(), df.copy(), None, cfg
        )

    def test_bound_filter_identity_includes_position(self):
        from functools import partial

        from src.shared.position_data import filter_to_position

        def identity(pos):
            return feature_cache._callable_fingerprint(partial(filter_to_position, pos_code=pos))

        assert identity("RB") == identity("RB")
        assert identity("QB") != identity("RB")

    @pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE"])
    def test_split_branches_agree_until_a_shared_preparation_source_changes(
        self, position, monkeypatch
    ):
        from src.batch.train import _branch_config
        from src.training.contracts import resolve_recipe

        cpu = resolve_recipe(position, _branch_config(position, "cpu"))
        nn = resolve_recipe(position, _branch_config(position, "nn"))
        expected = feature_cache.preparation_identity(position, cpu)
        assert feature_cache.preparation_identity(position, nn) == expected

        # Keep the position callbacks unchanged. The implementations of the
        # grouped windows and scoring helpers live in shared source files.
        fingerprint = feature_cache._file_fingerprint
        for module in ("feature_build.py", "aggregate_targets.py"):
            source = feature_cache._SOURCE_ROOT / "src/shared" / module
            monkeypatch.setattr(
                feature_cache,
                "_file_fingerprint",
                lambda path, changed=source: "modified" if path == changed else fingerprint(path),
            )
            assert feature_cache.preparation_identity(position, nn) != expected

    def test_same_inputs_yield_same_key(self):
        df = _toy_df()
        cfg = _toy_cfg()
        k1 = feature_cache.cache_key("RB", df, df, None, cfg)
        k2 = feature_cache.cache_key("RB", df.copy(), df.copy(), None, cfg)
        assert k1 == k2

    def test_different_position_yields_different_key(self):
        df = _toy_df()
        cfg = _toy_cfg()
        k_rb = feature_cache.cache_key("RB", df, df, None, cfg)
        k_qb = feature_cache.cache_key("QB", df, df, None, cfg)
        assert k_rb != k_qb

    def test_different_data_yields_different_key(self):
        cfg = _toy_cfg()
        k1 = feature_cache.cache_key("RB", _toy_df(0), _toy_df(0), None, cfg)
        k2 = feature_cache.cache_key("RB", _toy_df(1), _toy_df(0), None, cfg)
        assert k1 != k2

    def test_different_config_yields_different_key(self):
        df = _toy_df()
        k1 = feature_cache.cache_key("RB", df, df, None, _toy_cfg("A"))
        k2 = feature_cache.cache_key("RB", df, df, None, _toy_cfg("B"))
        assert k1 != k2

    def test_test_df_none_vs_empty_differ(self):
        df = _toy_df()
        cfg = _toy_cfg()
        k_none = feature_cache.cache_key("RB", df, df, None, cfg)
        k_empty = feature_cache.cache_key("RB", df, df, df.iloc[:0], cfg)
        assert k_none != k_empty

    def test_resolved_feature_columns_and_order_invalidate(self):
        columns = ["a"]
        cfg = _toy_cfg()
        cfg["get_feature_columns_fn"] = lambda: list(columns)
        df = _toy_df()

        def compute():
            return tuple(columns)

        assert feature_cache.load_or_compute("RB", df, df, None, cfg, compute) == ("a",)
        columns.append("b")
        assert feature_cache.load_or_compute("RB", df, df, None, cfg, compute) == ("a", "b")
        columns.reverse()
        assert feature_cache.load_or_compute("RB", df, df, None, cfg, compute) == ("b", "a")

    def test_same_named_changed_callback_invalidates(self):
        df = _toy_df()
        cfg = _toy_cfg()
        before = feature_cache.cache_key("RB", df, df, None, cfg)
        namespace = {}
        exec("def filter_fn(df):\n    return df.iloc[1:]", namespace)
        replacement = namespace["filter_fn"]
        replacement.__qualname__ = cfg["filter_fn"].__qualname__
        replacement.__module__ = cfg["filter_fn"].__module__
        cfg["filter_fn"] = replacement
        assert feature_cache.cache_key("RB", df, df, None, cfg) != before

    def test_code_identity_ignores_compiler_metadata_but_keeps_bindings(self):
        def factory(offset, default):
            def callback(value=default):
                return value + offset

            return callback

        fn = factory(1, 2)
        copied = types.FunctionType(
            fn.__code__.replace(co_firstlineno=1000),
            fn.__globals__,
            argdefs=fn.__defaults__,
            closure=fn.__closure__,
        )
        fingerprint = feature_cache._callable_fingerprint
        assert fingerprint(fn) == fingerprint(copied)
        assert fingerprint(fn) != fingerprint(factory(3, 2))
        assert fingerprint(fn) != fingerprint(factory(1, 3))

    def test_unusual_constants_do_not_collapse_callback_identity(self):
        def callback():
            return 2j

        constants = tuple(3j if item == 2j else item for item in callback.__code__.co_consts)
        other = types.FunctionType(
            callback.__code__.replace(co_consts=constants), callback.__globals__
        )
        assert callback() == 2j and other() == 3j
        fingerprint = feature_cache._callable_fingerprint
        assert fingerprint(callback)["code"] != fingerprint(other)["code"]

    def test_helper_source_change_invalidates(self, tmp_path, monkeypatch):
        source = tmp_path / "helper.py"
        source.write_text("def helper(): return 1\n")
        monkeypatch.setattr(feature_cache, "_PREPARATION_SOURCES", (str(source),))
        df, cfg = _toy_df(), _toy_cfg()
        before = feature_cache.cache_key("RB", df, df, None, cfg)
        source.write_text("def helper(): return 2\n")
        assert feature_cache.cache_key("RB", df, df, None, cfg) != before

    @pytest.mark.parametrize("kind", ["schedules", "team_stats"])
    def test_side_input_content_change_invalidates_with_same_stat(
        self, kind, tmp_path, monkeypatch
    ):
        from src.shared import team_box_score, weather_features

        monkeypatch.setattr(weather_features, "CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(weather_features, "SEASONS", [2025])
        monkeypatch.setattr(team_box_score, "CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(team_box_score, "SEASONS", [2025])
        path = tmp_path / f"{kind}_2025_2025.parquet"
        path.write_bytes(b"old snapshot")
        stat = path.stat()
        df, cfg = _toy_df(), _toy_cfg()
        before = feature_cache.cache_key("RB", df, df, None, cfg)
        path.write_bytes(b"new snapshot")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert path.stat().st_size == stat.st_size
        assert feature_cache.cache_key("RB", df, df, None, cfg) != before

    def test_frame_schema_and_index_invalidate(self):
        df, cfg = _toy_df(), _toy_cfg()
        before = feature_cache.cache_key("RB", df, df, None, cfg)
        assert feature_cache.cache_key("RB", df.astype({"a": "float64"}), df, None, cfg) != before
        reindexed = df.set_axis([3, 4, 5])
        assert feature_cache.cache_key("RB", reindexed, df, None, cfg) != before

    def test_training_hyperparameters_do_not_invalidate(self):
        df, cfg = _toy_df(), _toy_cfg()
        before = feature_cache.cache_key("RB", df, df, None, cfg)
        cfg.update(nn_lr=0.123, nn_epochs=999, attn_static_features=["b"])
        assert feature_cache.cache_key("RB", df, df, None, cfg) == before

    def test_numpy_runtime_change_invalidates(self, monkeypatch):
        df, cfg = _toy_df(), _toy_cfg()
        before = feature_cache.cache_key("RB", df, df, None, cfg)
        monkeypatch.setattr(feature_cache.np, "__version__", "different-runtime")
        assert feature_cache.cache_key("RB", df, df, None, cfg) != before


@pytest.mark.unit
class TestLoadOrCompute:
    @pytest.mark.parametrize(("position", "alternate"), [("WR", "TE"), ("TE", "WR")])
    def test_receiver_helper_binding_invalidates_prepared_frames(
        self, monkeypatch, position, alternate
    ):
        from functools import partial
        from importlib import import_module

        from src.shared.registry import get_config
        from tests.wr.conftest import make_wr_player_games

        features = import_module(f"src.{position.lower()}.features")
        cfg = get_config(position)
        df = make_wr_player_games().assign(receiving_tds=0)
        calls = []

        def compute():
            calls.append(1)
            return cfg["add_features_fn"](df.copy(), df.copy(), df.copy())

        def load():
            return feature_cache.load_or_compute(position, df, df, df, cfg, compute)[0]

        original = features._compute_features
        before = feature_cache.preparation_identity(position, cfg)
        assert f"team_{position.lower()}_target_share_L3" in load()
        rebound = partial(features.compute_receiver_features, position=alternate)
        monkeypatch.setattr(features, "_compute_features", rebound)
        assert feature_cache.preparation_identity(position, cfg) != before
        assert f"team_{alternate.lower()}_target_share_L3" in load()
        feature_cache.clear_in_memory_cache()
        monkeypatch.setattr(features, "_compute_features", original)
        assert f"team_{position.lower()}_target_share_L3" in load()
        assert len(calls) == 2

    def test_miss_then_hit_in_memory(self):
        df = _toy_df()
        cfg = _toy_cfg()
        calls = []

        def compute():
            calls.append(1)
            return ("value", 42)

        v1 = feature_cache.load_or_compute("RB", df, df, None, cfg, compute)
        v2 = feature_cache.load_or_compute("RB", df, df, None, cfg, compute)
        assert v1 == ("value", 42)
        assert v2 == ("value", 42)
        # compute_fn called exactly once — second call hit the LRU
        assert sum(calls) == 1

    def test_disk_persists_across_lru_eviction(self):
        df = _toy_df()
        cfg = _toy_cfg()
        calls = []

        def compute():
            calls.append(1)
            return ("disk_value",)

        feature_cache.load_or_compute("RB", df, df, None, cfg, compute)
        feature_cache.clear_in_memory_cache()  # Force LRU miss
        v = feature_cache.load_or_compute(
            "RB", df, df, None, cfg, lambda: pytest.fail("should not recompute")
        )
        assert v == ("disk_value",)
        assert sum(calls) == 1

    def test_disabled_bypasses_cache(self, monkeypatch):
        monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")
        df = _toy_df()
        cfg = _toy_cfg()
        calls = []

        def compute():
            calls.append(1)
            return ("x",)

        feature_cache.load_or_compute("RB", df, df, None, cfg, compute)
        feature_cache.load_or_compute("RB", df, df, None, cfg, compute)
        # Disabled: every call recomputes, neither layer used
        assert sum(calls) == 2

    def test_corrupt_disk_entry_recovers(self, tmp_path):
        df = _toy_df()
        cfg = _toy_cfg()

        # Pre-populate
        feature_cache.load_or_compute("RB", df, df, None, cfg, lambda: ("good",))

        # Corrupt the disk entry
        key = feature_cache.cache_key("RB", df, df, None, cfg)
        path = feature_cache._cache_path("RB", key)
        path.write_bytes(b"not a pickle")

        # Drop LRU so the disk path is exercised
        feature_cache.clear_in_memory_cache()

        v = feature_cache.load_or_compute("RB", df, df, None, cfg, lambda: ("recovered",))
        assert v == ("recovered",)

    def test_disabled_does_not_resolve_identity(self, monkeypatch):
        monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")
        monkeypatch.setattr(feature_cache, "cache_key", lambda *args: pytest.fail("cache used"))
        assert feature_cache.load_or_compute(
            "RB", _toy_df(), _toy_df(), None, {}, lambda: (1,)
        ) == (1,)

    def test_side_input_created_during_compute_is_not_cached(self, monkeypatch):
        identity = {"snapshot": None}
        monkeypatch.setattr(feature_cache, "_side_input_fingerprint", lambda: dict(identity))
        df, cfg = _toy_df(), _toy_cfg()
        old_key = feature_cache.cache_key("RB", df, df, None, cfg)

        def compute():
            identity["snapshot"] = "created"
            return ("value",)

        assert feature_cache.load_or_compute("RB", df, df, None, cfg, compute) == ("value",)
        assert feature_cache._lru_get(old_key) is None
        assert not feature_cache._cache_path("RB", old_key).exists()

    def test_concurrent_writers_use_unique_temporary_files(self, monkeypatch):
        df, cfg = _toy_df(), _toy_cfg()
        barrier = threading.Barrier(2)
        original_dump = pickle.dump
        temporary_names = []

        def synchronized_dump(value, stream, **kwargs):
            temporary_names.append(stream.name)
            barrier.wait(timeout=10)
            original_dump(value, stream, **kwargs)

        monkeypatch.setattr(feature_cache.pickle, "dump", synchronized_dump)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(
                    feature_cache.load_or_compute,
                    "RB",
                    df,
                    df,
                    None,
                    cfg,
                    lambda value=value: (value,),
                )
                for value in ("first", "second")
            ]
            assert {future.result() for future in futures} == {("first",), ("second",)}
        assert len(set(temporary_names)) == 2
        path = feature_cache._cache_path("RB", feature_cache.cache_key("RB", df, df, None, cfg))
        with path.open("rb") as stream:
            assert pickle.load(stream) in {("first",), ("second",)}
        assert not list(path.parent.glob("*.tmp"))
