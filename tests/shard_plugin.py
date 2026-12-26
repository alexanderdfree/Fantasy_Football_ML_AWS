"""Lightweight pytest plugin exposing ``--lane`` and ``--shard`` filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests import file_shards


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("file-shards")
    group.addoption(
        "--lane",
        choices=file_shards.LANES,
        default="all",
        help="Select test lane: all, parallel, serial, workers, or deadline",
    )
    group.addoption(
        "--shard",
        default=None,
        help="Optional duration-balanced file shard I/N (e.g. --shard=1/4)",
    )


def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:
    lane = config.getoption("--lane")
    if lane != "all":
        file_shards.deselect_items(
            config, items, lambda item: file_shards.in_other_lane(item, lane)
        )

    raw_shard = config.getoption("--shard")
    if raw_shard:
        index, count = file_shards.parse_shard(raw_shard)
        root = Path(str(config.rootpath))
        all_files = file_shards.suite_files(root)
        weights = (
            file_shards.load_weights(file_shards.SHARD_WEIGHTS_PATH)
            if file_shards.SHARD_WEIGHTS_PATH.is_file()
            else {}
        )
        mine = frozenset(file_shards.partition(all_files, weights, count)[index - 1])
        known = frozenset(all_files)
        file_shards.deselect_items(
            config,
            items,
            lambda item: file_shards.in_other_shard(Path(str(item.path)), root, known, mine),
        )
