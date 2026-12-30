"""Print research-store counts for features, labels, and shadow predictions."""

from __future__ import annotations

from typing import Callable

from market_intel.config import research_db_path
from market_intel.ml.sqlite import SqliteResearchStore


def format_ml_status(store: SqliteResearchStore, *, research_path: str) -> tuple[str, ...]:
    snapshot = store.status(research_path=research_path)
    by_source = snapshot.features_by_source
    source_bits = ", ".join(f"{name}={count}" for name, count in sorted(by_source.items())) or "none"
    win = f"{snapshot.win_rate:.2%}"
    return (
        "Market-intel ML research status — PAPER/PRACTICE ONLY",
        f"Research DB     : {snapshot.research_path}",
        f"Features        : {snapshot.features_total} ({source_bits})",
        f"Labeled         : {snapshot.labeled_outcomes}",
        f"Unlabeled       : {snapshot.unlabeled_features}",
        f"TP / SL / TIME  : {snapshot.tp} / {snapshot.sl} / {snapshot.timeout}",
        f"Win rate        : {win}",
        f"Predictions     : {snapshot.predictions}",
    )


def run_ml_status(
    *,
    research_file: str | None = None,
    out: Callable[[str], None] | None = None,
) -> int:
    printer = out or print
    path = research_db_path(research_file)
    store = SqliteResearchStore(path)
    try:
        for line in format_ml_status(store, research_path=path):
            printer(line)
        return 0
    finally:
        store.close()
