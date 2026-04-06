from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass
class ValidationResult:
    ok: bool
    messages: list[str]


def validate_events(events_df: pl.DataFrame) -> ValidationResult:
    messages: list[str] = []
    ev = events_df.sort(["game_id", "event_idx"])

    if ev.filter(pl.col("game_id").is_null()).height > 0:
        messages.append("null game_id rows present")

    if "period" in ev.columns and ev.filter(pl.col("period").is_null()).height > 0:
        messages.append("null period rows present")

    # Monotonic event_idx per game
    idx_diff = ev.with_columns(
        (pl.col("event_idx") - pl.col("event_idx").shift(1).over("game_id")).alias("_d")
    ).filter(pl.col("_d").is_not_null() & (pl.col("_d") <= 0))
    if idx_diff.height > 0:
        messages.append("event_idx not strictly increasing within at least one game")

    if "home_score" in ev.columns and "away_score" in ev.columns:
        for col in ("home_score", "away_score"):
            bad = (
                ev.with_columns(
                    (
                        pl.col(col).cast(pl.Float64)
                        - pl.col(col).cast(pl.Float64).shift(1).over("game_id")
                    ).alias("_ds")
                )
                .filter(pl.col("_ds").is_not_null() & (pl.col("_ds") < 0))
            )
            if bad.height > 0:
                messages.append(f"{col} decreases within at least one game")
                break

    return ValidationResult(ok=len(messages) == 0, messages=messages)


def find_new_event_types(
    catalog_new: pl.DataFrame, catalog_baseline: pl.DataFrame
) -> pl.DataFrame:
    """Rows in catalog_new (season_start_year, event_type) not in baseline."""
    k = ["season_start_year", "event_type"]
    b = catalog_baseline.select(k).unique()
    n = catalog_new.select(k).unique()
    return n.join(b, on=k, how="anti")
