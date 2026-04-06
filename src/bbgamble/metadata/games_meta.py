from __future__ import annotations

from pathlib import Path

import polars as pl

from bbgamble.io.parquet import read_parquet


def build_games_meta_from_curated_events(curated_dir: Path) -> pl.DataFrame:
    """
    game_id, season_start_year, game_date (nullable), n_event_rows.
    """
    paths = sorted((curated_dir / "events").glob("season_start=*/events.parquet"))
    parts: list[pl.DataFrame] = []
    for p in paths:
        season = int(p.parent.name.split("=")[-1])
        ev = read_parquet(p)
        if "game_date" in ev.columns:
            gdd = ev.group_by("game_id").agg(
                pl.len().alias("n_event_rows"),
                pl.col("game_date").drop_nulls().min().alias("game_date"),
            )
        else:
            gdd = ev.group_by("game_id").agg(pl.len().alias("n_event_rows")).with_columns(
                pl.lit(None).cast(pl.Utf8).alias("game_date")
            )
        parts.append(gdd.with_columns(pl.lit(season).alias("season_start_year")))
    if not parts:
        return pl.DataFrame(
            schema={
                "game_id": pl.Utf8,
                "season_start_year": pl.Int32,
                "game_date": pl.Utf8,
                "n_event_rows": pl.Int64,
            }
        )
    return pl.concat(parts).unique(subset=["game_id", "season_start_year"], keep="last")
