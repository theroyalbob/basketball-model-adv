from __future__ import annotations

from pathlib import Path

import polars as pl

from bbgamble.pbp.event_roles import load_event_roles


def build_event_type_catalog(
    events_df: pl.DataFrame, *, roles_path: Path | None = None
) -> pl.DataFrame:
    """
    One row per (season_start_year, event_type) with coverage and sample stats.
    """
    if "event_type" not in events_df.columns:
        raise ValueError("events_df must contain event_type")
    ev = events_df
    if "season_start_year" not in ev.columns:
        ev = ev.with_columns(pl.lit(None).cast(pl.Int32).alias("season_start_year"))

    roles = load_event_roles(roles_path)
    roles_l = roles.with_columns(pl.col("event_type").str.to_lowercase().alias("_et_key"))

    total_per_season = ev.group_by("season_start_year").agg(pl.len().alias("_season_rows"))

    stats = (
        ev.group_by(["season_start_year", "event_type"])
        .agg(
            pl.len().alias("n_rows"),
            pl.n_unique("game_id").alias("n_games"),
            pl.col("team_id").is_null().sum().alias("n_null_team_id"),
            pl.col("player_id").is_null().sum().alias("n_null_player_id"),
        )
        .join(total_per_season, on="season_start_year", how="left")
        .with_columns((pl.col("n_rows") / pl.col("_season_rows")).alias("pct_of_season"))
        .drop("_season_rows")
    )

    sample_sort = ["season_start_year", "event_type"] + (
        ["event_idx"] if "event_idx" in ev.columns else []
    )
    samples = (
        ev.filter(pl.col("description").is_not_null())
        .sort(sample_sort)
        .group_by(["season_start_year", "event_type"])
        .agg(
            pl.first("game_id").alias("sample_game_id"),
            pl.first("description").alias("sample_description"),
        )
    )

    out = stats.join(samples, on=["season_start_year", "event_type"], how="left")

    if "is_sub_inferred" in ev.columns:
        subinf = (
            ev.group_by(["season_start_year", "event_type"])
            .agg(pl.col("is_sub_inferred").fill_null(False).sum().alias("n_sub_inferred"))
        )
        out = out.join(subinf, on=["season_start_year", "event_type"], how="left")
    else:
        out = out.with_columns(pl.lit(0).alias("n_sub_inferred"))

    out = out.with_columns(pl.col("event_type").str.to_lowercase().alias("_et_key"))
    out = out.join(
        roles_l.select(
            pl.col("_et_key"),
            pl.col("pipeline_role"),
            pl.col("notes").alias("role_notes"),
        ),
        on="_et_key",
        how="left",
    ).drop("_et_key")

    return out.sort(["season_start_year", "n_rows"], descending=[False, True])
