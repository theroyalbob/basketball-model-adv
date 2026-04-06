from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from bbgamble import __version__
from bbgamble.pbp.event_roles import load_event_roles


def build_stint_transition_counts(
    *,
    events: pl.DataFrame,
    stints: pl.DataFrame,
    event_roles_path: Path | None = None,
) -> pl.DataFrame:
    """
    Within each stint, count adjacent (prev_state, model_state) pairs.
    """
    roles = load_event_roles(event_roles_path)
    ev = events.sort(["game_id", "event_idx"])
    ev = ev.join(
        stints.select(["stint_id", "game_id", "start_event_idx", "end_event_idx"]),
        on="game_id",
        how="left",
    ).filter(
        (pl.col("event_idx") >= pl.col("start_event_idx"))
        & (pl.col("event_idx") <= pl.col("end_event_idx"))
    )

    r = roles.with_columns(pl.col("event_type").str.to_lowercase().alias("_ek"))
    ev = ev.with_columns(pl.col("event_type").str.to_lowercase().alias("_ek")).join(
        r.select(pl.col("_ek"), pl.col("pipeline_role")),
        on="_ek",
        how="left",
    )
    ev = ev.with_columns(pl.col("pipeline_role").fill_null("unknown").alias("pipeline_role"))
    ev = ev.with_columns(
        pl.when(pl.col("pipeline_role") == "sub")
        .then(pl.lit("stoppage"))
        .when(pl.col("pipeline_role") == "period")
        .then(pl.lit("stoppage"))
        .when(pl.col("pipeline_role") == "timeout")
        .then(pl.lit("stoppage"))
        .when(pl.col("pipeline_role") == "foul")
        .then(pl.lit("foul"))
        .otherwise(pl.lit("play"))
        .alias("model_state")
    )

    ev = ev.sort(["game_id", "stint_id", "event_idx"])
    ev = ev.with_columns(
        pl.col("model_state").shift(1).over(["game_id", "stint_id"]).alias("prev_state")
    )
    pairs = (
        ev.filter(pl.col("prev_state").is_not_null())
        .group_by(["game_id", "stint_id", "prev_state", "model_state"])
        .agg(pl.len().alias("n"))
    )

    as_of = datetime.now(timezone.utc).isoformat()
    return pairs.with_columns(
        pl.lit(__version__).alias("build_version"),
        pl.lit(as_of).alias("as_of_utc"),
        pl.lit("transitions_v1").alias("schema_version"),
    )
