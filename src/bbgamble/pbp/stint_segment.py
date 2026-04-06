from __future__ import annotations

import polars as pl


def attach_stint_ids(events: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Sort events, compute stint boundaries (substitution or period change), attach stint_num and stint_id.
    Adds sub_boundary_reason: period | substitution | none
    """
    required = {"game_id", "event_idx", "period", "is_sub_in", "is_sub_out"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"events missing required columns: {sorted(missing)}")

    ev = events.sort(["game_id", "event_idx"])
    ev = ev.with_columns(
        (
            pl.col("is_sub_in").fill_null(False) | pl.col("is_sub_out").fill_null(False)
        ).alias("_is_sub_boundary")
    ).with_columns(
        (pl.col("period") != pl.col("period").shift(1).over("game_id"))
        .fill_null(True)
        .alias("_is_period_boundary")
    )
    ev = ev.with_columns(
        pl.when(pl.col("_is_period_boundary"))
        .then(pl.lit("period"))
        .when(pl.col("_is_sub_boundary"))
        .then(pl.lit("substitution"))
        .otherwise(pl.lit("none"))
        .alias("sub_boundary_reason")
    ).with_columns(
        (pl.col("_is_sub_boundary") | pl.col("_is_period_boundary")).alias("_is_boundary")
    )
    ev = ev.with_columns(
        pl.col("_is_boundary").cast(pl.Int32).cum_sum().over("game_id").alias("stint_num")
    ).drop("_is_sub_boundary", "_is_period_boundary", "_is_boundary")

    stints = (
        ev.group_by(["game_id", "stint_num"])
        .agg(
            pl.min("event_idx").alias("start_event_idx"),
            pl.max("event_idx").alias("end_event_idx"),
            pl.first("period").alias("period"),
        )
        .with_columns(
            pl.concat_str(
                [pl.col("game_id"), pl.lit(":"), pl.col("stint_num").cast(pl.Utf8)]
            ).alias("stint_id")
        )
        .select(["stint_id", "game_id", "stint_num", "period", "start_event_idx", "end_event_idx"])
        .sort(["game_id", "stint_num"])
    )
    ev = ev.join(stints.select(["stint_id", "game_id", "stint_num"]), on=["game_id", "stint_num"], how="left")
    return ev, stints
