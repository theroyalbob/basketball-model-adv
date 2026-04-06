from __future__ import annotations

import hashlib
from dataclasses import dataclass

import polars as pl


def _stable_hash(parts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update("|".join(parts).encode("utf-8"))
    return h.hexdigest()


def _lineup_id(team_id: str, player_ids: list[str]) -> str:
    return _stable_hash(["lineup", team_id] + sorted(player_ids))


@dataclass(frozen=True)
class StintQuality:
    fully_observed: bool
    forward_filled: bool
    backfilled: bool
    unresolved: bool


def build_stints_and_lineups(
    events: pl.DataFrame, *, lookahead_stints: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Segment events into stints at substitution boundaries (and period boundaries),
    then infer 5-man lineups per team via lookahead/backfill.

    Output:
    - stints: one row per stint per game
    - stints_lineups: one row per (stint, team) with inferred lineup_id and player_ids
    """
    required = {
        "game_id",
        "event_idx",
        "period",
        "team_id",
        "player_id",
        "is_sub_in",
        "is_sub_out",
    }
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
    ).with_columns((pl.col("_is_sub_boundary") | pl.col("_is_period_boundary")).alias("_is_boundary"))

    ev = ev.with_columns(pl.col("_is_boundary").cast(pl.Int32).cum_sum().over("game_id").alias("stint_num"))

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

    observed = (
        ev.join(stints, on=["game_id", "stint_num"], how="left")
        .filter(pl.col("player_id").is_not_null() & pl.col("team_id").is_not_null())
        .group_by(["stint_id", "game_id", "stint_num", "team_id"])
        .agg(pl.col("player_id").unique().alias("observed_player_ids"))
        .sort(["game_id", "stint_num", "team_id"])
    )

    inferred = observed.with_columns(
        pl.col("observed_player_ids").alias("inferred_player_ids"),
        pl.lit(False).alias("_forward_filled"),
        pl.lit(False).alias("_backfilled"),
        pl.lit(False).alias("_unresolved"),
    )

    for k in range(1, lookahead_stints + 1):
        nxt = observed.select(
            pl.col("game_id"),
            pl.col("team_id"),
            (pl.col("stint_num") - k).alias("stint_num"),
            pl.col("observed_player_ids").alias(f"_lookahead_{k}"),
        )
        inferred = inferred.join(nxt, on=["game_id", "team_id", "stint_num"], how="left")
        inferred = (
            inferred.with_columns(
                pl.when(pl.col("inferred_player_ids").list.len() < 5)
                .then(
                    pl.concat_list(
                        [
                            pl.col("inferred_player_ids"),
                            pl.col(f"_lookahead_{k}").fill_null(pl.lit([])),
                        ]
                    ).list.unique()
                )
                .otherwise(pl.col("inferred_player_ids"))
                .alias("inferred_player_ids"),
                pl.when(pl.col("observed_player_ids").list.len() < 5)
                .then(True)
                .otherwise(pl.col("_forward_filled"))
                .alias("_forward_filled"),
            )
            .drop(f"_lookahead_{k}")
        )

    inferred = inferred.with_columns(
        pl.when(pl.col("inferred_player_ids").list.len() >= 5)
        .then(pl.col("inferred_player_ids").list.head(5))
        .otherwise(None)
        .alias("_resolved5")
    )

    inferred = inferred.with_columns(
        pl.col("_resolved5")
        .fill_null(strategy="backward")
        .over(["game_id", "team_id"])
        .alias("_bf")
    ).with_columns(
        pl.when(pl.col("inferred_player_ids").list.len() < 5)
        .then(pl.col("_bf"))
        .otherwise(pl.col("inferred_player_ids"))
        .alias("inferred_player_ids"),
        pl.when(pl.col("inferred_player_ids").list.len() < 5)
        .then(True)
        .otherwise(pl.col("_backfilled"))
        .alias("_backfilled"),
    ).drop(["_resolved5", "_bf"])

    inferred = inferred.with_columns(
        (pl.col("inferred_player_ids").is_null() | (pl.col("inferred_player_ids").list.len() < 5)).alias(
            "_unresolved"
        )
    )

    inferred = inferred.with_columns(
        pl.when(pl.col("inferred_player_ids").is_not_null())
        .then(pl.col("inferred_player_ids").list.head(5))
        .otherwise(pl.lit([]))
        .alias("player_ids_5")
    )

    inferred = inferred.with_columns(
        pl.when(pl.col("_unresolved"))
        .then(None)
        .otherwise(pl.col("player_ids_5").list.eval(pl.element().cast(pl.Utf8)))
        .alias("player_ids_5")
    )

    inferred = inferred.with_columns(
        pl.when(pl.col("_unresolved"))
        .then(None)
        .otherwise(
            pl.struct(["team_id", "player_ids_5"]).map_elements(
                lambda s: None
                if s["player_ids_5"] is None
                else _stable_hash(["lineup", str(s["team_id"])] + sorted(list(s["player_ids_5"]))),
                return_dtype=pl.Utf8,
            )
        )
        .alias("lineup_id")
    )

    stints_lineups = inferred.select(
        "stint_id",
        "game_id",
        "stint_num",
        "team_id",
        pl.col("lineup_id"),
        pl.col("player_ids_5").alias("player_ids"),
        pl.col("observed_player_ids"),
        pl.col("_forward_filled").alias("forward_filled"),
        pl.col("_backfilled").alias("backfilled"),
        pl.col("_unresolved").alias("unresolved"),
        (pl.col("_unresolved").not_()).alias("fully_observed"),
    )

    return stints, stints_lineups
