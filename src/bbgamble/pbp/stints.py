from __future__ import annotations

import hashlib
from dataclasses import dataclass

import polars as pl

from bbgamble.pbp.lineup_state import build_lineups_state_machine
from bbgamble.pbp.stint_segment import attach_stint_ids


def _stable_hash(parts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update("|".join(parts).encode("utf-8"))
    return h.hexdigest()


@dataclass(frozen=True)
class StintQuality:
    fully_observed: bool
    forward_filled: bool
    backfilled: bool
    unresolved: bool


def _lookahead_lineups(
    ev: pl.DataFrame, stints: pl.DataFrame, *, lookahead_stints: int
) -> pl.DataFrame:
    observed = (
        ev.filter(pl.col("player_id").is_not_null() & pl.col("team_id").is_not_null())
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

    return inferred.select(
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
    ).with_columns(pl.lit("lookahead").alias("lineup_mechanism"))


def _merge_lineups_state_and_lookahead(sm: pl.DataFrame, fb: pl.DataFrame) -> pl.DataFrame:
    """Where state machine row is unresolved, fill from lookahead table."""
    fb2 = fb.select(
        "stint_id",
        "team_id",
        pl.col("lineup_id").alias("_fb_lid"),
        pl.col("player_ids").alias("_fb_pids"),
        pl.col("unresolved").alias("_fb_unres"),
        pl.col("forward_filled").alias("_fb_ff"),
        pl.col("backfilled").alias("_fb_bf"),
    )
    j = sm.with_columns(pl.col("unresolved").alias("_sm_unres")).join(
        fb2, on=["stint_id", "team_id"], how="left"
    )
    unresolved_new = (
        pl.when(pl.col("_sm_unres"))
        .then(pl.col("_fb_unres").fill_null(True))
        .otherwise(pl.col("unresolved"))
    )
    return (
        j.with_columns(
            pl.when(pl.col("_sm_unres"))
            .then(pl.col("_fb_lid"))
            .otherwise(pl.col("lineup_id"))
            .alias("lineup_id"),
            pl.when(pl.col("_sm_unres"))
            .then(pl.col("_fb_pids"))
            .otherwise(pl.col("player_ids"))
            .alias("player_ids"),
            unresolved_new.alias("unresolved"),
            pl.when(pl.col("_sm_unres"))
            .then(pl.col("_fb_ff"))
            .otherwise(pl.col("forward_filled"))
            .alias("forward_filled"),
            pl.when(pl.col("_sm_unres"))
            .then(pl.col("_fb_bf"))
            .otherwise(pl.col("backfilled"))
            .alias("backfilled"),
            unresolved_new.fill_null(False).not_().alias("fully_observed"),
            pl.when(pl.col("_sm_unres") & pl.col("_fb_unres").not_())
            .then(pl.lit("lookahead_fallback"))
            .otherwise(pl.lit("state_machine"))
            .alias("lineup_mechanism"),
        )
        .drop("_sm_unres", "_fb_lid", "_fb_pids", "_fb_unres", "_fb_ff", "_fb_bf")
    )


def build_stints_and_lineups(
    events: pl.DataFrame,
    *,
    lookahead_stints: int,
    use_state_machine: bool = True,
    lookahead_fallback: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Segment stints via attach_stint_ids; lineups via state machine with optional lookahead fallback.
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

    ev, stints = attach_stint_ids(events)

    if use_state_machine:
        sm = build_lineups_state_machine(ev, stints)
        if lookahead_fallback:
            fb = _lookahead_lineups(ev, stints, lookahead_stints=lookahead_stints)
            out = _merge_lineups_state_and_lookahead(sm, fb)
        else:
            out = sm
        return stints, out

    fb = _lookahead_lineups(ev, stints, lookahead_stints=lookahead_stints)
    return stints, fb
