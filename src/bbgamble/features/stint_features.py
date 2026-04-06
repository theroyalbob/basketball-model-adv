from __future__ import annotations

import hashlib

import polars as pl


def _stable_hash(parts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update("|".join(parts).encode("utf-8"))
    return h.hexdigest()


def _matchup_id(off_lineup_id: str, def_lineup_id: str) -> str:
    return _stable_hash(["matchup", off_lineup_id, def_lineup_id])


def build_stint_features(
    *, events: pl.DataFrame, stints: pl.DataFrame, stints_lineups: pl.DataFrame
) -> pl.DataFrame:
    ev = events.sort(["game_id", "event_idx"])

    # Attach stint_id to each event.
    ev = (
        ev.join(
            stints.select(["stint_id", "game_id", "start_event_idx", "end_event_idx"]),
            on="game_id",
            how="left",
        )
        .filter((pl.col("event_idx") >= pl.col("start_event_idx")) & (pl.col("event_idx") <= pl.col("end_event_idx")))
        .drop(["start_event_idx", "end_event_idx"])
    )

    event_counts = (
        ev.group_by(["game_id", "stint_id", "event_type"])
        .agg(pl.len().alias("n"))
        .pivot(index=["game_id", "stint_id"], on="event_type", values="n")
        .fill_null(0)
    )

    score = (
        ev.group_by(["game_id", "stint_id"])
        .agg(
            pl.first("home_score").alias("home_score_start"),
            pl.last("home_score").alias("home_score_end"),
            pl.first("away_score").alias("away_score_start"),
            pl.last("away_score").alias("away_score_end"),
        )
        .with_columns(
            (pl.col("home_score_end") - pl.col("home_score_start")).alias("home_points"),
            (pl.col("away_score_end") - pl.col("away_score_start")).alias("away_points"),
        )
    )

    poss_team = (
        ev.filter(pl.col("possession_team_id").is_not_null())
        .group_by(["game_id", "stint_id", "possession_team_id"])
        .agg(pl.len().alias("n"))
        .sort(["game_id", "stint_id", "n"], descending=[False, False, True])
        .group_by(["game_id", "stint_id"])
        .agg(pl.first("possession_team_id").alias("off_team_id"))
    )

    lineups = stints_lineups.select(["game_id", "stint_id", "team_id", "lineup_id", "unresolved"])

    feat = stints.join(poss_team, on=["game_id", "stint_id"], how="left")

    def_team = (
        stints_lineups.group_by(["game_id", "stint_id"])
        .agg(pl.col("team_id").unique().alias("_teams"))
        .with_columns(
            pl.when(pl.col("_teams").list.len() == 2)
            .then(pl.col("_teams").list.get(0, null_on_oob=True))
            .otherwise(None)
            .alias("_t0"),
            pl.when(pl.col("_teams").list.len() == 2)
            .then(pl.col("_teams").list.get(1, null_on_oob=True))
            .otherwise(None)
            .alias("_t1"),
        )
        .select(["game_id", "stint_id", "_t0", "_t1"])
    )

    feat = feat.join(def_team, on=["game_id", "stint_id"], how="left").with_columns(
        pl.when(pl.col("off_team_id").is_null())
        .then(None)
        .when(pl.col("_t0") == pl.col("off_team_id"))
        .then(pl.col("_t1"))
        .otherwise(pl.col("_t0"))
        .alias("def_team_id")
    ).drop(["_t0", "_t1"])

    feat = feat.join(
        lineups.rename(
            {"team_id": "off_team_id", "lineup_id": "off_lineup_id", "unresolved": "off_unresolved"}
        ),
        on=["game_id", "stint_id", "off_team_id"],
        how="left",
    ).join(
        lineups.rename(
            {"team_id": "def_team_id", "lineup_id": "def_lineup_id", "unresolved": "def_unresolved"}
        ),
        on=["game_id", "stint_id", "def_team_id"],
        how="left",
    )

    feat = feat.with_columns(
        pl.when(
            pl.col("off_lineup_id").is_not_null()
            & pl.col("def_lineup_id").is_not_null()
            & (~pl.col("off_unresolved").fill_null(True))
            & (~pl.col("def_unresolved").fill_null(True))
        )
        .then(
            pl.struct(["off_lineup_id", "def_lineup_id"]).map_elements(
                lambda s: _matchup_id(str(s["off_lineup_id"]), str(s["def_lineup_id"])),
                return_dtype=pl.Utf8,
            )
        )
        .otherwise(None)
        .alias("matchup_id")
    )

    out = feat.join(event_counts, on=["game_id", "stint_id"], how="left").join(
        score, on=["game_id", "stint_id"], how="left"
    )
    return out
