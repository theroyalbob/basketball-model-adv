from __future__ import annotations

from pathlib import Path

import polars as pl

from bbgamble.pbp.event_roles import load_event_roles, substitution_event_types


def _columns(raw_df: pl.DataFrame) -> frozenset[str]:
    return frozenset(raw_df.columns)


def _pick(cols: frozenset[str], *candidates: str) -> str | None:
    for name in candidates:
        if name in cols:
            return name
    return None


def _game_id_source(cols: frozenset[str]) -> str:
    g = _pick(cols, "game_id", "game_uid", "id")
    if g is None:
        sample = ", ".join(sorted(cols)[:50])
        raise ValueError(
            "Play-by-play must include one of: game_id, game_uid, id. "
            f"Columns (first 50): {sample}"
        )
    return g


def _order_raw_for_indexing(raw_df: pl.DataFrame) -> pl.DataFrame:
    """Stable per-game order before row_index (sdv ESPN feed uses sequence_number)."""
    cols = _columns(raw_df)
    gid = _game_id_source(cols)
    seq = _pick(cols, "sequence_number", "game_play_number")
    if seq:
        return raw_df.sort([gid, seq])
    return raw_df.sort(gid)


def _period_expr(cols: frozenset[str]) -> pl.Expr:
    name = _pick(cols, "period_number", "period", "quarter", "half")
    if name is None:
        return pl.lit(None).cast(pl.Int32).alias("period")
    return pl.col(name).cast(pl.Int32).alias("period")


def _clock_expr(cols: frozenset[str]) -> pl.Expr:
    name = _pick(cols, "clock_display_value", "clock", "time")
    if name is None:
        return pl.lit(None).cast(pl.Utf8).alias("clock")
    return pl.col(name).cast(pl.Utf8).alias("clock")


def _game_date_expr(cols: frozenset[str]) -> pl.Expr:
    for cand in ("game_date", "game_date_time", "start_date", "date"):
        if cand in cols:
            return pl.col(cand).cast(pl.Utf8).alias("game_date")
    return pl.lit(None).cast(pl.Utf8).alias("game_date")


def _player_id_expr(cols: frozenset[str]) -> pl.Expr:
    name = _pick(
        cols,
        "athlete_id_1",
        "player_id",
        "athlete_id",
        "person_id",
        "athleteId",
    )
    if name is None:
        return pl.lit(None).cast(pl.Utf8).alias("player_id")
    return pl.col(name).cast(pl.Utf8).alias("player_id")


def _team_id_expr(cols: frozenset[str]) -> pl.Expr:
    name = _pick(cols, "team_id", "participant_team_id")
    if name is None:
        return pl.lit(None).cast(pl.Utf8).alias("team_id")
    return pl.col(name).cast(pl.Utf8).alias("team_id")


def _possession_team_expr(cols: frozenset[str]) -> pl.Expr:
    name = _pick(cols, "possession_team_id", "offensive_team_id", "possession_team")
    if name is None:
        return pl.lit(None).cast(pl.Utf8).alias("possession_team_id")
    return pl.col(name).cast(pl.Utf8).alias("possession_team_id")


def _event_type_expr(cols: frozenset[str]) -> pl.Expr:
    tt = _pick(cols, "type_text", "event_type", "play_type")
    tid = _pick(cols, "type_id", "event_type_id")
    if tt is not None and tid is not None:
        return (
            pl.when(pl.col(tt).is_not_null() & (pl.col(tt).cast(pl.Utf8).str.len_chars() > 0))
            .then(pl.col(tt).cast(pl.Utf8))
            .otherwise(pl.col(tid).cast(pl.Utf8))
            .alias("event_type")
        )
    if tt is not None:
        return pl.col(tt).cast(pl.Utf8).alias("event_type")
    if tid is not None:
        return pl.col(tid).cast(pl.Utf8).alias("event_type")
    return pl.lit(None).cast(pl.Utf8).alias("event_type")


def _description_expr(cols: frozenset[str]) -> pl.Expr:
    name = _pick(cols, "text", "description", "play_description", "narration")
    if name is None:
        return pl.lit(None).cast(pl.Utf8).alias("description")
    return pl.col(name).cast(pl.Utf8).alias("description")


def _score_expr(cols: frozenset[str], col: str) -> pl.Expr:
    if col not in cols:
        return pl.lit(None).cast(pl.Int32).alias(col)
    return pl.col(col).cast(pl.Int32).alias(col)


def _bool_col_expr(cols: frozenset[str], name: str) -> pl.Expr:
    if name not in cols:
        return pl.lit(None).cast(pl.Boolean).alias(name)
    return pl.col(name).cast(pl.Boolean).alias(name)


def normalize_mbb_events(raw_df: pl.DataFrame, *, event_roles_path: Path | None = None) -> pl.DataFrame:
    """
    Normalize upstream MBB PBP into a stable minimal event schema used downstream.

    Column names are resolved from whatever the loader produced (e.g. ESPN/sdv:
    ``period_number``, ``athlete_id_1``, ``type_text``, ``text``, ``clock_display_value``).

    Substitution boundaries: allowlisted event types (pipeline_role=sub in roles),
    plus substring fallback when upstream does not provide is_sub flags.
    """
    raw_ordered = _order_raw_for_indexing(raw_df)
    cols_o = _columns(raw_ordered)
    gid_src = _game_id_source(cols_o)

    base = raw_ordered.with_row_index("event_idx").select(
        pl.col(gid_src).cast(pl.Utf8).alias("game_id"),
        pl.col("event_idx").cast(pl.Int64),
        _period_expr(cols_o),
        _clock_expr(cols_o),
        _game_date_expr(cols_o),
        _team_id_expr(cols_o),
        _player_id_expr(cols_o),
        _possession_team_expr(cols_o),
        _event_type_expr(cols_o),
        _description_expr(cols_o),
        _bool_col_expr(cols_o, "is_sub_in"),
        _bool_col_expr(cols_o, "is_sub_out"),
        _score_expr(cols_o, "home_score"),
        _score_expr(cols_o, "away_score"),
    )

    roles = load_event_roles(event_roles_path)
    sub_types = substitution_event_types(roles)
    et_lower = pl.col("event_type").str.to_lowercase()
    type_match = pl.lit(False)
    for st in sub_types:
        type_match = type_match | (et_lower == st)

    heuristic = pl.col("event_type").str.contains("sub", literal=False, strict=False) | pl.col(
        "description"
    ).str.contains("sub", literal=False, strict=False)

    had_raw = _pick(cols_o, "is_sub_in") is not None or _pick(cols_o, "is_sub_out") is not None
    if had_raw:
        from_raw = pl.col("is_sub_in").fill_null(False) | pl.col("is_sub_out").fill_null(False)
        is_sub_event = from_raw | type_match | ((~from_raw) & heuristic)
        is_sub_inferred = (~from_raw) & (type_match | heuristic)
    else:
        is_sub_event = type_match | heuristic
        is_sub_inferred = (~type_match) & heuristic

    return base.with_columns(
        is_sub_inferred.alias("is_sub_inferred"),
        is_sub_event.alias("is_sub_in"),
        is_sub_event.alias("is_sub_out"),
    )
