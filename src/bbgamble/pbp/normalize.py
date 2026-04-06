from __future__ import annotations

import polars as pl


def normalize_mbb_events(raw_df: pl.DataFrame) -> pl.DataFrame:
     """
     Normalize upstream MBB PBP into a stable minimal event schema used downstream.
 
     We keep this conservative because upstream column names can change; missing columns
     are tolerated and filled with nulls.
     """
     # Best-effort column mapping (upstream may vary by version/source).
     def col(name: str) -> pl.Expr:
         return pl.col(name) if name in raw_df.columns else pl.lit(None).alias(name)
 
     # Common-ish candidates seen in pbp data feeds
     game_id = "game_id" if "game_id" in raw_df.columns else (
         "id" if "id" in raw_df.columns else "game_uid"
     )
 
     out = raw_df.with_row_index("event_idx").select(
         pl.col(game_id).cast(pl.Utf8).alias("game_id"),
         pl.col("event_idx").cast(pl.Int64),
         col("period").cast(pl.Int32).alias("period"),
         (col("clock").cast(pl.Utf8).alias("clock")),
         col("team_id").cast(pl.Utf8).alias("team_id"),
         col("player_id").cast(pl.Utf8).alias("player_id"),
         col("possession_team_id").cast(pl.Utf8).alias("possession_team_id"),
         col("event_type").cast(pl.Utf8).alias("event_type"),
         col("description").cast(pl.Utf8).alias("description"),
         col("is_sub_in").cast(pl.Boolean).alias("is_sub_in"),
         col("is_sub_out").cast(pl.Boolean).alias("is_sub_out"),
         col("home_score").cast(pl.Int32).alias("home_score"),
         col("away_score").cast(pl.Int32).alias("away_score"),
     )
 
     # If substitution flags not provided, infer from event_type/description heuristics.
     if "is_sub_in" not in raw_df.columns and "is_sub_out" not in raw_df.columns:
         out = out.with_columns(
             pl.when(pl.col("event_type").str.contains("sub", literal=False, strict=False))
             .then(True)
             .otherwise(False)
             .alias("is_sub_event")
         ).with_columns(
             pl.col("is_sub_event").alias("is_sub_in"),
             pl.col("is_sub_event").alias("is_sub_out"),
         ).drop("is_sub_event")
 
     return out
