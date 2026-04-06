from __future__ import annotations

from pathlib import Path

import polars as pl

from bbgamble.config import get_settings
from bbgamble.io.paths import ensure_dirs
from bbgamble.io.parquet import read_parquet, write_parquet


def _iter_feature_paths(features_dir: Path) -> list[Path]:
    return sorted((features_dir / "stints").glob("season_start=*/stints.parquet"))


def _extract_season_start_year(path: Path) -> int:
    return int(path.parent.name.split("=")[-1])


def build_splits() -> None:
    s = get_settings()
    paths = ensure_dirs()
    features_dir = paths["features_dir"]
    splits_dir = paths["splits_dir"]

    stint_paths = _iter_feature_paths(features_dir)
    if not stint_paths:
        raise RuntimeError("No stint features found. Run `bbgamble build` first.")

    # Split manifests at game level. We infer available games from stints.
    all_games: list[pl.DataFrame] = []
    for p in stint_paths:
        season = _extract_season_start_year(p)
        stints = read_parquet(p).select(["game_id"]).unique()
        all_games.append(stints.with_columns(pl.lit(season).alias("season_start_year")))

    games = pl.concat(all_games).unique()

    # Holdout is the 2025-2026 season, represented by start year 2025.
    holdout = games.filter(pl.col("season_start_year") == s.holdout_season_start_year)
    non_holdout = games.filter(pl.col("season_start_year") != s.holdout_season_start_year)

    # Rolling folds by season_start_year (coarse but leak-safe; refine to game_date when available).
    seasons = sorted(non_holdout["season_start_year"].unique().to_list())
    folds: list[pl.DataFrame] = []
    for i, val_season in enumerate(seasons[1:], start=1):
        train_seasons = seasons[:i]
        train = non_holdout.filter(pl.col("season_start_year").is_in(train_seasons)).with_columns(
            pl.lit(i).alias("fold_id"),
            pl.lit("train").alias("split"),
        )
        val = non_holdout.filter(pl.col("season_start_year") == val_season).with_columns(
            pl.lit(i).alias("fold_id"),
            pl.lit("val").alias("split"),
        )
        folds.append(pl.concat([train, val]))

    folds_df = (
        pl.concat(folds)
        if folds
        else non_holdout.with_columns(pl.lit(0).alias("fold_id"), pl.lit("train").alias("split"))
    )

    write_parquet(holdout, splits_dir / "holdout_games.parquet")
    write_parquet(folds_df, splits_dir / "timeline_folds.parquet")

    # Leak check: ensure no holdout game_ids appear in folds_df
    if folds_df.join(holdout, on="game_id", how="inner").height > 0:
        raise RuntimeError("Leakage detected: holdout games present in training/validation folds.")
