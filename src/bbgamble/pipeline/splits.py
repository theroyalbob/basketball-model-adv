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


def _season_folds(non_holdout: pl.DataFrame) -> pl.DataFrame:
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
    if folds:
        return pl.concat(folds)
    return non_holdout.with_columns(
        pl.lit(0).alias("fold_id"), pl.lit("train").alias("split")
    )


def _try_parse_date() -> pl.Expr:
    return pl.col("game_date").str.strptime(pl.Date, "%Y-%m-%d", strict=False)


def _date_midpoint_folds(non_holdout: pl.DataFrame) -> pl.DataFrame | None:
    """One train/val split per season at median game_date when parseable."""
    if "game_date" not in non_holdout.columns:
        return None
    nh = non_holdout.with_columns(_try_parse_date().alias("gd"))
    if nh.filter(pl.col("gd").is_not_null()).height < max(5, nh.height // 10):
        return None

    parts: list[pl.DataFrame] = []
    fold_id = 0
    for season in sorted(nh["season_start_year"].unique().to_list()):
        sub = nh.filter(pl.col("season_start_year") == season)
        ds = sub.filter(pl.col("gd").is_not_null()).sort("gd")
        if ds.height < 4:
            continue
        gd_list = ds["gd"].to_list()
        mid = gd_list[len(gd_list) // 2]
        train = sub.filter(pl.col("gd") < mid).with_columns(
            pl.lit(fold_id).alias("fold_id"),
            pl.lit("train").alias("split"),
        )
        val = sub.filter(pl.col("gd") >= mid).with_columns(
            pl.lit(fold_id).alias("fold_id"),
            pl.lit("val").alias("split"),
        )
        if train.height > 0 and val.height > 0:
            parts.append(pl.concat([train, val]))
            fold_id += 1
    if not parts:
        return None
    return pl.concat(parts).drop("gd", strict=False)


def build_splits() -> None:
    s = get_settings()
    paths = ensure_dirs()
    features_dir = paths["features_dir"]
    splits_dir = paths["splits_dir"]

    stint_paths = _iter_feature_paths(features_dir)
    if not stint_paths:
        raise RuntimeError("No stint features found. Run `bbgamble build` first.")

    all_games: list[pl.DataFrame] = []
    for p in stint_paths:
        season = _extract_season_start_year(p)
        stints = read_parquet(p).select(["game_id"]).unique()
        all_games.append(stints.with_columns(pl.lit(season).alias("season_start_year")))

    games = pl.concat(all_games).unique()

    gm_path = features_dir / "games_meta.parquet"
    if gm_path.exists():
        gm = read_parquet(gm_path)
        games = games.join(
            gm.select(["game_id", "game_date"]),
            on="game_id",
            how="left",
        )

    holdout = games.filter(pl.col("season_start_year") == s.holdout_season_start_year)
    non_holdout = games.filter(pl.col("season_start_year") != s.holdout_season_start_year)

    date_folds = _date_midpoint_folds(non_holdout)
    if date_folds is not None:
        folds_df = date_folds
    else:
        folds_df = _season_folds(non_holdout)

    write_parquet(holdout, splits_dir / "holdout_games.parquet")
    write_parquet(folds_df, splits_dir / "timeline_folds.parquet")

    train_only = folds_df.filter(pl.col("split") == "train").select(["game_id"]).unique()
    val_only = folds_df.filter(pl.col("split") == "val").select(["game_id"]).unique()
    write_parquet(train_only, splits_dir / "train_games.parquet")
    write_parquet(val_only, splits_dir / "val_games.parquet")

    if folds_df.join(holdout, on="game_id", how="inner").height > 0:
        raise RuntimeError("Leakage detected: holdout games present in training/validation folds.")
