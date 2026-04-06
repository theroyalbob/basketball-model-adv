import polars as pl

from bbgamble.io.parquet import read_parquet, write_parquet
from bbgamble.io.paths import ensure_dirs
from bbgamble.pipeline.splits import build_splits


def test_holdout_leakage_check(tmp_path, monkeypatch):
     # Redirect DATA_DIR to temp for test isolation via env var used by pydantic-settings.
     monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
     monkeypatch.setenv("SEASONS", "2024,2025")
     monkeypatch.setenv("HOLDOUT_SEASON_START_YEAR", "2025")
 
     paths = ensure_dirs()
     features_dir = paths["features_dir"]
 
     # Create minimal stints parquet for each season
     for season in [2024, 2025]:
         stints = pl.DataFrame({"stint_id": [f"g{season}:0"], "game_id": [f"g{season}"], "stint_num": [0], "period": [1], "start_event_idx": [0], "end_event_idx": [1]})
         write_parquet(stints, features_dir / "stints" / f"season_start={season}" / "stints.parquet")
 
     build_splits()
 
     holdout = read_parquet(paths["splits_dir"] / "holdout_games.parquet")
     folds = read_parquet(paths["splits_dir"] / "timeline_folds.parquet")
 
     assert holdout.filter(pl.col("season_start_year") == 2025).height == 1
     assert folds.join(holdout, on="game_id", how="inner").height == 0
