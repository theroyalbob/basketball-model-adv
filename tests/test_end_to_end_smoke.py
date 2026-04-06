import polars as pl

from bbgamble.io.parquet import read_parquet, write_parquet
from bbgamble.io.paths import ensure_dirs
from bbgamble.pipeline.build import build_features


def test_build_features_smoke(tmp_path, monkeypatch):
     monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
     monkeypatch.setenv("SEASONS", "2024")
 
     paths = ensure_dirs()
     curated_dir = paths["curated_dir"]
 
     # Minimal curated events fixture (already normalized schema)
     events = pl.DataFrame(
         {
             "game_id": ["g1"] * 6,
             "event_idx": list(range(6)),
             "period": [1] * 6,
             "clock": ["20:00", "19:50", "19:40", "19:30", "19:20", "19:10"],
             "team_id": ["A", "A", "B", "B", "A", "B"],
             "player_id": ["a1", "a2", "b1", "b2", "a3", "b3"],
             "possession_team_id": ["A", "A", "B", "B", "A", "B"],
             "event_type": ["shot", "rebound", "shot", "rebound", "sub", "sub"],
             "description": [""] * 6,
             "is_sub_in": [False, False, False, False, True, True],
             "is_sub_out": [False, False, False, False, True, True],
             "home_score": [0, 0, 0, 0, 0, 0],
             "away_score": [0, 0, 0, 0, 0, 0],
             "as_of_utc": ["now"] * 6,
             "season_start_year": [2024] * 6,
         }
     )
     write_parquet(events, curated_dir / "events" / "season_start=2024" / "events.parquet")
 
     build_features()
 
     features_dir = paths["features_dir"]
     out = read_parquet(features_dir / "stint_features" / "season_start=2024" / "stint_features.parquet")
     assert out.height >= 1
