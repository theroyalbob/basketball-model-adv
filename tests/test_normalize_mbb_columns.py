from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from bbgamble.pbp.normalize import normalize_mbb_events


def test_normalize_maps_espn_sdv_column_names():
    raw = pl.DataFrame(
        {
            "game_id": [101, 101],
            "sequence_number": [2, 1],
            "period_number": [1, 1],
            "clock_display_value": ["18:00", "19:00"],
            "game_date": ["2024-01-01", "2024-01-01"],
            "team_id": [201, 202],
            "athlete_id_1": [301, 302],
            "type_text": ["JumpShot", "PersonalFoul"],
            "type_id": [558, 600],
            "text": ["Made shot.", "Foul on player."],
            "home_score": [2, 0],
            "away_score": [0, 0],
        }
    )
    out = normalize_mbb_events(raw)
    assert out["game_id"].to_list() == ["101", "101"]
    assert out["event_idx"].to_list() == [0, 1]
    assert out["period"].to_list() == [1, 1]
    assert out["clock"].to_list() == ["19:00", "18:00"]
    assert out["team_id"].to_list() == ["202", "201"]
    assert out["player_id"].to_list() == ["302", "301"]
    assert out["event_type"].to_list() == ["PersonalFoul", "JumpShot"]
    assert out["description"].to_list() == ["Foul on player.", "Made shot."]
    assert out["game_date"].to_list() == ["2024-01-01", "2024-01-01"]


def test_normalize_covers_real_pbp_parquet_sample():
    p = Path("data/raw/mbb_pbp/season_start=2024/pbp.parquet")
    if not p.exists():
        pytest.skip("no local raw pbp parquet")
    raw = pl.read_parquet(p, n_rows=100_000)
    out = normalize_mbb_events(raw)
    assert out["period"].null_count() == 0
    assert out["player_id"].null_count() < out.height * 0.15
