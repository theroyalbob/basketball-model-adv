import polars as pl

from bbgamble.diagnostics.catalog import build_event_type_catalog
from bbgamble.diagnostics.validate import ValidationResult, find_new_event_types, validate_events


def test_validate_events_monotonic():
    df = pl.DataFrame(
        {
            "game_id": ["g"] * 3,
            "event_idx": [0, 1, 2],
            "period": [1, 1, 1],
            "home_score": [0, 2, 2],
            "away_score": [0, 0, 3],
        }
    )
    r = validate_events(df)
    assert r.ok


def test_validate_detects_bad_idx():
    df = pl.DataFrame(
        {
            "game_id": ["g"] * 3,
            "event_idx": [0, 1, 1],
            "period": [1, 1, 1],
        }
    )
    r = validate_events(df)
    assert not r.ok


def test_catalog_has_pipeline_role_columns():
    ev = pl.DataFrame(
        {
            "game_id": ["a"],
            "event_idx": [0],
            "period": [1],
            "event_type": ["Substitution"],
            "description": [""],
            "team_id": ["t"],
            "player_id": ["p"],
            "season_start_year": [2024],
            "is_sub_inferred": [False],
        }
    )
    cat = build_event_type_catalog(ev, roles_path=None)
    assert "pipeline_role" in cat.columns
    assert cat.height >= 1


def test_find_new_event_types():
    base = pl.DataFrame(
        {"season_start_year": [2024], "event_type": ["Shot"]},
    )
    new_cat = pl.DataFrame(
        {
            "season_start_year": [2024, 2024],
            "event_type": ["Shot", "WeirdNew"],
            "n_rows": [10, 1],
        },
    )
    novel = find_new_event_types(new_cat, base)
    assert novel.height == 1
