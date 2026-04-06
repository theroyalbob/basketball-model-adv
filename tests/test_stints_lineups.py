import polars as pl

from bbgamble.pbp.stints import build_stints_and_lineups


def test_stint_segmentation_and_lineup_inference_smoke():
    df = pl.DataFrame(
        {
            "game_id": ["g1"] * 8,
            "event_idx": list(range(8)),
            "period": [1] * 8,
            "clock": ["20:00", "19:50", "19:40", "19:30", "19:20", "19:10", "19:00", "18:50"],
            "team_id": ["A", "A", "B", "B", "A", "B", "A", "B"],
            "player_id": ["a1", "a2", "b1", "b2", "a3", "b3", "a4", "b4"],
            "possession_team_id": ["A", "A", "B", "B", "A", "B", "A", "B"],
            "event_type": ["shot", "rebound", "shot", "rebound", "sub", "sub", "shot", "shot"],
            "description": [""] * 8,
            "is_sub_in": [False, False, False, False, True, True, False, False],
            "is_sub_out": [False, False, False, False, True, True, False, False],
            "home_score": [0, 0, 0, 0, 0, 0, 2, 2],
            "away_score": [0, 0, 0, 0, 0, 0, 0, 2],
        }
    )

    stints, stints_lineups = build_stints_and_lineups(df, lookahead_stints=2)

    assert stints.height >= 2
    assert {"stint_id", "game_id", "stint_num"}.issubset(set(stints.columns))
    assert {"stint_id", "team_id", "lineup_id"}.issubset(set(stints_lineups.columns))

    stints2, stints_lineups2 = build_stints_and_lineups(df, lookahead_stints=2)
    left = stints_lineups.select(["stint_id", "team_id", "lineup_id"]).to_dicts()
    right = stints_lineups2.select(["stint_id", "team_id", "lineup_id"]).to_dicts()
    assert left == right


def test_each_stint_has_full_lineup_when_each_team_logs_five_distinct_players():
    """
    Guardrail: when every stint observes at least five distinct players per team,
    lineups should resolve (lineup_id set, unresolved False).

    Real PBP often violates the precondition (sparse ticks, bad subs); this does not prove
    production coverage—only that the merge of state machine + lookahead can fill lineups here.
    """
    rows: list[dict] = []
    eid = 0
    for half in range(2):
        period = half + 1
        offset = half * 5
        for i in range(5):
            rows.append(
                {
                    "game_id": "g_full",
                    "event_idx": eid,
                    "period": period,
                    "team_id": "A",
                    "player_id": f"a{offset + i + 1}",
                    "is_sub_in": False,
                    "is_sub_out": False,
                }
            )
            eid += 1
            rows.append(
                {
                    "game_id": "g_full",
                    "event_idx": eid,
                    "period": period,
                    "team_id": "B",
                    "player_id": f"b{offset + i + 1}",
                    "is_sub_in": False,
                    "is_sub_out": False,
                }
            )
            eid += 1
    df = pl.DataFrame(rows)
    stints, stints_lineups = build_stints_and_lineups(df, lookahead_stints=2)

    assert stints.height == 2, "period change should yield two stints"
    assert stints_lineups.filter(pl.col("unresolved")).height == 0
    assert stints_lineups.filter(pl.col("lineup_id").is_null()).height == 0
    assert (stints_lineups["player_ids"].list.len() == 5).all()
