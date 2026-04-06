from __future__ import annotations

import hashlib
from collections import defaultdict

import polars as pl


def _lineup_hash(team_id: str, players: list[str]) -> str | None:
    if len(players) < 5:
        return None
    h = hashlib.blake2b(digest_size=16)
    h.update("|".join(["lineup", team_id] + sorted(players[:5])).encode("utf-8"))
    return h.hexdigest()


def _apply_sub_pair(team: str, a: str, b: str, on_court: dict[str, set[str]]) -> None:
    s = on_court.setdefault(team, set())
    if a in s and b not in s:
        s.remove(a)
        s.add(b)
    elif b in s and a not in s:
        s.remove(b)
        s.add(a)


def build_lineups_state_machine(ev_with_stints: pl.DataFrame, stints: pl.DataFrame) -> pl.DataFrame:
    """
    Walk events in game order; seed lineups before first sub; apply pairwise sub updates;
    emit one row per (game_id, stint_id, team_id) with lineup at stint start.
    """
    rows: list[dict] = []
    games = ev_with_stints["game_id"].unique().to_list()

    for gid in games:
        g = ev_with_stints.filter(pl.col("game_id") == gid).sort("event_idx")
        teams = [
            str(t)
            for t in g["team_id"].drop_nulls().unique().sort().to_list()
            if t is not None
        ]
        on_court: dict[str, set[str]] = {t: set() for t in teams}
        pending: dict[str, list[str]] = defaultdict(list)

        gsubs = g.filter(pl.col("is_sub_in").fill_null(False) | pl.col("is_sub_out").fill_null(False))
        first_sub_idx = gsubs["event_idx"].min() if gsubs.height > 0 else None
        pre = g if first_sub_idx is None else g.filter(pl.col("event_idx") < first_sub_idx)
        for team in teams:
            plist = (
                pre.filter(pl.col("team_id") == team)["player_id"]
                .drop_nulls()
                .unique()
                .head(5)
                .to_list()
            )
            on_court[team] = {str(p) for p in plist}

        st = stints.filter(pl.col("game_id") == gid).sort("stint_num")
        for sr in st.iter_rows(named=True):
            stint_id = sr["stint_id"]
            snum = sr["stint_num"]
            start_i = sr["start_event_idx"]
            end_i = sr["end_event_idx"]

            for team in teams:
                plist = sorted(on_court.get(team, set()))
                lid = _lineup_hash(team, plist)
                unresolved = len(plist) < 5
                rows.append(
                    {
                        "stint_id": stint_id,
                        "game_id": gid,
                        "stint_num": snum,
                        "team_id": team,
                        "lineup_id": lid,
                        "player_ids": plist[:5] if not unresolved else plist,
                        "observed_player_ids": plist,
                        "forward_filled": False,
                        "backfilled": False,
                        "unresolved": unresolved,
                        "fully_observed": not unresolved,
                        "lineup_mechanism": "state_machine",
                    }
                )

            sev = g.filter(
                (pl.col("event_idx") >= start_i) & (pl.col("event_idx") <= end_i)
            ).sort("event_idx")
            for row in sev.iter_rows(named=True):
                if not (row.get("is_sub_in") or row.get("is_sub_out")):
                    continue
                team = row.get("team_id")
                pid = row.get("player_id")
                if team is None or pid is None:
                    continue
                team = str(team)
                pid = str(pid)
                pending[team].append(pid)
                if len(pending[team]) >= 2:
                    a, b = pending[team][0], pending[team][1]
                    pending[team] = pending[team][2:]
                    _apply_sub_pair(team, a, b, on_court)

    return pl.DataFrame(rows)
