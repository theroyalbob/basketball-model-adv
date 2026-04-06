from __future__ import annotations

from pathlib import Path

from bbgamble.config import get_settings
from bbgamble.features.stint_features import build_stint_features
from bbgamble.io.paths import ensure_dirs
from bbgamble.io.parquet import read_parquet, write_parquet
from bbgamble.pbp.stints import build_stints_and_lineups


def _iter_curated_event_paths(curated_dir: Path) -> list[Path]:
    return sorted((curated_dir / "events").glob("season_start=*/events.parquet"))


def build_features() -> None:
    s = get_settings()
    paths = ensure_dirs()
    curated_dir = paths["curated_dir"]
    features_dir = paths["features_dir"]

    event_paths = _iter_curated_event_paths(curated_dir)
    if not event_paths:
        raise RuntimeError("No curated events found. Run `bbgamble ingest` first.")

    for p in event_paths:
        events = read_parquet(p)
        season = int(p.parent.name.split("=")[-1])

        stints, stints_lineups = build_stints_and_lineups(
            events, lookahead_stints=s.lineup_lookahead_stints
        )
        write_parquet(stints, features_dir / "stints" / f"season_start={season}" / "stints.parquet")
        write_parquet(
            stints_lineups,
            features_dir / "stints_lineups" / f"season_start={season}" / "stints_lineups.parquet",
        )

        feat = build_stint_features(events=events, stints=stints, stints_lineups=stints_lineups)
        write_parquet(
            feat,
            features_dir / "stint_features" / f"season_start={season}" / "stint_features.parquet",
        )
