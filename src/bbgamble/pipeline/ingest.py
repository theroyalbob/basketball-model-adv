from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from bbgamble.config import get_settings
from bbgamble.io.paths import ensure_dirs
from bbgamble.io.parquet import read_parquet, write_parquet
from bbgamble.pbp.mbb_sportsdataverse import load_raw_mbb_pbp
from bbgamble.pbp.normalize import normalize_mbb_events


def _season_partition_path(raw_dir: Path, season: int) -> Path:
    return raw_dir / "mbb_pbp" / f"season_start={season}" / "pbp.parquet"


def ingest_pbp(*, use_seasons: list[int], overwrite: bool) -> None:
    s = get_settings()
    paths = ensure_dirs()
    raw_dir = paths["raw_dir"]
    curated_dir = paths["curated_dir"]

    as_of = datetime.now(timezone.utc).isoformat()

    for season in use_seasons:
        raw_path = _season_partition_path(raw_dir, season)
        curated_path = curated_dir / "events" / f"season_start={season}" / "events.parquet"

        if raw_path.exists() and not overwrite:
            raw_df = read_parquet(raw_path)
        else:
            raw_df = load_raw_mbb_pbp(seasons=[season])
            write_parquet(raw_df, raw_path)

        curated_df = normalize_mbb_events(raw_df, event_roles_path=s.event_roles_path).with_columns(
            pl.lit(as_of).alias("as_of_utc"),
            pl.lit(season).alias("season_start_year"),
        )
        write_parquet(curated_df, curated_path)
