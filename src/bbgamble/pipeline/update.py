from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from bbgamble.config import get_settings
from bbgamble.io.paths import ensure_dirs
from bbgamble.pipeline.build import build_features
from bbgamble.pipeline.ingest import ingest_pbp
from bbgamble.pipeline.splits import build_splits


def _watermark_path(data_dir: Path) -> Path:
    return data_dir / "watermarks.json"


def update_incremental() -> None:
     """
     Incremental update v1: re-run ingest/build/splits using season partitions,
     skipping raw partitions already present unless overwrite is set via ingest command.
 
     This is a safe starting point; later we’ll switch to true game-date watermarks
     once upstream exposes reliable game_date columns.
     """
    s = get_settings()
    ensure_dirs()
    data_dir = s.data_dir

    seasons = [int(x.strip()) for x in s.seasons.split(",") if x.strip()]

    ingest_pbp(use_seasons=seasons, overwrite=False)
    build_features()
    build_splits()

    wm = {"updated_at_utc": datetime.now(timezone.utc).isoformat(), "seasons": seasons}
    _watermark_path(data_dir).write_text(json.dumps(wm, indent=2))
