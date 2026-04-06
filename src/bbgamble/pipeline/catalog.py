from __future__ import annotations

from pathlib import Path

import polars as pl

from bbgamble.config import get_settings
from bbgamble.diagnostics.catalog import build_event_type_catalog
from bbgamble.io.paths import ensure_dirs
from bbgamble.io.parquet import read_parquet, write_parquet


def _curated_paths(curated_dir: Path) -> list[Path]:
    return sorted((curated_dir / "events").glob("season_start=*/events.parquet"))


def build_event_catalog() -> Path:
    s = get_settings()
    paths = ensure_dirs()
    curated_dir = paths["curated_dir"]
    out_dir = paths["features_dir"] / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    cp = _curated_paths(curated_dir)
    if not cp:
        raise RuntimeError("No curated events found. Run `bbgamble ingest` first.")
    parts = [read_parquet(p) for p in cp]
    all_ev = pl.concat(parts)
    cat = build_event_type_catalog(all_ev, roles_path=s.event_roles_path)
    out_path = out_dir / "event_type_catalog.parquet"
    write_parquet(cat, out_path)
    return out_path
