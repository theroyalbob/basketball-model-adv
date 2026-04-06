from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from bbgamble.config import get_settings
from bbgamble.io.parquet import write_parquet


def ingest_kenpom_metadata() -> Path:
    """
    Placeholder KenPom cache: with credentials set, swap in `kenpom` package pulls.
    """
    s = get_settings()
    out_dir = s.resolved_raw_dir() / "kenpom"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    _ = (s.kenpom_username, s.kenpom_password)  # reserved for real client

    placeholder = pl.DataFrame(
        schema={
            "team_name": pl.Utf8,
            "season_start_year": pl.Int32,
            "kp_rating": pl.Float64,
        }
    ).with_columns(pl.lit(ts).alias("fetched_at_utc"))
    path = out_dir / "team_season_metrics_placeholder.parquet"
    write_parquet(placeholder, path)
    return path
