from __future__ import annotations

from pathlib import Path

from bbgamble.config import get_settings


def ensure_dirs() -> dict[str, Path]:
    s = get_settings()
    raw_dir = s.resolved_raw_dir()
    curated_dir = s.resolved_curated_dir()
    features_dir = s.resolved_features_dir()
    splits_dir = s.resolved_splits_dir()

    for p in (raw_dir, curated_dir, features_dir, splits_dir):
        p.mkdir(parents=True, exist_ok=True)

    return {
        "raw_dir": raw_dir,
        "curated_dir": curated_dir,
        "features_dir": features_dir,
        "splits_dir": splits_dir,
    }
