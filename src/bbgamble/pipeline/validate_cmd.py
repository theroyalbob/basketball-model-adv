from __future__ import annotations

from pathlib import Path

import polars as pl

from bbgamble.config import get_settings
from bbgamble.diagnostics.catalog import build_event_type_catalog
from bbgamble.diagnostics.validate import find_new_event_types, validate_events
from bbgamble.io.paths import ensure_dirs
from bbgamble.io.parquet import read_parquet


def run_validate(*, strict_new_events: bool, baseline_catalog: Path | None) -> None:
    s = get_settings()
    paths = ensure_dirs()
    curated_dir = paths["curated_dir"]
    cpaths = sorted((curated_dir / "events").glob("season_start=*/events.parquet"))
    if not cpaths:
        raise RuntimeError("No curated events found.")

    msgs: list[str] = []
    for p in cpaths:
        ev = read_parquet(p)
        vr = validate_events(ev)
        if not vr.ok:
            msgs.extend([f"{p.name}: {m}" for m in vr.messages])

    all_ev = pl.concat([read_parquet(p) for p in cpaths])
    cat_new = build_event_type_catalog(all_ev, roles_path=s.event_roles_path)

    if baseline_catalog and baseline_catalog.exists():
        base = read_parquet(baseline_catalog)
        novel = find_new_event_types(cat_new, base)
        if novel.height > 0:
            m = f"New event types vs baseline: {novel.height} rows"
            msgs.append(m)
            if strict_new_events:
                raise RuntimeError(m + f" — detail sample:\n{novel.head(20)}")

    if msgs:
        raise RuntimeError("Validation failed:\n" + "\n".join(msgs))
