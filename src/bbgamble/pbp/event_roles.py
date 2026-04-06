from __future__ import annotations

from pathlib import Path

import polars as pl

# Defaults when no CSV is supplied; normalized matching is case-insensitive on event_type.
DEFAULT_ROLE_ROWS: list[tuple[str, str, str]] = [
    ("substitution", "sub", "default pattern"),
    ("sub in", "sub", ""),
    ("sub out", "sub", ""),
    ("technical foul", "foul", ""),
    ("timeout", "timeout", ""),
    ("period start", "period", ""),
    ("shooting foul", "foul", ""),
    ("personal foul", "foul", ""),
]


def default_roles_dataframe() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "event_type": [r[0] for r in DEFAULT_ROLE_ROWS],
            "pipeline_role": [r[1] for r in DEFAULT_ROLE_ROWS],
            "notes": [r[2] for r in DEFAULT_ROLE_ROWS],
        }
    )


def load_roles_from_csv(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path)
    for c in ("event_type", "pipeline_role"):
        if c not in df.columns:
            raise ValueError(f"Roles CSV missing column {c}: {path}")
    if "notes" not in df.columns:
        df = df.with_columns(pl.lit("").alias("notes"))
    return df.select(["event_type", "pipeline_role", "notes"])


def load_event_roles(path: Path | None) -> pl.DataFrame:
    if path is not None and path.exists():
        return load_roles_from_csv(path)
    return default_roles_dataframe()


def substitution_event_types(roles: pl.DataFrame) -> frozenset[str]:
    return frozenset(
        roles.filter(pl.col("pipeline_role") == "sub")["event_type"]
        .str.to_lowercase()
        .to_list()
    )
