from __future__ import annotations

from pathlib import Path

import polars as pl


def run_stub_fit(
    transition_parquet: Path,
    output_dir: Path,
) -> Path:
    """
    Phase-2 entry: hierarchical Bayes on stint aggregates.
    With PyMC installed, extend this module; otherwise write posterior stub manifest.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(transition_parquet)
    summary = df.group_by(["prev_state", "model_state"]).agg(pl.sum("n").alias("total_n"))

    try:
        import pymc as pm  # type: ignore

        _ = pm
    except ImportError:
        pass

    out = summary.with_columns(pl.lit("stub_no_mcmc").alias("fit_mode"))
    path = output_dir / "stint_transition_posterior_stub.parquet"
    out.write_parquet(path)
    return path
