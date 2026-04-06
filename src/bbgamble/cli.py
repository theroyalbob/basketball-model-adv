from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console

from bbgamble.config import get_settings
from bbgamble.pipeline.build import build_features
from bbgamble.pipeline.ingest import ingest_pbp
from bbgamble.pipeline.splits import build_splits
from bbgamble.pipeline.catalog import build_event_catalog
from bbgamble.pipeline.validate_cmd import run_validate
from bbgamble.pipeline.update import update_incremental

app = typer.Typer(add_completion=False, help="bbgamble: NCAA stint/lineup pipeline")
console = Console()


def _parse_seasons(
    *,
    season_flags: list[int],
    seasons_csv: str | None,
    settings_csv: str,
) -> list[int]:
    out: list[int] = []
    if season_flags:
        out.extend(season_flags)
    if seasons_csv:
        out.extend(int(x.strip()) for x in seasons_csv.split(",") if x.strip())
    if out:
        return sorted(set(out))
    return [int(x.strip()) for x in settings_csv.split(",") if x.strip()]


@app.command("ingest")
def ingest(
    season: Annotated[
        list[int],
        typer.Option(
            "--season",
            "-s",
            help="Season start year (repeat for multiple: -s 2024 -s 2025)",
        ),
    ] = [],
    seasons: Annotated[
        str | None,
        typer.Option(
            "--seasons",
            help='Comma-separated years, e.g. "2024,2025" (alternative to repeating --season)',
        ),
    ] = None,
    overwrite: bool = typer.Option(False, help="Overwrite existing raw parquet partitions"),
):
    s = get_settings()
    use_seasons = _parse_seasons(
        season_flags=season,
        seasons_csv=seasons,
        settings_csv=s.seasons,
    )
    ingest_pbp(use_seasons=use_seasons, overwrite=overwrite)
    console.print("[green]Ingest complete.[/green]")


@app.command("build")
def build():
    build_features()
    console.print("[green]Build complete.[/green]")


@app.command("splits")
def splits():
    build_splits()
    console.print("[green]Splits complete.[/green]")


@app.command("update")
def update():
    update_incremental()
    console.print("[green]Update complete.[/green]")


@app.command("catalog")
def catalog():
    p = build_event_catalog()
    console.print(f"[green]Event catalog written to {p}[/green]")


@app.command("validate")
def validate(
    strict_new_events: bool = typer.Option(
        False,
        help="Fail if event types appear that are not in baseline catalog",
    ),
    baseline_catalog: str | None = typer.Option(
        None,
        help="Path to prior event_type_catalog.parquet for fingerprint comparison",
    ),
):
    from pathlib import Path

    run_validate(
        strict_new_events=strict_new_events,
        baseline_catalog=Path(baseline_catalog) if baseline_catalog else None,
    )
    console.print("[green]Validation OK[/green]")


@app.command("kenpom")
def kenpom():
    from bbgamble.ingest.kenpom import ingest_kenpom_metadata

    p = ingest_kenpom_metadata()
    console.print(f"[green]KenPom placeholder written to {p}[/green]")


@app.command("model-fit-stub")
def model_fit_stub(
    transitions: str = typer.Argument(
        ...,
        help="Parquet e.g. data/features/stint_transitions/season_start=Y/stint_transitions.parquet",
    ),
    out_dir: str = typer.Option("data/model", help="Output directory"),
):
    from pathlib import Path

    from bbgamble.model.stint_hierarchical import run_stub_fit

    p = run_stub_fit(Path(transitions), Path(out_dir))
    console.print(f"[green]Stub fit summary written to {p}[/green]")


if __name__ == "__main__":
    app()
