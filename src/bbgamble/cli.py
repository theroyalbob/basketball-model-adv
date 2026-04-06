from __future__ import annotations

import typer
from rich.console import Console

from bbgamble.config import get_settings
from bbgamble.pipeline.build import build_features
from bbgamble.pipeline.ingest import ingest_pbp
from bbgamble.pipeline.splits import build_splits
from bbgamble.pipeline.update import update_incremental

app = typer.Typer(add_completion=False, help="bbgamble: NCAA stint/lineup pipeline")
console = Console()


@app.command("ingest")
def ingest(
    seasons: list[int] = typer.Option(None, help="Season start years, e.g. 2024 2025"),
    overwrite: bool = typer.Option(False, help="Overwrite existing raw parquet partitions"),
):
    s = get_settings()
    use_seasons = seasons or [int(x.strip()) for x in s.seasons.split(",") if x.strip()]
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


if __name__ == "__main__":
    app()
