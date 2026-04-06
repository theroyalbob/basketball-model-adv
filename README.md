## bbgamble

NCAA play-by-play → stint/lineup inference → modeling-ready Parquet feature tables (Polars-first).

### Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"

cp .env.example .env
# edit .env with your paths + KenPom credentials

# Ingest: comma-separated --seasons, or repeat -s (Typer does not treat `--seasons 2024 2025` as two years).
bbgamble ingest --seasons 2024,2025
# or: bbgamble ingest -s 2024 -s 2025
bbgamble build
bbgamble splits
bbgamble update
```

Large seasons can use a lot of RAM; if the process is killed (shell shows `zsh: killed`, exit 137), ingest one season at a time.

### Data layout (gitignored)

- `data/raw/`: fetched PBP
- `data/curated/`: normalized events
- `data/features/`: stints/lineups/matchups/features
- `data/splits/`: timeline folds + 2025-2026 holdout manifests
