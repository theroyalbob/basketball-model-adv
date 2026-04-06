 ## bbgamble
 
 NCAA play-by-play → stint/lineup inference → modeling-ready Parquet feature tables (Polars-first).
 
 ### Quickstart
 
 ```bash
 python -m venv .venv
 source .venv/bin/activate
 pip install -e ".[dev]"
 
 cp .env.example .env
 # edit .env with your paths + KenPom credentials
 
 bbgamble ingest --seasons 2023 2024 2025
 bbgamble build
 bbgamble splits
 ```
 
 ### Data layout (gitignored)
 - `data/raw/`: fetched PBP
 - `data/curated/`: normalized events
 - `data/features/`: stints/lineups/matchups/features
 - `data/splits/`: timeline folds + 2025-2026 holdout manifests
