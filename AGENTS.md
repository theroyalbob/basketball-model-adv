# AGENTS.md

## Cursor Cloud specific instructions

This is a Python CLI data pipeline (`bbgamble`) for NCAA basketball play-by-play analysis. It is **not** a web app — there is no server to start.

### Environment

- Python ≥ 3.11 (system provides 3.12).
- Virtual environment lives at `.venv/`. Activate with `source .venv/bin/activate`.
- Dependencies (including dev tools) install via `pip install -e ".[dev]"`.
- Copy `.env.example` to `.env` for configuration; tests don't require `.env` (they use `monkeypatch`).

### Key commands (all require venv activated)

| Task | Command |
|------|---------|
| Lint | `ruff check src/ tests/` |
| Type-check | `mypy src/bbgamble --ignore-missing-imports` |
| Tests | `pytest` |
| CLI help | `bbgamble --help` |
| Ingest data | `bbgamble ingest --seasons 2024 2025` (requires network) |
| Build features | `bbgamble build` (requires curated data from ingest) |
| Build splits | `bbgamble splits` (requires features from build) |

### Gotchas

- `ruff check .` from the repo root will scan `.venv/` and report thousands of false positives. Always scope to `ruff check src/ tests/`.
- The `bbgamble ingest` command hits the `sportsdataverse` API over the network. Tests do **not** require network; they use synthetic fixtures via `monkeypatch`.
- KenPom credentials in `.env` are unused by current code (placeholder for future integration).
