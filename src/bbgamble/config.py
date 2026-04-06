from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage
    data_dir: Path = Path("data")
    raw_dir: Path | None = None
    curated_dir: Path | None = None
    features_dir: Path | None = None
    splits_dir: Path | None = None

    # Ingestion
    seasons: str = "2024,2025"

    # Holdout season (e.g., 2025 for 2025-2026)
    holdout_season_start_year: int = 2025

    # Lineup inference
    lineup_lookahead_stints: int = 2
    lineup_use_state_machine: bool = True
    lineup_lookahead_fallback: bool = True

    # Optional CSV: columns event_type, pipeline_role, notes
    event_roles_path: Path | None = None

    # Split windows (days) for date-based rolling validation
    split_val_window_days: int = 21

    # KenPom (placeholder for downstream integration)
    kenpom_username: str | None = None
    kenpom_password: str | None = None

    def resolved_raw_dir(self) -> Path:
        return self.raw_dir or (self.data_dir / "raw")

    def resolved_curated_dir(self) -> Path:
        return self.curated_dir or (self.data_dir / "curated")

    def resolved_features_dir(self) -> Path:
        return self.features_dir or (self.data_dir / "features")

    def resolved_splits_dir(self) -> Path:
        return self.splits_dir or (self.data_dir / "splits")


def get_settings() -> Settings:
    return Settings()
