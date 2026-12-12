"""Runtime settings, read from environment variables prefixed ``DAMU_`` (or a .env file)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DAMU_", env_file=".env", extra="ignore")

    # --- models -------------------------------------------------------------------------------
    mode: Literal["auto", "live", "offline"] = "auto"
    claude_model: str = "claude-fable-5-2"
    gemini_model: str = "gemini-4-carbon"
    llm_timeout_s: float = Field(120.0, gt=0, description="per-request timeout")
    llm_max_attempts: int = Field(3, ge=1, le=8)
    max_model_calls_per_job: int = Field(200, ge=10, description="hard cap on billable model calls per job")
    send_pdf: bool = False

    # --- pipeline -----------------------------------------------------------------------------
    deformable: bool = False
    lesion_model: Literal["auto", "off", "required"] = "auto"  # free local lung-lesion network
    lesion_device: Literal["auto", "cpu", "cuda", "mps"] = "auto"  # mps = Apple-silicon GPU (opt-in)
    min_cnr: float = 3.0
    coarse_slices: int = Field(16, ge=4, le=64)
    localizer_workers: int = Field(4, ge=1, le=16)

    # --- service ------------------------------------------------------------------------------
    data_dir: Path = Path("./var")
    api_keys: str = Field("", description="comma-separated API keys accepted in the X-API-Key header")
    auth_disabled: bool = Field(False, description="DANGER: open API (public demo with synthetic data only)")
    allow_uploads: bool = Field(True, description="false = demo cases only (public deployments)")
    max_upload_mb: int = Field(1024, ge=1)
    max_concurrent_jobs: int = Field(1, ge=1, le=16)
    job_timeout_s: int = Field(1800, ge=60)
    job_ttl_hours: float = Field(24.0, gt=0, description="results (possibly PHI) are deleted after this")
    max_queued_jobs: int = Field(20, ge=1)
    rate_limit_per_hour: int = Field(60, ge=1, description="job submissions per client IP per hour")
    cors_origins: str = ""
    log_json: bool = True
    log_level: str = "INFO"

    @field_validator("data_dir")
    @classmethod
    def _abs(cls, v: Path) -> Path:
        return v.expanduser().resolve()

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


def load_env_file() -> None:
    """Copy the lines of ``.env`` into the process environment; variables that are already set win.

    ``Settings`` reads only its own ``DAMU_*`` fields from ``.env``. The provider SDKs and provider selection look for
    ``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY`` in the environment, so without this a key kept in ``.env`` is ignored
    and Damu silently runs on the offline stand-ins. ``DAMU_ENV_FILE`` names another file; empty disables loading.
    """
    path = os.environ.get("DAMU_ENV_FILE", ".env")
    if path and Path(path).is_file():
        from dotenv import load_dotenv

        load_dotenv(path, override=False)


@lru_cache
def get_settings() -> Settings:
    load_env_file()
    return Settings()
