"""Configuration management and directory path helpers for VibeResume."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from dotenv import dotenv_values


def sanitize_filename_slug(raw: str, fallback: str = "project") -> str:
    """Convert any project_id or Windows path (e.g. 'd:/人工智能/lab2') into a safe single filename prefix."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", str(raw or "")).strip("._")
    return (cleaned[:64] if cleaned else fallback)


def get_project_root() -> Path:
    """Return the root directory of the VibeResume project."""
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return the directory containing sample projects, job catalog, and scenario datasets."""
    return get_project_root() / "data"


def get_runs_dir() -> Path:
    """Return the directory used to store real run logs, charts, and exported resumes."""
    runs_dir = get_project_root() / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    return runs_dir


def get_exports_dir() -> Path:
    """Return the directory used for exported HTML, DOCX, and PDF resume files."""
    exports_dir = get_runs_dir() / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    return exports_dir


def get_charts_dir() -> Path:
    """Return the directory used for generated Matplotlib visualization images."""
    charts_dir = get_runs_dir() / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    return charts_dir


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables or .env."""

    deepseek_api_key: str
    deepseek_base_url: str = "https://chat.ecnu.edu.cn/open/api/v1"
    deepseek_model: str = "ecnu-max"
    temperature: float = 0.2
    timeout_seconds: float = 95.0
    max_retries: int = 2

    @classmethod
    def load(cls, env_path: Path | None = None) -> "Settings":
        """Load settings dynamically from .env (supports live hot-reload on edit) with OS env fallback."""
        target_env = env_path or (get_project_root() / ".env")
        file_vals: dict[str, str | None] = {}
        if target_env.exists():
            file_vals = dotenv_values(dotenv_path=target_env)

        def _pick(key: str, default: str) -> str:
            fval = (file_vals.get(key) or "").strip()
            if fval:
                return fval
            return os.getenv(key, default).strip()

        return cls(
            deepseek_api_key=_pick("DEEPSEEK_API_KEY", ""),
            deepseek_base_url=_pick("DEEPSEEK_BASE_URL", "https://chat.ecnu.edu.cn/open/api/v1"),
            deepseek_model=_pick("DEEPSEEK_MODEL", "ecnu-max"),
            temperature=float(_pick("DEEPSEEK_TEMPERATURE", "0.2")),
            timeout_seconds=float(_pick("DEEPSEEK_TIMEOUT_SECONDS", "95")),
            max_retries=int(_pick("DEEPSEEK_MAX_RETRIES", "2")),
        )

    def has_valid_api_key(self) -> bool:
        """Return True if a non-placeholder API key is configured."""
        k = self.deepseek_api_key.strip()
        if not k:
            return False
        placeholders = {
            "your_deepseek_api_key_here",
            "your_ecnu_api_key_here",
            "your_openai_compat_api_key_here",
        }
        if k in placeholders or "your_" in k.lower() or "xxxx" in k.lower():
            return False
        if any("\u4e00" <= ch <= "\u9fff" for ch in k):
            return False
        return True
