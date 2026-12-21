"""Application configuration loaded from environment variables.

This module is pure: it never reads a .env file. Only ``main.py`` calls
``load_dotenv()`` at runtime, which keeps tests from ever picking up local
secrets.
"""

from __future__ import annotations

import os
import secrets
import tempfile
from dataclasses import dataclass, field
from typing import Mapping

MODELS: tuple[str, ...] = ("whisper-large-v3", "whisper-large-v3-turbo")
DEFAULT_MODEL = "whisper-large-v3-turbo"
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LADDER_KBPS: tuple[int, ...] = (128, 96, 64, 48, 32, 24, 16)
DEFAULT_PLATFORM_HOSTS: tuple[str, ...] = (
    "youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "vimeo.com",
    "soundcloud.com",
)
MIN_AUDIO_SECONDS = 0.01
MIN_BILLED_SECONDS = 10.0
COOKIE_NAME = "wsp_cfg"
COOKIE_MAX_AGE_S = 90 * 24 * 3600


def _parse_int(env: Mapping[str, str], key: str, default: int, *, minimum: int = 0) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"Environment variable {key} must be an integer") from None
    if value < minimum:
        raise ValueError(f"Environment variable {key} must be >= {minimum}")
    return value


def _parse_float(env: Mapping[str, str], key: str, default: float, *, minimum: float = 0.0) -> float:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        raise ValueError(f"Environment variable {key} must be a number") from None
    if value < minimum:
        raise ValueError(f"Environment variable {key} must be >= {minimum}")
    return value


def _parse_csv(env: Mapping[str, str], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    return tuple(part.strip().lower() for part in raw.split(",") if part.strip())


def _parse_remote_components(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = env.get("YTDLP_REMOTE_COMPONENTS")
    if raw is None or raw.strip() == "":
        return ("ejs:github",)
    if raw.strip().lower() in {"none", "off"}:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


_BROWSER_NAMES = frozenset(
    {"brave", "chrome", "chromium", "edge", "firefox", "opera", "safari", "vivaldi", "whale"}
)


def _parse_cookies_from_browser(env: Mapping[str, str]) -> str | None:
    raw = (env.get("YTDLP_COOKIES_FROM_BROWSER") or "").strip().lower()
    if not raw:
        return None
    if raw not in _BROWSER_NAMES:
        raise ValueError(
            "YTDLP_COOKIES_FROM_BROWSER must be one of: " + ", ".join(sorted(_BROWSER_NAMES))
        )
    return raw


def _parse_client_list(env: Mapping[str, str], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    if raw.strip().lower() in {"none", "off"}:
        return ()
    return tuple(part.strip().lower() for part in raw.split(",") if part.strip())


def _parse_ladder(env: Mapping[str, str]) -> tuple[int, ...]:
    raw = env.get("GROQ_LADDER_KBPS")
    if raw is None or raw.strip() == "":
        return DEFAULT_LADDER_KBPS
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            kbps = int(part)
        except ValueError:
            raise ValueError("Environment variable GROQ_LADDER_KBPS must be comma-separated integers") from None
        if kbps <= 0:
            raise ValueError("GROQ_LADDER_KBPS values must be positive")
        values.append(kbps)
    if not values:
        raise ValueError("GROQ_LADDER_KBPS must contain at least one bitrate")
    # Highest first so selection logic can pick the best rung that fits.
    return tuple(sorted(set(values), reverse=True))


def _parse_cookie_secure(env: Mapping[str, str]) -> str:
    raw = (env.get("COOKIE_SECURE") or "auto").strip().lower()
    if raw in {"auto", "true", "false"}:
        return raw
    raise ValueError("COOKIE_SECURE must be one of: auto, true, false")


@dataclass(frozen=True)
class Limits:
    """Provider limits and the bitrate ladder used for preprocessing."""

    max_upload_bytes: int = 25 * 1024 * 1024
    rpm: int = 10
    rpd: int = 100
    ash_seconds: float = 1800.0
    asd_seconds: float = 7200.0
    ladder_kbps: tuple[int, ...] = DEFAULT_LADDER_KBPS
    min_audio_seconds: float = MIN_AUDIO_SECONDS
    min_billed_seconds: float = MIN_BILLED_SECONDS

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Limits":
        max_upload_mb = _parse_float(env, "GROQ_MAX_UPLOAD_MB", 25.0, minimum=0.001)
        return cls(
            max_upload_bytes=int(max_upload_mb * 1024 * 1024),
            rpm=_parse_int(env, "GROQ_RPM", 10, minimum=1),
            rpd=_parse_int(env, "GROQ_RPD", 100, minimum=1),
            ash_seconds=_parse_float(env, "GROQ_ASH_SECONDS", 1800.0, minimum=1.0),
            asd_seconds=_parse_float(env, "GROQ_ASD_SECONDS", 7200.0, minimum=1.0),
            ladder_kbps=_parse_ladder(env),
        )

    def to_public_dict(self) -> dict:
        return {
            "max_upload_bytes": self.max_upload_bytes,
            "rpm": self.rpm,
            "rpd": self.rpd,
            "ash_seconds": self.ash_seconds,
            "asd_seconds": self.asd_seconds,
            "min_billed_seconds": self.min_billed_seconds,
            "ladder_kbps": list(self.ladder_kbps),
        }


@dataclass(frozen=True)
class Settings:
    app_env: str = "production"
    app_secret: str = field(default="", repr=False)
    secret_is_ephemeral: bool = False
    cookie_secure: str = "auto"
    groq_base_url: str = DEFAULT_BASE_URL
    default_model: str = DEFAULT_MODEL
    models: tuple[str, ...] = MODELS
    limits: Limits = field(default_factory=Limits)
    max_speedup: float = 4.0
    max_chunks: int = 24
    auto_retry_max_wait_s: float = 20.0
    max_upload_bytes: int = 2048 * 1024 * 1024
    max_download_bytes: int = 2048 * 1024 * 1024
    job_ttl_s: int = 3600
    confirm_ttl_s: int = 1800
    max_concurrent_jobs: int = 2
    max_jobs: int = 50
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    ytdlp_remote_components: tuple[str, ...] = ("ejs:github",)
    ytdlp_cookiefile: str | None = None
    ytdlp_cookies_from_browser: str | None = None
    ytdlp_player_client: tuple[str, ...] = ()
    ytdlp_player_client_fallbacks: tuple[str, ...] = ("web_embedded", "mweb", "tv_simply")
    allowed_platform_hosts: tuple[str, ...] = DEFAULT_PLATFORM_HOSTS
    tmp_root: str = field(default_factory=lambda: os.path.join(tempfile.gettempdir(), "whisper-webui"))

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        app_env = (env.get("APP_ENV") or "production").strip().lower()
        is_dev = app_env == "development"

        secret = (env.get("APP_SECRET") or "").strip()
        secret_is_ephemeral = False
        if not secret:
            if is_dev:
                secret = secrets.token_urlsafe(48)
                secret_is_ephemeral = True
            else:
                raise RuntimeError(
                    "APP_SECRET must be set (any long random string). "
                    "For local development you can also set APP_ENV=development."
                )

        base_url = (env.get("GROQ_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")

        return cls(
            app_env=app_env,
            app_secret=secret,
            secret_is_ephemeral=secret_is_ephemeral,
            cookie_secure=_parse_cookie_secure(env),
            groq_base_url=base_url,
            limits=Limits.from_env(env),
            max_speedup=_parse_float(env, "MAX_SPEEDUP", 4.0, minimum=1.0),
            max_chunks=_parse_int(env, "MAX_CHUNKS", 24, minimum=1),
            auto_retry_max_wait_s=_parse_float(env, "AUTO_RETRY_MAX_WAIT_S", 20.0),
            max_upload_bytes=int(_parse_float(env, "MAX_UPLOAD_MB", 2048.0, minimum=0.001) * 1024 * 1024),
            max_download_bytes=int(_parse_float(env, "MAX_DOWNLOAD_MB", 2048.0, minimum=0.001) * 1024 * 1024),
            job_ttl_s=_parse_int(env, "JOB_TTL_S", 3600, minimum=1),
            confirm_ttl_s=_parse_int(env, "CONFIRM_TTL_S", 1800, minimum=1),
            max_concurrent_jobs=_parse_int(env, "MAX_CONCURRENT_JOBS", 2, minimum=1),
            max_jobs=_parse_int(env, "MAX_JOBS", 50, minimum=1),
            ffmpeg_bin=(env.get("FFMPEG_BIN") or "ffmpeg").strip(),
            ffprobe_bin=(env.get("FFPROBE_BIN") or "ffprobe").strip(),
            ytdlp_remote_components=_parse_remote_components(env),
            ytdlp_cookiefile=((env.get("YTDLP_COOKIES_FILE") or "").strip() or None),
            ytdlp_cookies_from_browser=_parse_cookies_from_browser(env),
            ytdlp_player_client=_parse_client_list(env, "YTDLP_PLAYER_CLIENT", ()),
            ytdlp_player_client_fallbacks=_parse_client_list(
                env, "YTDLP_PLAYER_CLIENT_FALLBACKS", ("web_embedded", "mweb", "tv_simply")
            ),
            allowed_platform_hosts=_parse_csv(env, "ALLOWED_PLATFORM_HOSTS", DEFAULT_PLATFORM_HOSTS),
            tmp_root=(env.get("TMP_ROOT") or os.path.join(tempfile.gettempdir(), "whisper-webui")).strip(),
        )
