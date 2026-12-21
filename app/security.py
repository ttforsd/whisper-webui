"""Settings cookie handling (Fernet-encrypted), validation and key resolution.

The user's API key is stored only inside an HttpOnly cookie whose value is a
Fernet token derived from ``APP_SECRET``. It is decrypted into a local variable
for the duration of a request and never logged, snapshotted, or persisted.

In development only (APP_ENV=development), when no cookie key is present, the
server may fall back to the ``api_token`` environment variable — strictly
server-side, never exposed to the browser.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Any
from urllib.parse import urlsplit

from cryptography.fernet import Fernet, InvalidToken

from .config import COOKIE_MAX_AGE_S, COOKIE_NAME, Settings

UNSET: Any = object()

KEY_MIN_LEN = 8
KEY_MAX_LEN = 512


class SettingsError(ValueError):
    """Invalid user-supplied setting (message is safe to show to the user)."""


def derive_fernet(secret: str) -> Fernet:
    key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode("utf-8")).digest())
    return Fernet(key)


def encrypt_config(cipher: Fernet, config: dict) -> str:
    data = json.dumps(config, separators=(",", ":")).encode("utf-8")
    return cipher.encrypt(data).decode("ascii")


def decrypt_config(cipher: Fernet, token: str | None) -> dict | None:
    if not token or len(token) > 4096:
        return None
    try:
        raw = cipher.decrypt(token.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except (InvalidToken, ValueError, TypeError, UnicodeError):
        return None
    if not isinstance(data, dict) or data.get("v") != 1:
        return None
    return data


def validate_api_key(raw: Any) -> str:
    if not isinstance(raw, str):
        raise SettingsError("API key must be a string.")
    value = raw.strip()
    if not (KEY_MIN_LEN <= len(value) <= KEY_MAX_LEN):
        raise SettingsError(f"API key must be between {KEY_MIN_LEN} and {KEY_MAX_LEN} characters.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise SettingsError("API key must not contain whitespace or control characters.")
    return value


def validate_base_url(raw: Any) -> str:
    if not isinstance(raw, str):
        raise SettingsError("Base URL must be a string.")
    value = raw.strip()
    if not value:
        raise SettingsError("Base URL must not be empty.")
    if len(value) > 2048:
        raise SettingsError("Base URL is too long.")
    if any(ch.isspace() or ord(ch) < 0x20 for ch in value):
        raise SettingsError("Base URL must not contain whitespace or control characters.")
    parts = urlsplit(value)
    if parts.scheme.lower() not in {"http", "https"}:
        raise SettingsError("Base URL must start with http:// or https://.")
    if not parts.hostname:
        raise SettingsError("Base URL needs a host name.")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise SettingsError("Base URL must not include credentials.")
    try:
        parts.port  # noqa: B018 - raises ValueError on an invalid port
    except ValueError:
        raise SettingsError("Base URL has an invalid port.") from None
    if parts.query or parts.fragment:
        raise SettingsError("Base URL must not include a query string or fragment.")
    path = parts.path.rstrip("/")
    return f"{parts.scheme.lower()}://{parts.netloc}{path}"


def validate_model(raw: Any, settings: Settings) -> str:
    if not isinstance(raw, str) or raw not in settings.models:
        raise SettingsError("Unknown model. Choose one of: " + ", ".join(settings.models) + ".")
    return raw


def api_key_from_config(config: dict) -> str | None:
    key = config.get("api_key")
    if isinstance(key, str) and key.strip():
        return key.strip()
    return None


def effective_base_url(config: dict, settings: Settings) -> str:
    raw = config.get("base_url")
    if isinstance(raw, str):
        try:
            return validate_base_url(raw)
        except SettingsError:
            pass
    return settings.groq_base_url


def effective_model(config: dict, settings: Settings) -> str:
    model = config.get("model")
    if isinstance(model, str) and model in settings.models:
        return model
    return settings.default_model


def build_updated_config(
    existing: dict,
    *,
    settings: Settings,
    api_key: Any = UNSET,
    clear_key: bool = False,
    base_url: Any = UNSET,
    model: Any = UNSET,
) -> dict:
    """Return a new cookie config with the requested changes applied."""
    config: dict[str, Any] = {
        "v": 1,
        "base_url": effective_base_url(existing, settings),
        "model": effective_model(existing, settings),
    }
    key = None if clear_key else api_key_from_config(existing)
    if api_key is not UNSET and api_key is not None:
        key = validate_api_key(api_key)
    if key:
        config["api_key"] = key
    if base_url is not UNSET and base_url is not None:
        config["base_url"] = validate_base_url(base_url)
    if model is not UNSET and model is not None:
        config["model"] = validate_model(model, settings)
    return config


def cookie_config(request, cipher: Fernet) -> dict:
    """Decrypted cookie payload (empty dict when missing/invalid)."""
    raw = decrypt_config(cipher, request.cookies.get(COOKIE_NAME))
    return raw or {}


def cookie_secure_for(request, settings: Settings) -> bool:
    mode = settings.cookie_secure
    if mode == "true":
        return True
    if mode == "false":
        return False
    if request.url.scheme == "https":
        return True
    proto = request.headers.get("x-forwarded-proto", "")
    return proto.split(",")[0].strip().lower() == "https"


def cookie_response_kwargs(request, settings: Settings) -> dict:
    return {
        "max_age": COOKIE_MAX_AGE_S,
        "path": "/",
        "httponly": True,
        "samesite": "strict",
        "secure": cookie_secure_for(request, settings),
    }


def dev_key_available(settings: Settings) -> bool:
    return settings.app_env == "development" and bool((os.getenv("api_token") or "").strip())


def _env_dev_key(settings: Settings) -> str | None:
    if settings.app_env != "development":
        return None
    token = (os.getenv("api_token") or "").strip()
    return token or None


def resolve_api_key(request, settings: Settings, cipher: Fernet) -> tuple[str | None, str | None]:
    """Return ``(api_key, source)`` for this request; source is cookie|env|None."""
    key = api_key_from_config(cookie_config(request, cipher))
    if key:
        return key, "cookie"
    env_key = _env_dev_key(settings)
    if env_key:
        return env_key, "env"
    return None, None


def public_settings_from_config(request, settings: Settings, config: dict) -> dict:
    """Status payload for a given cookie config (never contains the key)."""
    if api_key_from_config(config):
        source = "cookie"
    elif _env_dev_key(settings):
        source = "env"
    else:
        source = None
    return {
        "has_key": source is not None,
        "key_source": source,
        "dev_key_available": dev_key_available(settings),
        "base_url": effective_base_url(config, settings),
        "model": effective_model(config, settings),
        "cookie_secure": cookie_secure_for(request, settings),
    }


def public_settings(request, settings: Settings, cipher: Fernet) -> dict:
    """Status payload safe to send to the browser (never contains the key)."""
    return public_settings_from_config(request, settings, cookie_config(request, cipher))
