import json

import pytest
from starlette.requests import Request

from app.config import COOKIE_NAME, Settings
from app.security import (
    UNSET,
    SettingsError,
    build_updated_config,
    cookie_config,
    cookie_secure_for,
    decrypt_config,
    derive_fernet,
    encrypt_config,
    public_settings,
    resolve_api_key,
    validate_api_key,
    validate_base_url,
    validate_model,
)


def make_request(headers=None, cookies=None, scheme="http"):
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    if cookies:
        cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items())
        raw_headers.append((b"cookie", cookie_header.encode("latin-1")))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": scheme,
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "root_path": "",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
        "app": None,
    }
    return Request(scope)


def dev_settings(**env):
    base = {"APP_ENV": "development", "APP_SECRET": "test-secret"}
    base.update(env)
    return Settings.from_env(base)


def prod_settings(**env):
    base = {"APP_ENV": "production", "APP_SECRET": "test-secret"}
    base.update(env)
    return Settings.from_env(base)


# ---- Fernet config round-trip -------------------------------------------------


def test_encrypt_decrypt_round_trip():
    cipher = derive_fernet("secret-one")
    payload = {"v": 1, "api_key": "gsk_test_123456", "base_url": "https://api.groq.com/openai/v1", "model": "whisper-large-v3"}
    token = encrypt_config(cipher, payload)
    assert "gsk_test_123456" not in token
    assert decrypt_config(cipher, token) == payload


def test_decrypt_rejects_tampered_wrong_key_and_garbage():
    cipher = derive_fernet("secret-one")
    other = derive_fernet("secret-two")
    token = encrypt_config(cipher, {"v": 1, "api_key": "gsk_test_123456"})
    assert decrypt_config(other, token) is None
    assert decrypt_config(cipher, token[:-4] + "AAAA") is None
    assert decrypt_config(cipher, "not-a-token") is None
    assert decrypt_config(cipher, None) is None
    assert decrypt_config(cipher, "") is None
    assert decrypt_config(cipher, "x" * 5000) is None


def test_decrypt_rejects_wrong_shape():
    cipher = derive_fernet("secret-one")
    for payload in ({"api_key": "x"}, {"v": 2, "api_key": "x"}, ["list"], "string"):
        token = encrypt_config(cipher, payload if isinstance(payload, dict) else {"v": 1, "x": payload})
        if isinstance(payload, dict):
            assert decrypt_config(cipher, token) is None
    # Non-dict JSON directly encrypted.
    raw = cipher.encrypt(json.dumps(["a"]).encode()).decode()
    assert decrypt_config(cipher, raw) is None


def test_derive_fernet_is_deterministic():
    a = derive_fernet("same")
    b = derive_fernet("same")
    token = encrypt_config(a, {"v": 1})
    assert decrypt_config(b, token) == {"v": 1}


# ---- validation ---------------------------------------------------------------


def test_validate_api_key():
    assert validate_api_key("  gsk_abcdef123456  ") == "gsk_abcdef123456"
    with pytest.raises(SettingsError):
        validate_api_key("short")
    with pytest.raises(SettingsError):
        validate_api_key("x" * 513)
    with pytest.raises(SettingsError):
        validate_api_key("gsk_abc def12345")
    with pytest.raises(SettingsError):
        validate_api_key("gsk_abc\ndef12345")
    with pytest.raises(SettingsError):
        validate_api_key(12345678)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://api.groq.com/openai/v1", "https://api.groq.com/openai/v1"),
        ("https://api.groq.com/openai/v1/", "https://api.groq.com/openai/v1"),
        ("HTTPS://API.groq.com/openai/v1/", "https://API.groq.com/openai/v1"),
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("http://192.168.1.5:8000/v1", "http://192.168.1.5:8000/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
        ("http://localhost:8000", "http://localhost:8000"),
    ],
)
def test_validate_base_url_accepts(raw, expected):
    assert validate_base_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "ftp://example.com",
        "file:///etc/passwd",
        "not a url",
        "https://",
        "https://user:pass@example.com/v1",
        "https://user@example.com/v1",
        "https://example.com/v1?x=1",
        "https://example.com/v1#frag",
        "https://example.com:99999/v1",
        "https://example.com/v1 extra",
        "https://example.com/\nv1",
        12345,
    ],
)
def test_validate_base_url_rejects(raw):
    with pytest.raises(SettingsError):
        validate_base_url(raw)


def test_validate_model():
    settings = prod_settings()
    assert validate_model("whisper-large-v3", settings) == "whisper-large-v3"
    assert validate_model("whisper-large-v3-turbo", settings) == "whisper-large-v3-turbo"
    with pytest.raises(SettingsError):
        validate_model("whisper-large-v9", settings)
    with pytest.raises(SettingsError):
        validate_model(None, settings)


# ---- config updates -----------------------------------------------------------


def test_build_updated_config_defaults():
    settings = dev_settings()
    cfg = build_updated_config({}, settings=settings)
    assert cfg == {"v": 1, "base_url": settings.groq_base_url, "model": settings.default_model}


def test_build_updated_config_sets_and_preserves():
    settings = dev_settings()
    cfg = build_updated_config({}, settings=settings, api_key="gsk_abc123456", base_url="https://example.com/v1/")
    assert cfg["api_key"] == "gsk_abc123456"
    assert cfg["base_url"] == "https://example.com/v1"

    # Omitted fields keep existing values.
    cfg2 = build_updated_config(cfg, settings=settings, model="whisper-large-v3")
    assert cfg2["api_key"] == "gsk_abc123456"
    assert cfg2["base_url"] == "https://example.com/v1"
    assert cfg2["model"] == "whisper-large-v3"

    # clear_key removes the key but keeps other settings.
    cfg3 = build_updated_config(cfg2, settings=settings, clear_key=True)
    assert "api_key" not in cfg3
    assert cfg3["base_url"] == "https://example.com/v1"

    # new key replaces old one.
    cfg4 = build_updated_config(cfg2, settings=settings, api_key="gsk_newkey9999")
    assert cfg4["api_key"] == "gsk_newkey9999"


def test_build_updated_config_ignores_bad_stored_values():
    settings = dev_settings()
    cfg = build_updated_config(
        {"v": 1, "base_url": "ftp://bad", "model": "nope", "api_key": "gsk_abc123456"},
        settings=settings,
    )
    assert cfg["base_url"] == settings.groq_base_url
    assert cfg["model"] == settings.default_model
    assert cfg["api_key"] == "gsk_abc123456"


def test_build_updated_config_invalid_raises():
    settings = dev_settings()
    with pytest.raises(SettingsError):
        build_updated_config({}, settings=settings, api_key="short")
    with pytest.raises(SettingsError):
        build_updated_config({}, settings=settings, base_url="ftp://x")
    with pytest.raises(SettingsError):
        build_updated_config({}, settings=settings, model="nope")


def test_unset_sentinel_prevents_null_from_clearing():
    settings = dev_settings()
    cfg = build_updated_config({}, settings=settings, api_key="gsk_abc123456")
    cfg2 = build_updated_config(cfg, settings=settings, api_key=None)
    assert cfg2["api_key"] == "gsk_abc123456"


# ---- cookie flags --------------------------------------------------------------


def test_cookie_secure_auto():
    settings_auto = prod_settings()
    assert cookie_secure_for(make_request(scheme="http"), settings_auto) is False
    assert cookie_secure_for(make_request(scheme="https"), settings_auto) is True
    forwarded = make_request(headers={"X-Forwarded-Proto": "https"})
    assert cookie_secure_for(forwarded, settings_auto) is True
    forwarded_multi = make_request(headers={"X-Forwarded-Proto": "https, http"})
    assert cookie_secure_for(forwarded_multi, settings_auto) is True


def test_cookie_secure_overrides():
    forced_true = prod_settings(COOKIE_SECURE="true")
    forced_false = prod_settings(COOKIE_SECURE="false")
    assert cookie_secure_for(make_request(scheme="http"), forced_true) is True
    assert cookie_secure_for(make_request(scheme="https"), forced_false) is False


# ---- key resolution ------------------------------------------------------------


def test_resolve_api_key_cookie(monkeypatch):
    monkeypatch.delenv("api_token", raising=False)
    settings = prod_settings()
    cipher = derive_fernet(settings.app_secret)
    token = encrypt_config(cipher, {"v": 1, "api_key": "gsk_cookie123456"})
    request = make_request(cookies={COOKIE_NAME: token})
    assert resolve_api_key(request, settings, cipher) == ("gsk_cookie123456", "cookie")


def test_resolve_api_key_env_fallback_only_in_dev(monkeypatch):
    monkeypatch.setenv("api_token", "env_key_123456")
    dev = dev_settings()
    cipher = derive_fernet(dev.app_secret)
    request = make_request()
    assert resolve_api_key(request, dev, cipher) == ("env_key_123456", "env")

    prod = prod_settings()
    prod_cipher = derive_fernet(prod.app_secret)
    assert resolve_api_key(request, prod, prod_cipher) == (None, None)

    monkeypatch.delenv("api_token")
    assert resolve_api_key(request, dev, cipher) == (None, None)


def test_resolve_api_key_cookie_beats_env(monkeypatch):
    monkeypatch.setenv("api_token", "env_key_123456")
    settings = dev_settings()
    cipher = derive_fernet(settings.app_secret)
    token = encrypt_config(cipher, {"v": 1, "api_key": "gsk_cookie123456"})
    request = make_request(cookies={COOKIE_NAME: token})
    assert resolve_api_key(request, settings, cipher) == ("gsk_cookie123456", "cookie")


def test_invalid_cookie_ignored(monkeypatch):
    monkeypatch.delenv("api_token", raising=False)
    settings = dev_settings()
    cipher = derive_fernet(settings.app_secret)
    request = make_request(cookies={COOKIE_NAME: "garbage"})
    assert cookie_config(request, cipher) == {}
    assert resolve_api_key(request, settings, cipher) == (None, None)


# ---- public settings payload ---------------------------------------------------


def test_public_settings_never_leaks_key(monkeypatch):
    monkeypatch.setenv("api_token", "env_key_123456")
    settings = dev_settings()
    cipher = derive_fernet(settings.app_secret)
    token = encrypt_config(cipher, {"v": 1, "api_key": "gsk_cookie123456", "base_url": "https://example.com/v1", "model": "whisper-large-v3"})
    request = make_request(cookies={COOKIE_NAME: token})

    payload = public_settings(request, settings, cipher)
    assert payload == {
        "has_key": True,
        "key_source": "cookie",
        "dev_key_available": True,
        "base_url": "https://example.com/v1",
        "model": "whisper-large-v3",
        "cookie_secure": False,
    }
    dumped = json.dumps(payload)
    assert "gsk_cookie123456" not in dumped
    assert "env_key_123456" not in dumped
    assert "api_key" not in payload


def test_public_settings_without_cookie(monkeypatch):
    monkeypatch.delenv("api_token", raising=False)
    settings = prod_settings()
    cipher = derive_fernet(settings.app_secret)
    payload = public_settings(make_request(), settings, cipher)
    assert payload["has_key"] is False
    assert payload["key_source"] is None
    assert payload["dev_key_available"] is False
    assert payload["base_url"] == settings.groq_base_url
    assert payload["model"] == settings.default_model
