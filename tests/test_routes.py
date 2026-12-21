import asyncio
import json
import re
import shutil
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from app import pipeline
from app.config import Settings
from app.main import create_app
from app.media import MediaInfo

API_KEY = "gsk_route_test_secret_1234567890"


def make_settings(tmp_path, **env):
    base = {
        "APP_ENV": "development",
        "APP_SECRET": "route-test-secret",
        "TMP_ROOT": str(tmp_path),
    }
    base.update(env)
    return Settings.from_env(base)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings, monkeypatch):
    monkeypatch.delenv("api_token", raising=False)
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_wav(tmp_path_factory):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    path = tmp_path_factory.mktemp("media") / "tone.wav"
    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
            str(path),
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        pytest.skip("ffmpeg unavailable")
    return path


def wait_for_state(client, job_id, states, timeout=5.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        last = response.json()
        if last["state"] in states:
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {states}; last state={last and last['state']}")


def upload_wav(client, sample_wav):
    return client.post(
        "/api/jobs",
        files={"file": ("tone.wav", sample_wav.read_bytes(), "audio/wav")},
    )


def store_api_key(client, key=API_KEY):
    response = client.put("/api/settings", json={"api_key": key})
    assert response.status_code == 200
    return response


# ---- page / meta ---------------------------------------------------------------


def test_index_page_and_bootstrap(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Whisper Web UI" in response.text
    match = re.search(
        r'<script id="bootstrap" type="application/json">(.*?)</script>',
        response.text,
        re.DOTALL,
    )
    assert match, "bootstrap JSON not found"
    bootstrap = json.loads(match.group(1))
    assert set(bootstrap["models"]) == {"whisper-large-v3", "whisper-large-v3-turbo"}
    assert bootstrap["default_base_url"] == "https://api.groq.com/openai/v1"
    assert bootstrap["settings"]["has_key"] is False
    assert "api_key" not in bootstrap["settings"]
    assert len(bootstrap["languages"]) > 50
    assert bootstrap["limits"]["max_upload_bytes"] == 25 * 1024 * 1024


def test_healthz_and_meta(client):
    health = client.get("/healthz").json()
    assert health["ok"] is True
    assert set(health["tools"]) == {"ffmpeg", "ffprobe", "yt_dlp"}

    meta = client.get("/api/meta").json()
    assert meta["models"] == ["whisper-large-v3", "whisper-large-v3-turbo"]
    assert meta["max_speedup"] == 4.0
    assert meta["limits"]["rpm"] == 10


def test_unknown_route_uses_error_shape(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert "error" in body and "message" in body["error"]


# ---- settings ------------------------------------------------------------------


def test_settings_initial(client):
    body = client.get("/api/settings").json()
    assert body == {
        "has_key": False,
        "key_source": None,
        "dev_key_available": False,
        "base_url": "https://api.groq.com/openai/v1",
        "model": "whisper-large-v3-turbo",
        "cookie_secure": False,
    }


def test_settings_save_key_cookie_and_clear(client):
    response = store_api_key(client)
    body = response.json()
    assert body["has_key"] is True
    assert body["key_source"] == "cookie"
    assert "api_key" not in body
    assert API_KEY not in response.text

    set_cookie = response.headers.get("set-cookie", "")
    assert "wsp_cfg=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "samesite=strict" in set_cookie.lower()
    assert "Path=/" in set_cookie
    assert "Secure" not in set_cookie  # plain HTTP request
    token = set_cookie.split("wsp_cfg=", 1)[1].split(";", 1)[0]
    assert API_KEY not in token
    assert len(token) > 40

    # Cookie persists for subsequent requests.
    assert client.get("/api/settings").json()["has_key"] is True

    cleared = client.put("/api/settings", json={"clear_key": True})
    assert cleared.status_code == 200
    assert cleared.json()["has_key"] is False
    assert client.get("/api/settings").json()["has_key"] is False


def test_settings_secure_flag_forced(tmp_path, monkeypatch):
    monkeypatch.delenv("api_token", raising=False)
    settings = make_settings(tmp_path, COOKIE_SECURE="true")
    with TestClient(create_app(settings)) as client:
        response = store_api_key(client)
        assert "Secure" in response.headers.get("set-cookie", "")


def test_settings_validation_errors(client):
    bad_key = client.put("/api/settings", json={"api_key": "short"})
    assert bad_key.status_code == 400
    assert bad_key.json()["error"]["code"] == "invalid_settings"

    bad_url = client.put("/api/settings", json={"base_url": "ftp://example.com"})
    assert bad_url.status_code == 400

    bad_model = client.put("/api/settings", json={"model": "nope"})
    assert bad_model.status_code == 400

    ok = client.put("/api/settings", json={"base_url": "http://localhost:8000/v1/"})
    assert ok.status_code == 200
    assert ok.json()["base_url"] == "http://localhost:8000/v1"
    assert ok.json()["has_key"] is False


def test_env_dev_key_fallback(monkeypatch, settings):
    monkeypatch.setenv("api_token", "dev_env_secret_key_12345")
    with TestClient(create_app(settings)) as client:
        body = client.get("/api/settings").json()
        assert body["key_source"] == "env"
        assert body["has_key"] is True
        assert body["dev_key_available"] is True
        assert "dev_env_secret_key_12345" not in json.dumps(body)


def test_env_key_ignored_in_production(tmp_path, monkeypatch):
    monkeypatch.setenv("api_token", "dev_env_secret_key_12345")
    settings = Settings.from_env(
        {
            "APP_ENV": "production",
            "APP_SECRET": "prod-secret",
            "TMP_ROOT": str(tmp_path),
        }
    )
    with TestClient(create_app(settings)) as client:
        body = client.get("/api/settings").json()
        assert body["key_source"] is None
        assert body["dev_key_available"] is False


# ---- plan preview --------------------------------------------------------------


def test_plan_preview(client):
    plan = client.post("/api/plan", json={"duration_s": 3600, "size_bytes": 500000000}).json()
    assert plan["mode"] == "single"
    assert plan["target_kbps"] == 48
    assert "exceeds_ash" in [w["code"] for w in plan["warnings"]]

    plan2 = client.post(
        "/api/plan",
        json={"duration_s": 3600, "size_bytes": 500000000, "speedup_enabled": True, "speedup_factor": 2.0},
    ).json()
    assert plan2["target_kbps"] == 96
    assert plan2["processed_duration_s"] == pytest.approx(1800.0)
    assert "speedup_accuracy" in [w["code"] for w in plan2["warnings"]]

    bad = client.post(
        "/api/plan",
        json={"duration_s": 60, "size_bytes": 1000, "speedup_enabled": True, "speedup_factor": 99},
    )
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_speedup"

    bad2 = client.post("/api/plan", json={"duration_s": 0, "size_bytes": 1000})
    assert bad2.status_code == 400


# ---- upload + transcribe flow ----------------------------------------------------


def test_upload_preflight_and_transcribe(client, sample_wav, monkeypatch):
    calls = []

    async def fake_run(job, *, settings, client, api_key, base_url, model, language, speedup_factor, store=None):
        calls.append(
            {
                "api_key": api_key,
                "base_url": base_url,
                "model": model,
                "language": language,
                "speedup_factor": speedup_factor,
            }
        )
        job.finish(
            {
                "text": "hello world",
                "srt": "1\n00:00:00,000 --> 00:00:01,000\nhello world\n",
                "language": "en",
                "duration_s": job.media.duration_s,
                "processed_duration_s": job.media.duration_s,
                "segments": 1,
                "model": model,
                "chunks": 1,
                "speedup_factor": speedup_factor,
                "target_kbps": 128,
                "processed_bytes": 1,
                "elapsed_ms": 1,
            }
        )
        shutil.rmtree(job.dir, ignore_errors=True)

    monkeypatch.setattr(pipeline, "run_transcription", fake_run)
    store_api_key(client)

    response = upload_wav(client, sample_wav)
    assert response.status_code == 202
    snap = response.json()
    assert snap["state"] == "awaiting_confirmation"
    assert snap["source"]["filename"] == "tone.wav"
    assert snap["preflight"]["media"]["duration_s"] == pytest.approx(1.5, abs=0.1)
    assert snap["preflight"]["plan"]["mode"] == "single"
    job_id = snap["id"]

    started = client.post(
        f"/api/jobs/{job_id}/transcribe",
        json={"model": "whisper-large-v3", "language": "en", "speedup": {"enabled": False, "factor": 1.0}},
    )
    assert started.status_code == 202
    assert started.json()["state"] == "preprocessing"

    done = wait_for_state(client, job_id, {"done"})
    assert done["result"]["text"] == "hello world"
    assert "00:00:00,000 --> 00:00:01,000" in done["result"]["srt"]
    assert calls == [
        {
            "api_key": API_KEY,
            "base_url": "https://api.groq.com/openai/v1",
            "model": "whisper-large-v3",
            "language": "en",
            "speedup_factor": 1.0,
        }
    ]
    # The key never appears in any job snapshot.
    assert API_KEY not in json.dumps(done)


def test_transcribe_without_key_is_rejected(client, sample_wav):
    snap = upload_wav(client, sample_wav).json()
    response = client.post(f"/api/jobs/{snap['id']}/transcribe", json={})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "no_api_key"


def test_transcribe_bad_options(client, sample_wav, monkeypatch):
    store_api_key(client)
    snap = upload_wav(client, sample_wav).json()
    job_id = snap["id"]

    bad_language = client.post(f"/api/jobs/{job_id}/transcribe", json={"language": "xx"})
    assert bad_language.status_code == 400
    assert bad_language.json()["error"]["code"] == "invalid_language"

    bad_factor = client.post(
        f"/api/jobs/{job_id}/transcribe",
        json={"speedup": {"enabled": True, "factor": 99}},
    )
    assert bad_factor.status_code == 400
    assert bad_factor.json()["error"]["code"] == "invalid_speedup"

    bad_model = client.post(f"/api/jobs/{job_id}/transcribe", json={"model": "nope"})
    assert bad_model.status_code == 400
    # Job is still awaiting confirmation after rejected attempts.
    assert client.get(f"/api/jobs/{job_id}").json()["state"] == "awaiting_confirmation"


def test_double_transcribe_conflicts(client, sample_wav, monkeypatch):
    store_api_key(client)

    async def slow_run(job, **kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(pipeline, "run_transcription", slow_run)
    snap = upload_wav(client, sample_wav).json()
    job_id = snap["id"]
    first = client.post(f"/api/jobs/{job_id}/transcribe", json={})
    assert first.status_code == 202
    second = client.post(f"/api/jobs/{job_id}/transcribe", json={})
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "invalid_state"


def test_upload_garbage_media_fails_cleanly(client, tmp_path, settings):
    response = client.post(
        "/api/jobs",
        files={"file": ("bad.mp3", b"this is not media at all", "audio/mpeg")},
    )
    assert response.status_code == 202
    snap = response.json()
    assert snap["state"] == "failed"
    assert snap["error"]["code"] == "unreadable_media"
    # Temp dir cleaned up.
    leftovers = [p for p in tmp_path.glob("job-*")]
    assert leftovers == []


def test_upload_too_large(tmp_path, monkeypatch):
    monkeypatch.delenv("api_token", raising=False)
    settings = make_settings(tmp_path, MAX_UPLOAD_MB="0.001")  # 1048 bytes
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/jobs",
            files={"file": ("big.mp3", b"x" * 4096, "audio/mpeg")},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "upload_too_large"
        assert list(tmp_path.glob("job-*")) == []


def test_upload_without_file_is_rejected(client):
    response = client.post("/api/jobs", files={"other": ("a.txt", b"hi", "text/plain")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_delete_awaiting_job_cancels_and_cleans(client, sample_wav, tmp_path):
    snap = upload_wav(client, sample_wav).json()
    job_id = snap["id"]
    assert len(list(tmp_path.glob("job-*"))) == 1
    deleted = client.delete(f"/api/jobs/{job_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"ok": True, "state": "cancelled"}
    assert client.get(f"/api/jobs/{job_id}").json()["state"] == "cancelled"
    assert list(tmp_path.glob("job-*")) == []
    # Deleting a terminal job removes it from the store.
    again = client.delete(f"/api/jobs/{job_id}")
    assert again.status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_job_not_found(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs/nope/transcribe", json={}).status_code == 404
    assert client.delete("/api/jobs/nope").status_code == 404


# ---- URL jobs --------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/healthz",
        "http://localhost:8000/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/media.mp3",
        "file:///etc/passwd",
        "ftp://example.com/a.mp3",
        "https://user:pass@example.com/a.mp3",
        "",
    ],
)
def test_url_job_rejects_unsafe_urls(client, url):
    response = client.post("/api/jobs", json={"url": url})
    assert response.status_code == 400
    assert response.json()["error"]["code"] in {"url_not_allowed", "invalid_request"}


def test_url_job_missing_url(client):
    response = client.post("/api/jobs", json={})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_url_job_platform_creates_job(client, monkeypatch):
    async def fake_prepare(job, settings):
        job.source_path = job.dir / "source.webm"
        job.source_path.write_bytes(b"x")
        job.media = MediaInfo(
            duration_s=30.0, size_bytes=100000, container="webm", audio_codec="opus",
            channels=2, sample_rate=48000, bitrate_kbps=128, audio_streams=1, video_streams=0,
        )
        job.plan = pipeline.plan_for(job.media, settings)
        job.set_state("awaiting_confirmation", detail="ok", percent=0.0)

    monkeypatch.setattr(pipeline, "prepare_url_job", fake_prepare)
    response = client.post(
        "/api/jobs", json={"url": "https://www.youtube.com/watch?v=abc123&t=10"}
    )
    assert response.status_code == 202
    snap = response.json()
    assert snap["state"] == "downloading"
    assert snap["source"]["url"] == "https://www.youtube.com/watch?v=abc123&t=10"

    done = wait_for_state(client, snap["id"], {"awaiting_confirmation"})
    assert done["preflight"]["media"]["duration_s"] == 30.0


def test_url_job_direct_strips_query_in_snapshot(client, monkeypatch):
    async def fake_validate(url):
        from app.ssrf import ValidatedTarget, parse_url

        return ValidatedTarget(parsed=parse_url(url), ip="93.184.216.34")

    async def fake_prepare(job, settings):
        job.set_state("failed", detail="x")

    monkeypatch.setattr("app.routes.validate_direct_url", fake_validate)
    monkeypatch.setattr(pipeline, "prepare_url_job", fake_prepare)
    response = client.post(
        "/api/jobs", json={"url": "https://example.com/audio.mp3?token=secret123"}
    )
    assert response.status_code == 202
    snap = response.json()
    assert snap["source"]["url"] == "https://example.com/audio.mp3"
    assert "secret123" not in json.dumps(snap)


def test_unsupported_content_type(client):
    response = client.post("/api/jobs", data="hello", headers={"content-type": "text/plain"})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


# ---- video download + format listing -----------------------------------------------


def test_formats_endpoint_platform(client, monkeypatch):
    calls = {}

    async def fake_list(url, settings):
        calls["url"] = url
        return {
            "title": "T",
            "uploader": None,
            "duration_s": 10.0,
            "formats": [
                {
                    "format_id": "137",
                    "label": "1080p · mp4 · video only, merges with best audio",
                    "ext": "mp4",
                    "width": 1920,
                    "height": 1080,
                    "fps": 30,
                    "vcodec": "avc1",
                    "acodec": None,
                    "filesize": 10000000,
                    "needs_merge": True,
                    "audio_only": False,
                }
            ],
        }

    monkeypatch.setattr("app.routes.list_formats", fake_list)
    response = client.post("/api/formats", json={"url": "https://www.youtube.com/watch?v=abc"})
    assert response.status_code == 200
    body = response.json()
    assert calls["url"] == "https://www.youtube.com/watch?v=abc"
    assert body["formats"][0]["format_id"] == "137"
    assert body["formats"][0]["needs_merge"] is True


def test_formats_endpoint_rejects_direct_and_bad_urls(client):
    direct = client.post("/api/formats", json={"url": "https://example.com/a.mp3"})
    assert direct.status_code == 400
    assert direct.json()["error"]["code"] == "invalid_request"

    empty = client.post("/api/formats", json={"url": "  "})
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "invalid_request"

    bad = client.post("/api/formats", json={"url": "file:///etc/passwd"})
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "url_not_allowed"


def test_download_job_flow_and_file_serving(client, tmp_path, monkeypatch):
    captured = {}

    async def fake_run_download(job, *, settings):
        captured["selector"] = job.download_selector
        path = job.dir / "video.mp4"
        path.write_bytes(b"VIDEO-DATA-123")
        job.download_path = path
        job.finish(
            {
                "kind": "download",
                "filename": "My Video.mp4",
                "size_bytes": 14,
                "title": "My Video",
                "ext": "mp4",
                "width": 1280,
                "height": 720,
                "duration_s": 42.5,
                "format_id": "137+140",
                "download_url": f"/api/jobs/{job.id}/file",
            },
            detail="Video downloaded.",
        )

    monkeypatch.setattr(pipeline, "run_download_job", fake_run_download)
    response = client.post(
        "/api/jobs",
        json={
            "url": "https://www.youtube.com/watch?v=abc",
            "mode": "download",
            "format_id": "137",
            "merge": True,
        },
    )
    assert response.status_code == 202
    snap = response.json()
    assert snap["kind"] == "download"
    job_id = snap["id"]
    assert captured["selector"] == "137+bestaudio/137"

    done = wait_for_state(client, job_id, {"done"})
    assert done["result"]["kind"] == "download"
    assert done["result"]["download_url"] == f"/api/jobs/{job_id}/file"

    file_response = client.get(f"/api/jobs/{job_id}/file")
    assert file_response.status_code == 200
    assert file_response.content == b"VIDEO-DATA-123"
    disposition = file_response.headers["content-disposition"]
    assert "attachment" in disposition
    assert "My%20Video.mp4" in disposition or "My Video.mp4" in disposition
    assert file_response.headers["content-type"].startswith("video/mp4")

    deleted = client.delete(f"/api/jobs/{job_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/jobs/{job_id}/file").status_code == 404
    assert list(tmp_path.glob("job-*")) == []


def test_download_job_best_selector_and_validation(client, monkeypatch):
    captured = {}

    async def fake_run_download(job, *, settings):
        captured["selector"] = job.download_selector

    monkeypatch.setattr(pipeline, "run_download_job", fake_run_download)
    response = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "download"},
    )
    assert response.status_code == 202
    assert captured["selector"] == "bestvideo*+bestaudio/best"
    client.delete(f"/api/jobs/{response.json()['id']}")

    # Container-aware merge selectors keep mp4/webm video in its container.
    mp4 = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "download",
              "format_id": "137", "merge": True, "ext": "mp4"},
    )
    assert mp4.status_code == 202
    assert captured["selector"] == "137+bestaudio[ext=m4a]/137+bestaudio/137"
    client.delete(f"/api/jobs/{mp4.json()['id']}")

    webm = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "download",
              "format_id": "248", "merge": True, "ext": "webm"},
    )
    assert webm.status_code == 202
    assert captured["selector"] == "248+bestaudio[ext=webm]/248+bestaudio/248"
    client.delete(f"/api/jobs/{webm.json()['id']}")

    bad_ext = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "download",
              "format_id": "137", "merge": True, "ext": "mp4;rm"},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"]["code"] == "invalid_format"

    bad_format = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "download", "format_id": "bad id!"},
    )
    assert bad_format.status_code == 400
    assert bad_format.json()["error"]["code"] == "invalid_format"

    direct = client.post(
        "/api/jobs",
        json={"url": "https://example.com/a.mp4", "mode": "download"},
    )
    assert direct.status_code == 400
    assert direct.json()["error"]["code"] == "invalid_request"

    bad_mode = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "other"},
    )
    assert bad_mode.status_code == 400
    assert bad_mode.json()["error"]["code"] == "invalid_request"


def test_file_endpoint_404_cases(client, sample_wav, monkeypatch):
    assert client.get("/api/jobs/nope/file").status_code == 404

    # A transcription job has no downloadable video file.
    snap = upload_wav(client, sample_wav).json()
    response = client.get(f"/api/jobs/{snap['id']}/file")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "file_not_found"


def test_download_job_file_not_ready(client, monkeypatch):
    async def slow_run_download(job, *, settings):
        await asyncio.sleep(5)

    monkeypatch.setattr(pipeline, "run_download_job", slow_run_download)
    response = client.post(
        "/api/jobs",
        json={"url": "https://www.youtube.com/watch?v=abc", "mode": "download"},
    )
    assert response.status_code == 202
    job_id = response.json()["id"]
    file_response = client.get(f"/api/jobs/{job_id}/file")
    assert file_response.status_code == 404
    assert file_response.json()["error"]["code"] == "file_not_found"
