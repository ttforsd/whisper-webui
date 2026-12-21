import asyncio
import sys
import time
import types
from pathlib import Path

import pytest

from app.config import Settings
from app.errors import JobCancelled, JobError, UrlNotAllowed
from app.media import (
    MediaInfo,
    build_client_attempts,
    build_normalize_args,
    build_split_args,
    build_ydl_options,
    classify_url,
    download_media,
    download_with_ytdlp,
    host_matches_allowlist,
    list_formats,
    normalize_host,
    parse_ffprobe_json,
    sanitize_tool_output,
)


@pytest.fixture
def settings():
    return Settings.from_env({"APP_ENV": "development", "APP_SECRET": "x"})


def ffprobe_fixture(*, duration="12.5", with_video=True, with_audio=True, attached_pic=False):
    streams = []
    if with_video:
        video = {
            "codec_type": "video",
            "codec_name": "h264",
            "duration": duration,
            "disposition": {"attached_pic": 1 if attached_pic else 0},
        }
        streams.append(video)
    if with_audio:
        streams.append(
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "sample_rate": "48000",
                "bit_rate": "128000",
                "duration": duration,
            }
        )
    return {
        "streams": streams,
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": duration,
            "size": "1234567",
            "bit_rate": "256000",
            "tags": {"title": "Clip"},
        },
    }


def test_parse_ffprobe_video_audio():
    info = parse_ffprobe_json(ffprobe_fixture())
    assert isinstance(info, MediaInfo)
    assert info.duration_s == pytest.approx(12.5)
    assert info.size_bytes == 1234567
    assert info.audio_codec == "aac"
    assert info.channels == 2
    assert info.sample_rate == 48000
    assert info.bitrate_kbps == 128
    assert info.audio_streams == 1
    assert info.video_streams == 1
    assert info.title == "Clip"


def test_parse_ffprobe_attached_pic_not_video():
    data = ffprobe_fixture(with_video=True, attached_pic=True, duration="30")
    info = parse_ffprobe_json(data)
    assert info.video_streams == 0


def test_parse_ffprobe_no_audio_stream():
    with pytest.raises(JobError) as exc:
        parse_ffprobe_json(ffprobe_fixture(with_audio=False))
    assert exc.value.code == "no_audio_stream"


def test_parse_ffprobe_empty_streams():
    with pytest.raises(JobError) as exc:
        parse_ffprobe_json({"streams": [], "format": {}})
    assert exc.value.code == "no_audio_stream"


def test_parse_ffprobe_duration_fallback_to_streams():
    data = ffprobe_fixture()
    data["format"].pop("duration")
    info = parse_ffprobe_json(data)
    assert info.duration_s == pytest.approx(12.5)


def test_parse_ffprobe_unknown_duration():
    data = ffprobe_fixture()
    data["format"].pop("duration")
    for stream in data["streams"]:
        stream.pop("duration", None)
    with pytest.raises(JobError) as exc:
        parse_ffprobe_json(data)
    assert exc.value.code == "unknown_duration"


def test_parse_ffprobe_audio_too_short():
    data = ffprobe_fixture(duration="0.005")
    with pytest.raises(JobError) as exc:
        parse_ffprobe_json(data)
    assert exc.value.code == "audio_too_short"


def test_parse_ffprobe_multi_streams_and_bitrate_fallback():
    data = ffprobe_fixture()
    data["streams"].append({"codec_type": "audio", "codec_name": "opus"})
    data["streams"][1].pop("bit_rate")
    info = parse_ffprobe_json(data)
    assert info.audio_streams == 2
    assert info.bitrate_kbps == 256  # fell back to format bit_rate
    assert info.audio_codec == "aac"  # first audio stream


def test_parse_ffprobe_size_fallback():
    data = ffprobe_fixture()
    data["format"].pop("size")
    info = parse_ffprobe_json(data, size_bytes=999)
    assert info.size_bytes == 999


# ---- sanitizer -----------------------------------------------------------------


def test_sanitize_tool_output():
    text = "\x1b[31mERROR:\x1b[0m failed https://example.com/a?token=secret&x=1\nsecond line\n"
    cleaned = sanitize_tool_output(text)
    assert "token=secret" not in cleaned
    assert "\x1b" not in cleaned
    assert "https://example.com/a?…" in cleaned
    assert len(sanitize_tool_output("x" * 1000)) <= 300
    assert sanitize_tool_output("") == ""
    lines = "\n".join(f"line{i}" for i in range(10))
    out = sanitize_tool_output(lines)
    assert "line9" in out and "line0" not in out


# ---- URL classification -----------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abc",
        "https://youtube.com/watch?v=abc",
        "https://m.youtube.com/watch?v=abc",
        "https://music.youtube.com/watch?v=abc",
        "https://youtu.be/abc",
        "https://www.youtube-nocookie.com/embed/abc",
        "https://vimeo.com/12345",
        "https://player.vimeo.com/video/123",
        "https://soundcloud.com/artist/track",
        "HTTPS://WWW.YOUTUBE.COM/watch?v=abc",
        "https://youtube.com./watch?v=abc",
    ],
)
def test_classify_platform_urls(url, settings):
    assert classify_url(url, settings) == "platform"


@pytest.mark.parametrize(
    "url",
    [
        "https://evil-youtube.com/watch?v=abc",
        "https://youtube.com.evil.com/watch?v=abc",
        "https://example.com/video.mp4",
        "http://192.168.1.5/media.mp3",
        "https://notyoutube.com/watch?v=abc",
    ],
)
def test_classify_direct_urls(url, settings):
    assert classify_url(url, settings) == "direct"


@pytest.mark.parametrize(
    "url",
    ["ftp://youtube.com/x", "file:///etc/passwd", "https://user@youtube.com/x", "not a url", ""],
)
def test_classify_rejects_bad_syntax(url, settings):
    with pytest.raises(UrlNotAllowed):
        classify_url(url, settings)


def test_host_matching_edge_cases():
    allowed = ("youtube.com", "youtu.be")
    assert host_matches_allowlist("youtube.com", allowed)
    assert host_matches_allowlist("www.youtube.com", allowed)
    assert host_matches_allowlist("music.youtube.com.", allowed)
    assert not host_matches_allowlist("notyoutube.com", allowed)
    assert not host_matches_allowlist("youtube.com.evil.com", allowed)
    assert not host_matches_allowlist("", allowed)
    assert normalize_host(" WWW.Example.COM. ") == "example.com"


def test_classify_custom_allowlist():
    settings = Settings.from_env(
        {"APP_ENV": "development", "APP_SECRET": "x", "ALLOWED_PLATFORM_HOSTS": "example.org"}
    )
    assert classify_url("https://media.example.org/file", settings) == "platform"
    assert classify_url("https://youtube.com/watch?v=abc", settings) == "direct"


# ---- command building --------------------------------------------------------------


def test_build_normalize_args_basic(settings, tmp_path):
    args = build_normalize_args(settings, Path("/in.mp4"), Path("/out.mp3"), 48)
    assert args[0] == settings.ffmpeg_bin
    assert "-vn" in args
    assert ["-ac", "1"] == args[args.index("-ac") : args.index("-ac") + 2]
    assert args[args.index("-ar") + 1] == "16000"
    assert args[args.index("-b:a") + 1] == "48k"
    assert args[args.index("-map") + 1] == "0:a:0"
    assert "-af" not in args
    assert args[-1] == "/out.mp3"
    assert args[args.index("-progress") + 1] == "pipe:1"


def test_build_normalize_args_with_speedup(settings):
    args = build_normalize_args(settings, Path("/in.mp4"), Path("/out.mp3"), 32, speedup_factor=2.5)
    idx = args.index("-af")
    assert args[idx + 1] == "atempo=2.0,atempo=1.250000"


def test_build_split_args(settings, tmp_path):
    args = build_split_args(settings, tmp_path / "processed.mp3", tmp_path, 123.4567)
    assert args[args.index("-segment_time") + 1] == "123.457"
    assert args[args.index("-f") + 1] == "segment"
    assert args[args.index("-c") + 1] == "copy"
    assert "-reset_timestamps" in args
    assert args[-1] == str(tmp_path / "chunk_%03d.mp3")


def test_build_ydl_options(tmp_path):
    hooks = [lambda status: None]
    options = build_ydl_options(
        tmp_path, max_download_bytes=1000, progress_hooks=hooks, remote_components=("ejs:github",)
    )
    assert options["outtmpl"] == str(tmp_path / "source.%(ext)s")
    assert options["noplaylist"] is True
    assert options["quiet"] is True and options["no_warnings"] is True
    assert options["max_filesize"] == 1000
    assert "bestaudio" in options["format"] and "1000" in options["format"]
    assert options["progress_hooks"] == hooks
    assert options["remote_components"] == ["ejs:github"]
    assert options["js_runtimes"] == {"deno": {}, "node": {}}
    assert options["socket_timeout"] == 15
    assert options["retries"] == 2
    match = options["match_filter"]
    assert match({"is_live": True}) is not None
    assert match({"is_live": False}) is None
    assert match({}) is None

    minimal = build_ydl_options(tmp_path, max_download_bytes=500)
    assert "remote_components" not in minimal
    assert "progress_hooks" not in minimal
    assert "logger" not in minimal


def _install_fake_ytdlp(monkeypatch, ydl_cls):
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=ydl_cls))


async def test_download_with_ytdlp_success(tmp_path, settings, monkeypatch):
    calls = {}

    class FakeYDL:
        def __init__(self, options):
            self.options = options
            calls["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            calls["url"] = url
            calls["download"] = download
            out = Path(self.options["outtmpl"].replace("%(ext)s", "webm"))
            out.write_bytes(b"a" * 500)
            hook = self.options["progress_hooks"][0]
            hook({"status": "downloading", "downloaded_bytes": 250, "total_bytes": 500})
            hook({"status": "downloading", "downloaded_bytes": 400, "total_bytes_estimate": 500})
            hook({"status": "finished", "total_bytes": 500})
            return {"requested_downloads": [{"filepath": str(out)}]}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    progress = []
    path = await download_with_ytdlp(
        "https://www.youtube.com/watch?v=abc",
        tmp_path,
        settings,
        on_progress=lambda written, total: progress.append((written, total)),
    )
    assert calls["url"] == "https://www.youtube.com/watch?v=abc"
    assert calls["download"] is True
    assert path == tmp_path / "source.webm"
    assert path.stat().st_size == 500
    assert (250, 500) in progress
    assert (400, 500) in progress
    assert (500, 500) in progress


async def test_download_with_ytdlp_falls_back_to_glob(tmp_path, settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            (tmp_path / "source.webm").write_bytes(b"x" * 10)
            (tmp_path / "source.webm.part").write_bytes(b"partial")
            return {"title": "no filepath here"}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    path = await download_with_ytdlp("https://vimeo.com/1", tmp_path, settings)
    assert path == tmp_path / "source.webm"


async def test_download_with_ytdlp_failure_sanitized(tmp_path, settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            self.options["logger"].error("ERROR: unable to download video data: HTTP Error 403: Forbidden")
            raise RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://www.youtube.com/watch?v=abc", tmp_path, settings)
    assert exc.value.code == "download_failed"
    assert "Could not download the media from that platform." in exc.value.message
    assert "403" in exc.value.message


async def test_download_with_ytdlp_uses_logger_errors_when_exception_empty(tmp_path, settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            self.options["logger"].error("ERROR: video unavailable")
            raise RuntimeError("")

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://www.youtube.com/watch?v=abc", tmp_path, settings)
    assert exc.value.code == "download_failed"
    assert "video unavailable" in exc.value.message


async def test_download_with_ytdlp_cancel_before_start(tmp_path, settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            raise AssertionError("should not start")

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        await download_with_ytdlp("https://vimeo.com/1", tmp_path, settings, cancel_event=cancel)


async def test_download_with_ytdlp_cancel_during_download(tmp_path, settings, monkeypatch):
    cancel = asyncio.Event()

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            cancel.set()
            self.options["progress_hooks"][0](
                {"status": "downloading", "downloaded_bytes": 1, "total_bytes": 10}
            )
            return {}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobCancelled):
        await download_with_ytdlp("https://vimeo.com/1", tmp_path, settings, cancel_event=cancel)


async def test_download_with_ytdlp_cancel_even_if_wrapped(tmp_path, settings, monkeypatch):
    cancel = asyncio.Event()

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            cancel.set()
            try:
                self.options["progress_hooks"][0](
                    {"status": "downloading", "downloaded_bytes": 1, "total_bytes": 10}
                )
            except Exception:
                raise RuntimeError("ERROR: wrapped abort") from None
            return {}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobCancelled):
        await download_with_ytdlp("https://vimeo.com/1", tmp_path, settings, cancel_event=cancel)


async def test_download_with_ytdlp_timeout(tmp_path, settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            time.sleep(0.4)
            return {}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://vimeo.com/1", tmp_path, settings, timeout_s=0.05)
    assert exc.value.code == "download_timeout"


async def test_download_with_ytdlp_too_large(tmp_path, monkeypatch):
    small = Settings.from_env(
        {"APP_ENV": "development", "APP_SECRET": "x", "MAX_DOWNLOAD_MB": "0.001"}
    )

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            out = Path(self.options["outtmpl"].replace("%(ext)s", "webm"))
            out.write_bytes(b"x" * 5000)
            return {"requested_downloads": [{"filepath": str(out)}]}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://vimeo.com/1", tmp_path, small)
    assert exc.value.code == "download_too_large"
    assert not (tmp_path / "source.webm").exists()


async def test_download_with_ytdlp_no_file(tmp_path, settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            return {"requested_downloads": []}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://vimeo.com/1", tmp_path, settings)
    assert exc.value.code == "download_failed"
    assert "No media file" in exc.value.message


# ---- yt-dlp client fallback + cookies -----------------------------------------------


def test_build_client_attempts_defaults(settings):
    attempts = build_client_attempts(settings)
    assert attempts == [
        None,
        {"youtube": {"player_client": ["web_embedded"]}},
        {"youtube": {"player_client": ["mweb"]}},
        {"youtube": {"player_client": ["tv_simply"]}},
    ]


def test_build_client_attempts_configured_primary_and_no_fallbacks():
    custom = Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "YTDLP_PLAYER_CLIENT": "android_vr",
            "YTDLP_PLAYER_CLIENT_FALLBACKS": "none",
        }
    )
    assert build_client_attempts(custom) == [{"youtube": {"player_client": ["android_vr"]}}]

    with_fallbacks = Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "YTDLP_PLAYER_CLIENT": "android_vr,web_safari",
        }
    )
    attempts = build_client_attempts(with_fallbacks)
    assert attempts[0] == {"youtube": {"player_client": ["android_vr", "web_safari"]}}
    assert len(attempts) == 4


def test_settings_ytdlp_env_parsing():
    s = Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "YTDLP_COOKIES_FILE": " /tmp/cookies.txt ",
            "YTDLP_COOKIES_FROM_BROWSER": "Chrome",
            "YTDLP_PLAYER_CLIENT": "web_safari, Android_VR",
            "YTDLP_PLAYER_CLIENT_FALLBACKS": "none",
        }
    )
    assert s.ytdlp_cookiefile == "/tmp/cookies.txt"
    assert s.ytdlp_cookies_from_browser == "chrome"
    assert s.ytdlp_player_client == ("web_safari", "android_vr")
    assert s.ytdlp_player_client_fallbacks == ()

    defaults = Settings.from_env({"APP_ENV": "development", "APP_SECRET": "x"})
    assert defaults.ytdlp_cookiefile is None
    assert defaults.ytdlp_cookies_from_browser is None
    assert defaults.ytdlp_player_client == ()
    assert defaults.ytdlp_player_client_fallbacks == ("web_embedded", "mweb", "tv_simply")

    with pytest.raises(ValueError):
        Settings.from_env(
            {"APP_ENV": "development", "APP_SECRET": "x", "YTDLP_COOKIES_FROM_BROWSER": "netscape"}
        )


def test_build_ydl_options_passthrough(tmp_path):
    extractor_args = {"youtube": {"player_client": ["web_embedded"]}}
    options = build_ydl_options(
        tmp_path,
        max_download_bytes=1000,
        extractor_args=extractor_args,
        cookiefile="/tmp/cookies.txt",
        cookies_from_browser="firefox",
    )
    assert options["extractor_args"] == extractor_args
    assert options["cookiefile"] == "/tmp/cookies.txt"
    assert options["cookiesfrombrowser"] == ("firefox",)


async def test_download_with_ytdlp_retries_with_fallback_on_403(tmp_path, settings, monkeypatch):
    attempts = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            extractor_args = self.options.get("extractor_args")
            attempts.append(extractor_args)
            if extractor_args is None:
                (tmp_path / "source.webm.part").write_bytes(b"partial")
                raise RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")
            out = Path(self.options["outtmpl"].replace("%(ext)s", "mp4"))
            out.write_bytes(b"x" * 100)
            return {"requested_downloads": [{"filepath": str(out)}]}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    path = await download_with_ytdlp("https://www.youtube.com/watch?v=abc", tmp_path, settings)
    assert path == tmp_path / "source.mp4"
    assert attempts == [None, {"youtube": {"player_client": ["web_embedded"]}}]
    assert not (tmp_path / "source.webm.part").exists()


async def test_download_with_ytdlp_403_exhausts_attempts(tmp_path, settings, monkeypatch):
    attempts = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            attempts.append(self.options.get("extractor_args"))
            raise RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://www.youtube.com/watch?v=abc", tmp_path, settings)
    assert exc.value.code == "download_failed"
    assert "403" in exc.value.message
    assert len(attempts) == 1 + len(settings.ytdlp_player_client_fallbacks)


async def test_download_with_ytdlp_non_retryable_error_not_retried(tmp_path, settings, monkeypatch):
    attempts = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            attempts.append(self.options.get("extractor_args"))
            raise RuntimeError("ERROR: [youtube] abc: Video unavailable")

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await download_with_ytdlp("https://www.youtube.com/watch?v=abc", tmp_path, settings)
    assert exc.value.code == "download_failed"
    assert len(attempts) == 1


async def test_download_with_ytdlp_passes_cookies(tmp_path, monkeypatch):
    settings = Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "YTDLP_COOKIES_FILE": "/tmp/cookies.txt",
            "YTDLP_COOKIES_FROM_BROWSER": "firefox",
        }
    )
    captured = {}

    class FakeYDL:
        def __init__(self, options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            out = Path(captured["outtmpl"].replace("%(ext)s", "webm"))
            out.write_bytes(b"x" * 10)
            return {"requested_downloads": [{"filepath": str(out)}]}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    path = await download_with_ytdlp("https://www.youtube.com/watch?v=abc", tmp_path, settings)
    assert path == tmp_path / "source.webm"
    assert captured["cookiefile"] == "/tmp/cookies.txt"
    assert captured["cookiesfrombrowser"] == ("firefox",)


# ---- video format listing + selection --------------------------------------------------


def test_build_ydl_options_custom_format_and_template(tmp_path):
    options = build_ydl_options(
        tmp_path,
        max_download_bytes=1000,
        format_selector="137+bestaudio/137",
        filename_template="video.%(ext)s",
        ffmpeg_location="/usr/local/bin/ffmpeg",
    )
    assert options["format"] == "137+bestaudio/137"
    assert options["outtmpl"] == str(tmp_path / "video.%(ext)s")
    assert options["ffmpeg_location"] == "/usr/local/bin/ffmpeg"


def _fake_formats_info():
    return {
        "title": "Test Video",
        "uploader": "Uploader",
        "duration": 123.4,
        "formats": [
            {"format_id": "18", "ext": "mp4", "width": 640, "height": 360, "fps": 30,
             "vcodec": "avc1.42001E", "acodec": "mp4a.40.2", "filesize": 5_000_000},
            {"format_id": "137", "ext": "mp4", "width": 1920, "height": 1080, "fps": 30,
             "vcodec": "avc1.640028", "acodec": "none", "filesize_approx": 50_000_000},
            {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a.40.2",
             "abr": 128, "filesize": 2_000_000},
            {"format_id": "sb0", "ext": "mhtml", "vcodec": "none", "acodec": "none"},
            {"format_id": "137", "ext": "mp4", "height": 1080, "vcodec": "avc1", "acodec": "none"},
            {"ext": "mp4", "vcodec": "avc1"},
        ],
    }


async def test_list_formats_payload(settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            assert download is False
            assert "outtmpl" not in self.options and "format" not in self.options
            return _fake_formats_info()

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    payload = await list_formats("https://www.youtube.com/watch?v=abc", settings)
    assert payload["title"] == "Test Video"
    assert payload["uploader"] == "Uploader"
    assert payload["duration_s"] == pytest.approx(123.4)
    ids = [f["format_id"] for f in payload["formats"]]
    assert ids == ["137", "18", "140"]  # video by height desc, then audio-only
    by_id = {f["format_id"]: f for f in payload["formats"]}
    assert by_id["137"]["needs_merge"] is True and by_id["137"]["audio_only"] is False
    assert "1080p" in by_id["137"]["label"] and "video only" in by_id["137"]["label"]
    assert by_id["18"]["needs_merge"] is False
    assert by_id["140"]["audio_only"] is True
    assert "Audio only" in by_id["140"]["label"] and "128 kbps" in by_id["140"]["label"]


async def test_list_formats_retries_with_fallback_client(settings, monkeypatch):
    calls = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            calls.append(self.options.get("extractor_args"))
            if self.options.get("extractor_args") is None:
                raise RuntimeError("ERROR: [youtube] abc: No video formats found!")
            return _fake_formats_info()

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    payload = await list_formats("https://www.youtube.com/watch?v=abc", settings)
    assert [f["format_id"] for f in payload["formats"]] == ["137", "18", "140"]
    assert len(calls) == 2 and calls[0] is None


async def test_list_formats_error_sanitized(settings, monkeypatch):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            raise RuntimeError("ERROR: [youtube] abc: Video unavailable")

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    with pytest.raises(JobError) as exc:
        await list_formats("https://www.youtube.com/watch?v=abc", settings)
    assert exc.value.code == "download_failed"
    assert "Could not read the available formats" in exc.value.message
    assert "Video unavailable" in exc.value.message


async def test_download_media_custom_selector_and_metadata(tmp_path, settings, monkeypatch):
    captured = {}

    class FakeYDL:
        def __init__(self, options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            out = Path(captured["outtmpl"].replace("%(ext)s", "mp4"))
            out.write_bytes(b"v" * 200)
            return {
                "requested_downloads": [{"filepath": str(out)}],
                "title": "My Video",
                "ext": "mp4",
                "duration": 42.5,
                "width": 1280,
                "height": 720,
                "format_id": "137+140",
            }

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    media = await download_media(
        "https://www.youtube.com/watch?v=abc",
        tmp_path,
        settings,
        format_selector="137+bestaudio/137",
        filename_template="video.%(ext)s",
        prefix="video",
    )
    assert captured["format"] == "137+bestaudio/137"
    assert captured["outtmpl"] == str(tmp_path / "video.%(ext)s")
    assert media.path == tmp_path / "video.mp4"
    assert media.title == "My Video"
    assert media.ext == "mp4"
    assert media.duration_s == pytest.approx(42.5)
    assert media.width == 1280 and media.height == 720
    assert media.format_id == "137+140"


async def test_download_media_passes_configured_ffmpeg_path(tmp_path, monkeypatch):
    custom = Settings.from_env(
        {"APP_ENV": "development", "APP_SECRET": "x", "FFMPEG_BIN": "/opt/custom/bin/ffmpeg"}
    )
    captured = {}

    class FakeYDL:
        def __init__(self, options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=True):
            out = Path(captured["outtmpl"].replace("%(ext)s", "mp4"))
            out.write_bytes(b"x")
            return {"requested_downloads": [{"filepath": str(out)}]}

    _install_fake_ytdlp(monkeypatch, FakeYDL)
    await download_media("https://vimeo.com/1", tmp_path, custom, format_selector="best")
    assert captured["ffmpeg_location"] == "/opt/custom/bin/ffmpeg"
