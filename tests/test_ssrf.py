import asyncio
import ipaddress

import httpx
import pytest

from app import ssrf
from app.errors import JobCancelled, JobError, UrlNotAllowed
from app.ssrf import (
    ValidatedTarget,
    is_public_ip,
    parse_url,
    pinned_request_parts,
    safe_fetch,
    validate_direct_url,
)


@pytest.mark.parametrize(
    "ip",
    [
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "127.0.0.1",
        "169.254.169.254",
        "0.0.0.0",
        "100.64.0.1",
        "224.0.0.1",
        "198.18.0.1",
        "192.0.2.1",
        "::1",
        "::",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:192.168.0.1",
        "2002:7f00:1::",  # 6to4 embedding 127.0.0.1
        "64:ff9b::7f00:1",  # NAT64 embedding 127.0.0.1
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",  # Teredo, embedded docs/net address
        "ff02::1",
    ],
)
def test_is_public_ip_blocks_non_public(ip):
    assert is_public_ip(ipaddress.ip_address(ip)) is False


@pytest.mark.parametrize(
    "ip",
    ["8.8.8.8", "93.184.216.34", "1.1.1.1", "2606:4700:4700::1111", "::ffff:8.8.8.8"],
)
def test_is_public_ip_allows_public(ip):
    assert is_public_ip(ipaddress.ip_address(ip)) is True


# ---- URL syntax ---------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/a.mp3",
        "https://example.com/path/a.mp4?x=1",
        "http://example.com:8000/file",
        "http://[2606:4700:4700::1111]/file",
        "https://example.com.",
    ],
)
def test_parse_url_accepts(url):
    parsed = parse_url(url)
    assert parsed.scheme in {"http", "https"}
    assert parsed.port > 0


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "ftp://example.com/a",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "gopher://example.com",
        "http://",
        "http:///nohost",
        "http://user:pass@example.com/a",
        "http://user@example.com/a",
        "http://example.com/a b",
        "http://example.com/\nfoo",
        "http://example.com:99999/a",
        "https://example.com/" + "a" * 5000,
        "example.com/file",
        12345,
        None,
    ],
)
def test_parse_url_rejects(url):
    with pytest.raises(UrlNotAllowed):
        parse_url(url)


def test_display_url_strips_query():
    parsed = parse_url("https://example.com/a.mp3?token=secret&x=1")
    assert parsed.display_url == "https://example.com/a.mp3"


# ---- validation ----------------------------------------------------------------


async def test_validate_direct_url_resolves_public(monkeypatch):
    monkeypatch.setattr(ssrf, "resolve_host", lambda host, port: ["93.184.216.34"])
    target = await validate_direct_url("http://example.com/a.mp3?x=1")
    assert isinstance(target, ValidatedTarget)
    assert target.ip == "93.184.216.34"
    assert target.parsed.port == 80
    assert target.parsed.host == "example.com"


async def test_validate_direct_url_rejects_private_resolution(monkeypatch):
    monkeypatch.setattr(ssrf, "resolve_host", lambda host, port: ["192.168.1.10"])
    with pytest.raises(UrlNotAllowed):
        await validate_direct_url("http://internal.example/a.mp3")


async def test_validate_direct_url_rejects_mixed_resolution(monkeypatch):
    monkeypatch.setattr(ssrf, "resolve_host", lambda host, port: ["93.184.216.34", "10.0.0.1"])
    with pytest.raises(UrlNotAllowed):
        await validate_direct_url("http://mixed.example/a.mp3")


async def test_validate_direct_url_rejects_empty_resolution(monkeypatch):
    monkeypatch.setattr(ssrf, "resolve_host", lambda host, port: [])
    with pytest.raises(UrlNotAllowed):
        await validate_direct_url("http://nope.example/a.mp3")


async def test_validate_direct_url_ip_literals_skip_dns(monkeypatch):
    def boom(host, port):
        raise AssertionError("should not resolve")

    monkeypatch.setattr(ssrf, "resolve_host", boom)
    with pytest.raises(UrlNotAllowed):
        await validate_direct_url("http://127.0.0.1/x")
    with pytest.raises(UrlNotAllowed):
        await validate_direct_url("http://169.254.169.254/latest/meta-data/")
    target = await validate_direct_url("http://8.8.8.8/x")
    assert target.ip == "8.8.8.8"
    target6 = await validate_direct_url("http://[2606:4700:4700::1111]/x")
    assert target6.ip == "2606:4700:4700::1111"


# ---- pinned request parts ------------------------------------------------------


def test_pinned_request_parts_http():
    target = ValidatedTarget(parsed=parse_url("http://example.com/media.mp3"), ip="93.184.216.34")
    url, headers, extensions = pinned_request_parts(target)
    assert url == "http://93.184.216.34/media.mp3"
    assert headers == {"Host": "example.com"}
    assert extensions == {}


def test_pinned_request_parts_https_with_port_and_query():
    target = ValidatedTarget(
        parsed=parse_url("https://Example.com:8443/v1/a.mp3?token=t"), ip="93.184.216.34"
    )
    url, headers, extensions = pinned_request_parts(target)
    assert url == "https://93.184.216.34:8443/v1/a.mp3?token=t"
    assert headers["Host"].lower() == "example.com:8443"
    assert extensions == {"sni_hostname": "example.com"}


def test_pinned_request_parts_ipv6():
    target = ValidatedTarget(
        parsed=parse_url("https://example.com/a.mp3"), ip="2606:4700:4700::1111"
    )
    url, headers, extensions = pinned_request_parts(target)
    assert url == "https://[2606:4700:4700::1111]/a.mp3"
    assert headers == {"Host": "example.com"}
    assert extensions["sni_hostname"] == "example.com"


# ---- safe_fetch ----------------------------------------------------------------


def patch_validate(monkeypatch, ip_map):
    async def fake_validate(url):
        parsed = parse_url(url)
        if parsed.host not in ip_map:
            raise UrlNotAllowed(f"Host {parsed.host} is not allowed.")
        return ValidatedTarget(parsed=parsed, ip=ip_map[parsed.host])

    monkeypatch.setattr(ssrf, "validate_direct_url", fake_validate)


async def test_safe_fetch_success(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["host"] = request.headers.get("host")
        return httpx.Response(
            200,
            content=b"hello world",
            headers={"content-type": "audio/mpeg", "content-length": "11"},
        )

    dest = tmp_path / "source.bin"
    progress = []
    result = await safe_fetch(
        "http://example.com/media.mp3?token=secret",
        dest,
        max_bytes=1000,
        on_progress=lambda written, total: progress.append((written, total)),
        transport=httpx.MockTransport(handler),
    )
    assert seen == {"url": "http://93.184.216.34/media.mp3?token=secret", "host": "example.com"}
    assert result.size_bytes == 11
    assert dest.read_bytes() == b"hello world"
    assert result.content_type == "audio/mpeg"
    assert result.filename == "media.mp3"
    assert "token=secret" not in result.display_url
    assert progress[-1] == (11, 11)


async def test_safe_fetch_https_sni_extension(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["sni"] = request.extensions.get("sni_hostname")
        seen["host"] = request.headers.get("host")
        return httpx.Response(200, content=b"ok")

    await safe_fetch(
        "https://example.com/a.mp3",
        tmp_path / "a.bin",
        max_bytes=100,
        transport=httpx.MockTransport(handler),
    )
    assert seen == {"sni": "example.com", "host": "example.com"}


async def test_safe_fetch_follows_redirect_with_revalidation(tmp_path, monkeypatch):
    patch_validate(
        monkeypatch,
        {"example.com": "93.184.216.34", "cdn.example.org": "93.184.216.35"},
    )
    requests = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append((str(request.url), request.headers.get("host")))
        if request.headers.get("host") == "example.com":
            return httpx.Response(302, headers={"location": "https://cdn.example.org/final.mp3"})
        return httpx.Response(200, content=b"payload")

    dest = tmp_path / "out.bin"
    result = await safe_fetch(
        "http://example.com/start",
        dest,
        max_bytes=100,
        transport=httpx.MockTransport(handler),
    )
    assert requests == [
        ("http://93.184.216.34/start", "example.com"),
        ("https://93.184.216.35/final.mp3", "cdn.example.org"),
    ]
    assert dest.read_bytes() == b"payload"
    assert result.final_url == "https://cdn.example.org/final.mp3"
    assert result.display_url == "https://cdn.example.org/final.mp3"


async def test_safe_fetch_redirect_to_private_is_blocked(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://internal.example/admin"})

    dest = tmp_path / "out.bin"
    with pytest.raises(UrlNotAllowed):
        await safe_fetch(
            "http://example.com/start",
            dest,
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert not dest.exists()


async def test_safe_fetch_detects_redirect_loop(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://example.com/loop"})

    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/loop",
            tmp_path / "out.bin",
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_failed"


async def test_safe_fetch_too_many_redirects(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})
    counter = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        return httpx.Response(302, headers={"location": f"http://example.com/r{counter['n']}"})

    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/r0",
            tmp_path / "out.bin",
            max_bytes=100,
            max_redirects=2,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_failed"
    assert "redirect" in exc.value.message.lower()


async def test_safe_fetch_http_error_status(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, content=b"not found")

    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/x",
            tmp_path / "out.bin",
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_failed"
    assert "404" in exc.value.message


async def test_safe_fetch_rejects_content_length_over_cap(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 50, headers={"content-length": "500"})

    dest = tmp_path / "out.bin"
    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/x",
            dest,
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_too_large"
    assert not dest.exists()


async def test_safe_fetch_enforces_streaming_cap(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"y" * 500)

    dest = tmp_path / "out.bin"
    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/x",
            dest,
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_too_large"
    assert not dest.exists()


async def test_safe_fetch_connect_error(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/x",
            tmp_path / "out.bin",
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_failed"


async def test_safe_fetch_read_timeout(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})

    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(JobError) as exc:
        await safe_fetch(
            "http://example.com/x",
            tmp_path / "out.bin",
            max_bytes=100,
            transport=httpx.MockTransport(handler),
        )
    assert exc.value.code == "download_timeout"


async def test_safe_fetch_cancel_before_start(tmp_path, monkeypatch):
    patch_validate(monkeypatch, {"example.com": "93.184.216.34"})
    cancel = asyncio.Event()
    cancel.set()

    async def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("should not be called")

    dest = tmp_path / "out.bin"
    with pytest.raises(JobCancelled):
        await safe_fetch(
            "http://example.com/x",
            dest,
            max_bytes=100,
            cancel_event=cancel,
            transport=httpx.MockTransport(handler),
        )
    assert not dest.exists()
