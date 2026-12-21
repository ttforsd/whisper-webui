"""SSRF-safe direct media URL fetching.

Defence in depth:
1. URL syntax check (http/https only, no credentials, no control chars).
2. Resolve DNS once and reject if *any* resolved address is not globally
   routable (RFC1918, loopback, link-local, CGNAT, multicast, IPv6 specials,
   IPv4-mapped/6to4/Teredo/NAT64 embedded private addresses).
3. Pin the HTTP connection to the validated IP address literal (the hostname is
   never re-resolved at connect time) while sending the original ``Host`` header
   and TLS SNI/verification hostname — defeats DNS rebinding.
4. Follow redirects manually, re-validating every hop.
5. Stream to disk with a hard byte cap, timeouts, and cancellation checks.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from .errors import JobCancelled, JobError, UrlNotAllowed

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_REDIRECT_CODES = {301, 302, 303, 307, 308}
_CHUNK_SIZE = 65536


@dataclass(frozen=True)
class ParsedUrl:
    url: str
    scheme: str
    host: str
    port: int
    netloc: str
    path: str
    query: str

    @property
    def default_port(self) -> int:
        return 443 if self.scheme == "https" else 80

    @property
    def display_url(self) -> str:
        """URL without query string, safe to show/log."""
        return urlunsplit((self.scheme, self.netloc, self.path, "", ""))


@dataclass(frozen=True)
class ValidatedTarget:
    parsed: ParsedUrl
    ip: str

    @property
    def url(self) -> str:
        return self.parsed.url


@dataclass(frozen=True)
class FetchResult:
    path: Path
    size_bytes: int
    content_type: str | None
    final_url: str
    display_url: str
    filename: str | None


# --------------------------------------------------------------------------- IPs


def is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True only for globally routable unicast addresses."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            return is_public_ip(ip.sixtofour)
        if ip.teredo is not None:
            server, client = ip.teredo
            return is_public_ip(server) and is_public_ip(client)
        if ip in _NAT64:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            return is_public_ip(embedded)
    if not ip.is_global:
        return False
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return True


# ------------------------------------------------------------------------ syntax


def parse_url(url: str) -> ParsedUrl:
    if not isinstance(url, str):
        raise UrlNotAllowed("URL must be a string.")
    value = url.strip()
    if not value:
        raise UrlNotAllowed("URL must not be empty.")
    if len(value) > 4096:
        raise UrlNotAllowed("URL is too long.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise UrlNotAllowed("URL must not contain whitespace or control characters.")
    parts = urlsplit(value)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise UrlNotAllowed("Only http:// and https:// URLs are supported.")
    if not parts.hostname:
        raise UrlNotAllowed("URL needs a host name.")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise UrlNotAllowed("URL must not include credentials.")
    host = parts.hostname.rstrip(".")
    if not host:
        raise UrlNotAllowed("URL needs a host name.")
    try:
        port = parts.port
    except ValueError:
        raise UrlNotAllowed("URL has an invalid port.") from None
    if port is None:
        port = 443 if scheme == "https" else 80
    if not (1 <= port <= 65535):
        raise UrlNotAllowed("URL has an invalid port.")
    return ParsedUrl(
        url=value,
        scheme=scheme,
        host=host,
        port=port,
        netloc=parts.netloc,
        path=parts.path or "/",
        query=parts.query,
    )


# ---------------------------------------------------------------------- resolving


def resolve_host(host: str, port: int) -> list[str]:
    """Resolve host to unique IP strings (sync; run in executor)."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for _family, _type, _proto, _canon, sockaddr in infos:
        ip = str(sockaddr[0]).split("%")[0]
        if ip not in ips:
            ips.append(ip)
    return ips


async def validate_direct_url(url: str) -> ValidatedTarget:
    parsed = parse_url(url)
    try:
        literal = ipaddress.ip_address(parsed.host)
    except ValueError:
        loop = asyncio.get_running_loop()
        candidates = await loop.run_in_executor(None, resolve_host, parsed.host, parsed.port)
    else:
        candidates = [str(literal)]
    if not candidates:
        raise UrlNotAllowed(f"Could not resolve host {parsed.host}.")
    for candidate in candidates:
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            raise UrlNotAllowed(f"Host {parsed.host} resolved to an invalid address.") from None
        if not is_public_ip(address):
            raise UrlNotAllowed(
                f"Host {parsed.host} resolves to a non-public address; only public internet URLs are allowed."
            )
    return ValidatedTarget(parsed=parsed, ip=candidates[0])


def pinned_request_parts(target: ValidatedTarget) -> tuple[str, dict[str, str], dict]:
    """Build (request_url_with_ip, headers, extensions) for a pinned connection."""
    parsed = target.parsed
    ip_host = f"[{target.ip}]" if ":" in target.ip else target.ip
    netloc = ip_host if parsed.port == parsed.default_port else f"{ip_host}:{parsed.port}"
    request_url = urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))
    host_header = parsed.netloc if parsed.netloc else parsed.host
    headers = {"Host": host_header}
    extensions: dict = {}
    if parsed.scheme == "https":
        extensions["sni_hostname"] = parsed.host
    return request_url, headers, extensions


# ------------------------------------------------------------------------- fetch


def _make_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        follow_redirects=False,
        trust_env=False,
        timeout=httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=5.0),
        transport=transport,
    )


async def safe_fetch(
    url: str,
    dest: Path,
    *,
    max_bytes: int,
    timeout_s: float = 900.0,
    max_redirects: int = 5,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FetchResult:
    """Download ``url`` to ``dest`` with SSRF protection and a hard size cap."""
    current = url
    visited: set[str] = set()

    try:
        async with asyncio.timeout(timeout_s):
            async with _make_client(transport) as client:
                for hop in range(max_redirects + 1):
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelled()
                    if current in visited:
                        raise JobError("download_failed", "The URL redirects in a loop.")
                    visited.add(current)

                    target = await validate_direct_url(current)
                    request_url, headers, extensions = pinned_request_parts(target)

                    try:
                        async with client.stream(
                            "GET", request_url, headers=headers, extensions=extensions
                        ) as response:
                            if response.status_code in _REDIRECT_CODES:
                                location = response.headers.get("location")
                                if not location:
                                    raise JobError(
                                        "download_failed", "The server sent a redirect without a location."
                                    )
                                if hop >= max_redirects:
                                    raise JobError("download_failed", "Too many redirects.")
                                current = urljoin(current, location)
                                continue

                            if not (200 <= response.status_code < 300):
                                raise JobError(
                                    "download_failed",
                                    f"The server responded with HTTP {response.status_code}.",
                                )

                            total: int | None = None
                            raw_length = response.headers.get("content-length")
                            if raw_length is not None:
                                try:
                                    total = int(raw_length)
                                except ValueError:
                                    total = None
                            if total is not None and total > max_bytes:
                                raise JobError(
                                    "download_too_large",
                                    f"The file is larger than the {max_bytes // (1024 * 1024)} MB download limit.",
                                )

                            written = 0
                            try:
                                with dest.open("wb") as fh:
                                    async for chunk in response.aiter_bytes(_CHUNK_SIZE):
                                        if cancel_event is not None and cancel_event.is_set():
                                            raise JobCancelled()
                                        if not chunk:
                                            continue
                                        written += len(chunk)
                                        if written > max_bytes:
                                            raise JobError(
                                                "download_too_large",
                                                f"The download exceeded the {max_bytes // (1024 * 1024)} MB limit.",
                                            )
                                        fh.write(chunk)
                                        if on_progress is not None:
                                            on_progress(written, total)
                            except BaseException:
                                dest.unlink(missing_ok=True)
                                raise

                            display = parse_url(current).display_url
                            path_name = Path(parse_url(current).path).name or None
                            return FetchResult(
                                path=dest,
                                size_bytes=written,
                                content_type=response.headers.get("content-type"),
                                final_url=current,
                                display_url=display,
                                filename=path_name,
                            )
                    except (httpx.TimeoutException,) as exc:
                        raise JobError(
                            "download_timeout", "Timed out while downloading the URL."
                        ) from exc
                    except httpx.HTTPError as exc:
                        raise JobError(
                            "download_failed",
                            f"Could not download the URL: {type(exc).__name__}.",
                        ) from exc

                raise JobError("download_failed", "Too many redirects.")
    except TimeoutError:
        dest.unlink(missing_ok=True)
        raise JobError("download_timeout", "Timed out while downloading the URL.") from None
    except JobCancelled:
        dest.unlink(missing_ok=True)
        raise
    except JobError:
        dest.unlink(missing_ok=True)
        raise
