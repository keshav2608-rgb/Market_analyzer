"""Safe HTTP feed fetcher with SSRF validation, rate limiting, retries, and size caps."""

from __future__ import annotations

import ipaddress
import socket
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class UnsafeURLError(ValueError):
    """Raised when a URL violates SSRF safety rules."""


class FeedFetchError(RuntimeError):
    """Raised when fetching a feed fails after retries or due to a non-retryable error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class FetchResult:
    """Result of a successful HTTP GET request."""

    final_url: str
    status_code: int
    content_type: str
    body: bytes


def _is_disallowed_ip(ip_text: str) -> bool:
    ip = ipaddress.ip_address(ip_text)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str, *, resolve_dns: bool = True) -> None:
    """Verify URL uses http/https and does not target private/loopback/reserved IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError(f"Disallowed URL scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("URL is missing hostname")
    if host.lower() in {"localhost", "localhost.localdomain"}:
        raise UnsafeURLError(f"Disallowed localhost URL: {host}")

    parsed_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        parsed_ip = ipaddress.ip_address(host)
    except ValueError:
        parsed_ip = None

    if parsed_ip is not None:
        if _is_disallowed_ip(str(parsed_ip)):
            raise UnsafeURLError(f"Disallowed IP target: {host}")
        return

    if not resolve_dns:
        return

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise FeedFetchError(f"DNS resolution failed for {host}: {exc}") from exc

    for info in infos:
        addr = info[4][0]
        if _is_disallowed_ip(addr):
            raise UnsafeURLError(f"Hostname {host} resolved to disallowed IP {addr}")


class SafeFeedFetcher:
    """Performs bounded, rate-limited, SSRF-checked HTTP GET requests for RSS/Atom feeds."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.5,
        max_response_bytes: int = 5 * 1024 * 1024,
        max_redirects: int = 5,
        resolve_dns: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.resolve_dns = resolve_dns
        self._last_request_at: dict[str, float] = {}
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> SafeFeedFetcher:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _wait_rate_limit(self, key: str, rate_limit_rps: float) -> None:
        min_interval = 1.0 / max(rate_limit_rps, 0.05)
        now = time.monotonic()
        last = self._last_request_at.get(key)
        if last is not None:
            elapsed = now - last
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
        self._last_request_at[key] = time.monotonic()

    def _read_bounded(self, url: str, headers: dict[str, str]) -> tuple[int, httpx.Headers, bytes]:
        with self._client.stream("GET", url, headers=headers) as response:
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > self.max_response_bytes:
                    raise FeedFetchError(
                        f"Response exceeded {self.max_response_bytes} byte safety limit for {url}"
                    )
                chunks.append(chunk)
            return response.status_code, response.headers, b"".join(chunks)

    def fetch(
        self,
        url: str,
        *,
        source_id: str,
        user_agent: str,
        rate_limit_rps: float = 0.5,
    ) -> FetchResult:
        """Fetch feed bytes with SSRF validation, manual redirect checks, and retries."""
        headers = {
            "User-Agent": user_agent,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9",
        }

        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            current_url = url
            try:
                for _redirect in range(self.max_redirects + 1):
                    validate_public_url(current_url, resolve_dns=self.resolve_dns)
                    self._wait_rate_limit(source_id, rate_limit_rps)
                    status_code, resp_headers, body = self._read_bounded(current_url, headers)

                    if status_code in {301, 302, 303, 307, 308}:
                        location = resp_headers.get("location")
                        if not location:
                            raise FeedFetchError(
                                f"Redirect {status_code} missing Location from {current_url}",
                                status_code=status_code,
                            )
                        current_url = urljoin(current_url, location)
                        continue

                    if status_code in _RETRYABLE_STATUS_CODES:
                        last_error = f"HTTP {status_code} from {current_url}"
                        break

                    if status_code >= 400:
                        raise FeedFetchError(
                            f"HTTP {status_code} from {current_url}",
                            status_code=status_code,
                        )

                    return FetchResult(
                        final_url=current_url,
                        status_code=status_code,
                        content_type=resp_headers.get("content-type", ""),
                        body=body,
                    )
                else:
                    raise FeedFetchError(f"Exceeded max redirects ({self.max_redirects}) for {url}")

            except UnsafeURLError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < self.max_retries:
                sleep_s = self.backoff_base_seconds * (2**attempt)
                time.sleep(sleep_s)

        raise FeedFetchError(
            f"Failed to fetch {url} after {self.max_retries + 1} attempts: {last_error}"
        )
