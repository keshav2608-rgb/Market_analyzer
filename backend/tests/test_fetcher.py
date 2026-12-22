"""Unit tests for SSRF validation, redirects, retry logic, and response size limits."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.ingestion.fetcher import (
    FeedFetchError,
    SafeFeedFetcher,
    UnsafeURLError,
    validate_public_url,
)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1/feed.xml",
        "http://localhost:8080/feed.xml",
        "http://10.0.0.5/internal.xml",
        "http://192.168.1.1/rss",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/hosts",
        "ftp://example.com/feed.xml",
    ],
)
def test_validate_public_url_blocks_ssrf_targets(bad_url: str) -> None:
    with pytest.raises(UnsafeURLError):
        validate_public_url(bad_url, resolve_dns=False)


def test_fetcher_blocks_redirect_to_private_ip() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://public.example.test/rss").mock(
            return_value=httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
        )
        with SafeFeedFetcher(resolve_dns=False, max_retries=0, backoff_base_seconds=0.0) as fetcher:
            with pytest.raises(UnsafeURLError):
                fetcher.fetch(
                    "https://public.example.test/rss",
                    source_id="s1",
                    user_agent="MarketPulseTest/0.1",
                    rate_limit_rps=100.0,
                )


def test_fetcher_retries_503_then_succeeds() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://public.example.test/rss")
        route.side_effect = [
            httpx.Response(503, text="busy"),
            httpx.Response(200, text="<rss/>", headers={"content-type": "application/xml"}),
        ]
        with SafeFeedFetcher(resolve_dns=False, max_retries=2, backoff_base_seconds=0.0) as fetcher:
            res = fetcher.fetch(
                "https://public.example.test/rss",
                source_id="s1",
                user_agent="MarketPulseTest/0.1",
                rate_limit_rps=100.0,
            )
        assert res.status_code == 200
        assert res.body == b"<rss/>"
        assert route.call_count == 2


def test_fetcher_does_not_retry_403() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://public.example.test/blocked").mock(
            return_value=httpx.Response(403, text="forbidden")
        )
        with SafeFeedFetcher(resolve_dns=False, max_retries=3, backoff_base_seconds=0.0) as fetcher:
            with pytest.raises(FeedFetchError) as exc_info:
                fetcher.fetch(
                    "https://public.example.test/blocked",
                    source_id="s1",
                    user_agent="MarketPulseTest/0.1",
                    rate_limit_rps=100.0,
                )
        assert exc_info.value.status_code == 403
        assert route.call_count == 1


def test_fetcher_enforces_max_response_bytes() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://public.example.test/huge").mock(
            return_value=httpx.Response(200, content=b"x" * 2048)
        )
        with SafeFeedFetcher(
            resolve_dns=False, max_retries=0, max_response_bytes=512, backoff_base_seconds=0.0
        ) as fetcher:
            with pytest.raises(FeedFetchError, match="byte safety limit"):
                fetcher.fetch(
                    "https://public.example.test/huge",
                    source_id="s1",
                    user_agent="MarketPulseTest/0.1",
                    rate_limit_rps=100.0,
                )
