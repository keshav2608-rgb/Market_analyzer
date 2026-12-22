"""Unit tests for HTML stripping, URL canonicalization, timestamp parsing, and dedup."""

from __future__ import annotations

from datetime import UTC

import pytest

from app.ingestion.parser import parse_feed, parse_timestamp
from app.preprocessing.cleaner import canonicalize_url, normalize_title, strip_html
from app.preprocessing.dedup import compute_content_hash, find_near_duplicate_title


def test_strip_html_removes_scripts_and_tags() -> None:
    raw = "<p>Hello <b>Market</b><script>evil()</script> &amp; World!</p>"
    assert strip_html(raw) == "Hello Market & World!"


def test_canonicalize_url_strips_tracking_and_fragment() -> None:
    url = "HTTPS://Example.COM:443/markets/news/?utm_source=x&b=2&fbclid=123&a=1#top"
    assert canonicalize_url(url) == "https://example.com/markets/news?a=1&b=2"


def test_canonicalize_url_rejects_non_http_schemes() -> None:
    with pytest.raises(ValueError):
        canonicalize_url("javascript:alert(1)")
    with pytest.raises(ValueError):
        canonicalize_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        canonicalize_url("")


def test_parse_timestamp_rfc2822_explicit_tz() -> None:
    ts = parse_timestamp("Tue, 22 Dec 2026 18:25:04 GMT", default_timezone="Asia/Kolkata")
    assert ts.published_at_utc is not None
    assert ts.published_at_utc.tzinfo == UTC
    assert ts.published_at_utc.hour == 18
    assert ts.timestamp_tz_source == "feed_explicit"
    assert ts.timestamp_precision == "datetime"


def test_parse_timestamp_naive_uses_source_default_tz() -> None:
    # 19:10 IST == 13:40 UTC
    ts = parse_timestamp("Tue, 22 Dec 2026 19:10:00", default_timezone="Asia/Kolkata")
    assert ts.published_at_utc is not None
    assert (ts.published_at_utc.hour, ts.published_at_utc.minute) == (13, 40)
    assert ts.timestamp_tz_source == "source_default"
    assert ts.published_timezone == "Asia/Kolkata"
    assert ts.timestamp_precision == "datetime"


def test_parse_timestamp_date_only_sebi_format() -> None:
    ts = parse_timestamp("22 Dec, 2026 +0530", default_timezone="Asia/Kolkata")
    assert ts.published_at_utc is not None
    assert ts.timestamp_precision == "date_only"
    assert ts.timestamp_tz_source == "feed_explicit"


def test_parse_timestamp_missing_never_invents_now() -> None:
    ts = parse_timestamp(None)
    assert ts.published_at_utc is None
    assert ts.timestamp_tz_source == "missing"
    assert ts.timestamp_precision == "missing"

    bad = parse_timestamp("not-a-date")
    assert bad.published_at_utc is None
    assert bad.published_at_raw == "not-a-date"


def test_parse_feed_raises_on_malformed_xml() -> None:
    with pytest.raises(ValueError):
        parse_feed(b"<rss><unclosed")


def test_content_hash_and_near_dup_detection() -> None:
    h1 = compute_content_hash("Headline A", "Body text")
    h2 = compute_content_hash("Headline A", "Body text")
    h3 = compute_content_hash("Headline A", "Body changed")
    assert h1 == h2 and h1 != h3

    candidates = [
        ("id-1", normalize_title("Central Bank Holds Policy Repo Rate Steady in December")),
        ("id-2", normalize_title("Q3 Earnings Results")),
    ]
    match = find_near_duplicate_title(
        normalize_title("Central Bank Holds Policy Repo Rate Steady in December Review"),
        candidates,
        threshold=0.80,
    )
    assert match is not None and match[0] == "id-1"

    # Short generic titles must NOT collide
    assert (
        find_near_duplicate_title(
            normalize_title("Q3 Earnings Results"), candidates, threshold=0.80
        )
        is None
    )
