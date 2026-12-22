"""RSS/Atom XML parser with resilient, provenance-preserving timestamp parsing."""

from __future__ import annotations

import email.utils
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import feedparser
from dateutil import parser as dateutil_parser

_TIME_OF_DAY_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_DATE_ONLY_TZ_RE = re.compile(
    r"^(?P<date>\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4})\s+(?P<tz>[+-]\d{2}:?\d{2})$"
)


@dataclass(frozen=True)
class ParsedTimestamp:
    """Timestamp parsed without losing original string, timezone source, or precision."""

    published_at_utc: datetime | None
    published_at_raw: str | None
    published_timezone: str | None
    timestamp_tz_source: str  # feed_explicit | source_default | missing
    timestamp_precision: str  # datetime | date_only | missing


@dataclass(frozen=True)
class RawFeedItem:
    """Unnormalized entry extracted from an RSS/Atom feed."""

    title: str
    url: str
    summary: str
    author: str | None
    external_guid: str | None
    timestamp: ParsedTimestamp


def _resolve_zone(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def parse_timestamp(raw_value: str | None, default_timezone: str = "UTC") -> ParsedTimestamp:
    """Parse RFC-2822, ISO-8601, naive-with-source-TZ, and date-only publisher strings."""
    if not raw_value or not raw_value.strip():
        return ParsedTimestamp(
            published_at_utc=None,
            published_at_raw=None,
            published_timezone=None,
            timestamp_tz_source="missing",
            timestamp_precision="missing",
        )

    cleaned = raw_value.strip()
    precision = "datetime" if _TIME_OF_DAY_RE.search(cleaned) else "date_only"

    dt: datetime | None = None
    try:
        dt = email.utils.parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError):
        dt = None

    if dt is None:
        match = _DATE_ONLY_TZ_RE.match(cleaned)
        if match:
            tz_raw = match.group("tz").replace(":", "")
            normalized = f"{match.group('date').replace(',', '')} 00:00:00 {tz_raw}"
            try:
                dt = datetime.strptime(normalized, "%d %b %Y %H:%M:%S %z")
            except ValueError:
                try:
                    dt = datetime.strptime(normalized, "%d %B %Y %H:%M:%S %z")
                except ValueError:
                    dt = None

    if dt is None:
        try:
            dt = dateutil_parser.parse(cleaned)
        except (TypeError, ValueError, OverflowError):
            return ParsedTimestamp(
                published_at_utc=None,
                published_at_raw=cleaned,
                published_timezone=None,
                timestamp_tz_source="missing",
                timestamp_precision="missing",
            )

    if dt.tzinfo is not None:
        tz_label = dt.tzname() or str(dt.tzinfo)
        tz_source = "feed_explicit"
        dt_utc = dt.astimezone(UTC)
    else:
        zone = _resolve_zone(default_timezone)
        tz_label = default_timezone
        tz_source = "source_default"
        dt_utc = dt.replace(tzinfo=zone).astimezone(UTC)

    return ParsedTimestamp(
        published_at_utc=dt_utc,
        published_at_raw=cleaned,
        published_timezone=tz_label,
        timestamp_tz_source=tz_source,
        timestamp_precision=precision,
    )


def parse_feed(raw_bytes: bytes, *, default_timezone: str = "UTC") -> list[RawFeedItem]:
    """Parse RSS/Atom bytes into RawFeedItem records; raise ValueError on malformed XML."""
    parsed = feedparser.parse(raw_bytes)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"Malformed feed with no entries: {parsed.bozo_exception}")

    items: list[RawFeedItem] = []
    for entry in parsed.entries:
        title = str(entry.get("title") or "").strip()
        url = str(entry.get("link") or "").strip()
        if not title and not url:
            continue

        # Prefer description/summary; fall back to content[0].value if provided in feed XML.
        summary = str(entry.get("summary") or entry.get("description") or "").strip()
        if not summary:
            content_list = entry.get("content")
            if isinstance(content_list, list) and content_list:
                summary = str(content_list[0].get("value") or "").strip()

        author_raw = entry.get("author")
        author = str(author_raw).strip() if author_raw else None
        guid_raw = entry.get("id") or entry.get("guid")
        external_guid = str(guid_raw).strip() if guid_raw else None

        raw_date = entry.get("published") or entry.get("updated") or None
        raw_date_str = str(raw_date).strip() if raw_date else None
        ts = parse_timestamp(raw_date_str, default_timezone=default_timezone)

        items.append(
            RawFeedItem(
                title=title,
                url=url,
                summary=summary,
                author=author,
                external_guid=external_guid,
                timestamp=ts,
            )
        )
    return items
