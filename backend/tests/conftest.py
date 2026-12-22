"""Isolated synthetic RSS/XML fixtures for automated tests ONLY.

NEVER load these into production databases, digests, or dashboards.
"""

from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.ingestion.registry import SourceConfig, SourceRegistry


def make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'test_marketpulse.db').as_posix()}",
        http_user_agent="MarketPulseTest/0.1",
        sec_user_agent="MarketPulseTest/0.1 (test@example.invalid)",
        max_retries=2,
        backoff_base_seconds=0.0,
        near_dup_jaccard_threshold=0.80,
    )


def make_test_registry() -> SourceRegistry:
    return SourceRegistry(
        sources=[
            SourceConfig(
                source_id="test_primary",
                source_name="Synthetic Test Regulator",
                source_type="official_regulator",
                authority_tier="primary",
                feed_url="https://regulator.example.test/feed.xml",
                website_url="https://regulator.example.test/",
                region="IN",
                category="monetary_policy",
                access_method="rss",
                content_permissions="rss_metadata_and_excerpt",
                default_timezone="Asia/Kolkata",
                rate_limit_rps=5.0,
                enabled=True,
                verification_status="test_fixture",
            ),
            SourceConfig(
                source_id="test_media",
                source_name="Synthetic Test Publisher",
                source_type="financial_media",
                authority_tier="secondary_reporting",
                feed_url="https://publisher.example.test/rss.xml",
                website_url="https://publisher.example.test/",
                region="US",
                category="markets_general",
                access_method="rss",
                content_permissions="rss_metadata_and_excerpt",
                default_timezone="UTC",
                rate_limit_rps=5.0,
                enabled=True,
                verification_status="test_fixture",
            ),
            SourceConfig(
                source_id="test_disabled",
                source_name="Disabled Test Source",
                source_type="financial_media",
                authority_tier="secondary_reporting",
                feed_url="https://disabled.example.test/rss.xml",
                website_url="https://disabled.example.test/",
                region="US",
                category="markets_general",
                access_method="rss",
                content_permissions="restricted",
                enabled=False,
                verification_status="disabled_test",
            ),
        ]
    )


SAMPLE_RSS_PRIMARY = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Synthetic Test Regulator</title>
    <link>https://regulator.example.test/</link>
    <item>
      <title>Test Central Bank Holds Policy Repo Rate Steady in December Review</title>
      <link>https://regulator.example.test/release/101?utm_source=rss&amp;fbclid=abc</link>
      <guid>reg-101</guid>
      <pubDate>Tue, 22 Dec 2026 19:10:00</pubDate>
      <description>&lt;p&gt;Synthetic excerpt &lt;script&gt;alert(1)&lt;/script&gt;
      for unit test verification only.&lt;/p&gt;</description>
    </item>
    <item>
      <title>Test Regulator Issues Updated Disclosure Circular for Listed Entities</title>
      <link>https://regulator.example.test/release/102</link>
      <guid>reg-102</guid>
      <pubDate>22 Dec, 2026 +0530</pubDate>
      <description>Date-only timestamp test fixture.</description>
    </item>
  </channel>
</rss>
"""

SAMPLE_RSS_PRIMARY_UPDATED = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Synthetic Test Regulator</title>
    <link>https://regulator.example.test/</link>
    <item>
      <title>Test Central Bank Holds Policy Repo Rate Steady in December Review</title>
      <link>https://regulator.example.test/release/101</link>
      <guid>reg-101</guid>
      <pubDate>Tue, 22 Dec 2026 19:10:00</pubDate>
      <description>Revised excerpt text verifying article_versions snapshot recording.</description>
    </item>
  </channel>
</rss>
"""

SAMPLE_RSS_MEDIA_WITH_DUPS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Synthetic Test Publisher</title>
    <link>https://publisher.example.test/</link>
    <item>
      <title>Test Central Bank Holds Policy Repo Rate Steady in December Review!</title>
      <link>https://publisher.example.test/copy/101</link>
      <pubDate>Tue, 22 Dec 2026 14:00:00 GMT</pubDate>
      <description>Different URL and punctuated headline for near-dup test.</description>
    </item>
    <item>
      <title>Global Semiconductor Demand Outlook Remains Resilient According to Survey</title>
      <link>https://publisher.example.test/articles/201?ref=home&amp;gclid=xyz</link>
      <pubDate>Tue, 22 Dec 2026 15:30:00 GMT</pubDate>
      <description></description>
    </item>
    <item>
      <title>Malformed Scheme Item Should Be Skipped</title>
      <link>javascript:alert(1)</link>
      <description>Unsafe scheme test.</description>
    </item>
  </channel>
</rss>
"""
