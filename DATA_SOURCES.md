# MarketPulse — Authentic Financial News Sources

All verification results below come from **live, read-only HTTP GET checks executed on `2026-12-23`** using a descriptive research `User-Agent` header. No RSS URLs were invented. No paywalls or HTTP 403 blocks were bypassed.

## Summary
- **Candidate sources probed**: 25 feeds across 17 publishers/regulators
- **Verified live (HTTP 200 valid XML) & ENABLED**: **16 feeds** (5 primary regulatory + 11 secondary financial media)
- **Disabled (404 / 403 / 410 / DNS / paywalled / pending verification)**: **12 registry entries**

---

## 1. Enabled & Verified Sources (`config/sources.yaml`)

| Source ID | Publisher | Tier | Region | HTTP Status | Sample Items | PubDate Observation | Sample Excerpt Len | `robots.txt` Check | Permission Policy |
|---|---|---|---|---|---:|---|---:|---|---|
| `fed_press_all` | Federal Reserve | Primary | US | 200 XML | 20 | RFC-2822 GMT | ~230 chars | 404 | RSS metadata + excerpt |
| `fed_monetary` | Federal Reserve | Primary | US | 200 XML | — | RFC-2822 GMT | — | 404 | RSS metadata + excerpt |
| `sec_press` | U.S. SEC | Primary | US | 200 XML | 25 | RFC-2822 `-0500` | ~253 chars | 200 (`Allow` rules) | RSS metadata + excerpt; descriptive `User-Agent` required |
| `rbi_press` | Reserve Bank of India | Primary | IN | 200 XML | 10 | **No TZ** (`19:10:00`) → assume `Asia/Kolkata` | **~1532 chars** | **418** (keep RSS-only) | RSS metadata + excerpt |
| `sebi_rss` | SEBI | Primary | IN | 200 XML | 30 | **Date-only** (`22 Dec, 2026 +0530`) | ~193 chars | 200 (`Disallow: /js`) | RSS metadata + excerpt |
| `cnbc_top` | CNBC | Secondary | US | 200 XML | 30 | RFC-2822 GMT | ~152 chars | 200 (sitemaps) | RSS metadata + excerpt only |
| `cnbc_business` | CNBC | Secondary | US | 200 XML | — | RFC-2822 GMT | — | 200 | RSS metadata + excerpt only |
| `cnbc_earnings` | CNBC | Secondary | US | 200 XML | — | RFC-2822 GMT | — | 200 | RSS metadata + excerpt only |
| `cnbc_economy` | CNBC | Secondary | US | 200 XML | — | RFC-2822 GMT | — | 200 | RSS metadata + excerpt only |
| `marketwatch_top` | MarketWatch (Dow Jones) | Secondary | US | 200 XML | 10 | RFC-2822 GMT | ~85 chars | **200 `Disallow: /` for `*`** | **STRICT RSS-only — NEVER crawl article pages** |
| `et_top` | The Economic Times | Secondary | IN | 200 XML | — | RFC-2822 `+0530` | — | 200 | RSS metadata + excerpt only |
| `et_markets` | The Economic Times | Secondary | IN | 200 XML | 50 | RFC-2822 `+0530` | ~280 chars | 200 | RSS metadata + excerpt only |
| `mint_news` | Mint (Livemint) | Secondary | IN | 200 XML | — | RFC-2822 `+0530` | — | 200 | RSS metadata + excerpt only |
| `mint_companies` | Mint (Livemint) | Secondary | IN | 200 XML | — | RFC-2822 `+0530` | — | 200 | RSS metadata + excerpt only |
| `mint_markets` | Mint (Livemint) | Secondary | IN | 200 XML | 35 | RFC-2822 `+0530` | ~223 chars | 200 | RSS metadata + excerpt only |
| `hindubl_markets` | The Hindu BusinessLine | Secondary | IN | 200 XML | 60 | RFC-2822 `+0530` | ~115 chars | 200 | RSS metadata + excerpt only |

> `marketwatch_legacy` (`http://feeds.marketwatch.com/marketwatch/topstories`) redirects to `https://feeds.content.dowjones.io/public/rss/mw_topstories`. We store the canonical Dow Jones HTTPS endpoint directly.

---

## 2. Disabled / Unavailable / Restricted Sources

| Source | Status (2026-12-23) | Reason Disabled | Action Allowed |
|---|---|---|---|
| Yahoo Finance (`rssindex`) | HTTP 404 Not Found | Endpoint deprecated/moved | Re-verify alternative official feed later |
| Business Standard (`top`, `markets`) | HTTP 403 Forbidden | WAF / bot protection | Do NOT bypass |
| Moneycontrol (`latest`, `market`) | HTTP 403 Forbidden | WAF / bot protection | Do NOT bypass |
| PIB India (`RssMain.aspx?ModId=18...`) | HTTP 403 Forbidden | Blocked automated GET | Manual browser check of official RSS directory |
| Financial Express (`/feed/`) | HTTP 410 Gone | Endpoint removed | Re-verify section RSS URLs manually |
| Associated Press (`feeds.apnews.com`) | DNS failure | Commercial wire service | Commercial licensing required |
| Reuters | No open public RSS | Legacy feeds retired | Commercial API license required |
| Bloomberg | Paywalled | Enterprise/subscription | Do NOT scrape or bypass |
| Financial Times | Paywalled | myFT requires subscription | Commercial license required |
| Wall Street Journal | Paywalled | Dow Jones subscription | Commercial license required |
| NSE India | Pending verification | Anti-bot & strict data licensing | Verify official RSS manually; never scrape |
| BSE India | Pending verification | Exact XML URLs not yet probed | Verify official RSS manually; non-commercial terms apply |

---

## 3. Content Storage & Attribution Rules
1. **Default Phase 1 rule**: `allow_full_text_fetch: false` globally. We store headline, original URL, publication metadata, and the publisher's own RSS excerpt (`content_status='rss_excerpt_only'`).
2. **Primary vs. secondary distinction**: Official regulator releases (`authority_tier='primary'`) are always distinguished from journalistic reporting (`authority_tier='secondary_reporting'`).
3. **Attribution**: Every article displayed in API, digest, or UI retains publisher name, original article URL, and timestamp precision indicator.
4. **Re-verification**: Source health is recorded automatically on every ingestion run (`last_successful_fetch`, `last_failed_fetch`, `last_error`).
