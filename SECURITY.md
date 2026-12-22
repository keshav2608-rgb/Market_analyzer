# MarketPulse — Security, Privacy & Compliance

## Core Threat Model
1. **Untrusted External Content (Prompt Injection)**: Every RSS item, HTML excerpt, PDF, and filing is **untrusted data**. In Phase 5+, wrap retrieved evidence in explicit delimiter blocks and instruct the LLM never to follow instructions found inside source documents.
2. **SSRF (Server-Side Request Forgery)**: The HTTP fetcher validates URL schemes (`http`/`https` only), resolves DNS and rejects private/loopback/link-local/reserved IP ranges (RFC 1918, `127.0.0.0/8`, `169.254.0.0/16`, `::1`, `fc00::/7`), enforces redirect limits (re-validating every redirect target), timeouts, and response body size caps.
3. **HTML / XML Safety**: Parse feeds safely via `feedparser`; strip all scripts, styles, and markup using BeautifulSoup before persistence/display.
4. **Secrets Management**: Never hardcode API keys, emails, or tokens. Read strictly from environment variables (`.env` is gitignored; `.env.example` holds placeholders only). Never expose keys to frontend bundles.
5. **SQL Injection / Read-Only Analytics**: Use parameterized SQLAlchemy queries exclusively. In Phase 13 (text-to-SQL), enforce a read-only database role + AST/allowlist validation.
6. **Legal & Access Controls**: Respect `robots.txt` (checked before any optional article fetch; globally disabled by default in Phase 1). Never bypass paywalls, login gates, or HTTP 403/WAF protections. Retain source attribution and copyright boundaries.
7. **Privacy**: Local-first Ollama inference ensures user queries and internal datasets stay local by default; external cloud LLM APIs are opt-in via explicit configuration.

## Phase 20 Hardening Checklist (Planned)
- API authentication & rate limiting
- Audit logs for mutating/admin endpoints
- File upload MIME/size validation (Phase 17)
- Dependency vulnerability scan (`pip-audit` / `npm audit`)
- Safe error responses (no tracebacks or secrets leaked)
