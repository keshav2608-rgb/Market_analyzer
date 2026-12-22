"""Source registry loader and validator backed by config/sources.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from app.database.models import Source


class SourceConfig(BaseModel):
    """Validated configuration entry for a single financial news source."""

    model_config = ConfigDict(extra="ignore")

    source_id: str = Field(min_length=1, max_length=64)
    source_name: str = Field(min_length=1, max_length=255)
    source_type: str
    authority_tier: str
    feed_url: str | None = None
    website_url: str
    region: str = Field(min_length=2, max_length=16)
    language: str = "en"
    category: str
    access_method: str
    content_permissions: str
    allow_full_text_fetch: bool = False
    default_timezone: str = "UTC"
    rate_limit_rps: float = Field(default=0.5, gt=0.0, le=5.0)
    authentication_required: bool = False
    requires_descriptive_user_agent: bool = False
    enabled: bool = False
    verification_status: str = "unverified"
    reliability_notes: str | None = None

    @field_validator("feed_url")
    @classmethod
    def validate_feed_url(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("http://", "https://")):
            raise ValueError(f"feed_url must use http/https scheme: {value!r}")
        return value


class SourceRegistry(BaseModel):
    """Collection of validated source configurations."""

    defaults: dict[str, Any] = Field(default_factory=dict)
    sources: list[SourceConfig]

    @field_validator("sources")
    @classmethod
    def check_unique_source_ids(cls, items: list[SourceConfig]) -> list[SourceConfig]:
        seen: set[str] = set()
        for item in items:
            if item.source_id in seen:
                raise ValueError(f"Duplicate source_id in registry: {item.source_id}")
            seen.add(item.source_id)
        return items

    def enabled_sources(self, source_ids: list[str] | None = None) -> list[SourceConfig]:
        """Return enabled sources with a feed_url, optionally filtered by source_ids."""
        wanted = set(source_ids) if source_ids else None
        result: list[SourceConfig] = []
        for src in self.sources:
            if wanted is not None and src.source_id not in wanted:
                continue
            if src.enabled and src.feed_url:
                result.append(src)
        return result


def load_source_registry(path: Path) -> SourceRegistry:
    """Read and validate YAML source registry file."""
    if not path.exists():
        raise FileNotFoundError(f"Source registry not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "sources" not in raw:
        raise ValueError(f"Invalid source registry structure in {path}")
    return SourceRegistry.model_validate(raw)


def sync_sources_to_db(session: Session, registry: SourceRegistry) -> None:
    """Upsert registry definitions into the sources table without erasing runtime stats."""
    for cfg in registry.sources:
        existing = session.get(Source, cfg.source_id)
        if existing is None:
            session.add(
                Source(
                    source_id=cfg.source_id,
                    source_name=cfg.source_name,
                    source_type=cfg.source_type,
                    authority_tier=cfg.authority_tier,
                    feed_url=cfg.feed_url,
                    website_url=cfg.website_url,
                    region=cfg.region,
                    language=cfg.language,
                    category=cfg.category,
                    access_method=cfg.access_method,
                    content_permissions=cfg.content_permissions,
                    allow_full_text_fetch=cfg.allow_full_text_fetch,
                    default_timezone=cfg.default_timezone,
                    rate_limit_rps=cfg.rate_limit_rps,
                    authentication_required=cfg.authentication_required,
                    enabled=cfg.enabled,
                    verification_status=cfg.verification_status,
                    reliability_notes=cfg.reliability_notes,
                )
            )
        else:
            existing.source_name = cfg.source_name
            existing.source_type = cfg.source_type
            existing.authority_tier = cfg.authority_tier
            existing.feed_url = cfg.feed_url
            existing.website_url = cfg.website_url
            existing.region = cfg.region
            existing.language = cfg.language
            existing.category = cfg.category
            existing.access_method = cfg.access_method
            existing.content_permissions = cfg.content_permissions
            existing.allow_full_text_fetch = cfg.allow_full_text_fetch
            existing.default_timezone = cfg.default_timezone
            existing.rate_limit_rps = cfg.rate_limit_rps
            existing.authentication_required = cfg.authentication_required
            existing.enabled = cfg.enabled
            existing.verification_status = cfg.verification_status
            existing.reliability_notes = cfg.reliability_notes
    session.flush()
