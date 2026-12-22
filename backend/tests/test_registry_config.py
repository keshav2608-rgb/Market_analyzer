"""Smoke test ensuring real config/sources.yaml validates cleanly."""

from __future__ import annotations

from app.core.config import PROJECT_ROOT
from app.ingestion.registry import load_source_registry


def test_production_sources_yaml_is_valid() -> None:
    registry = load_source_registry(PROJECT_ROOT / "config" / "sources.yaml")
    assert len(registry.sources) == 28
    enabled = registry.enabled_sources()
    assert len(enabled) == 16
    assert all(src.allow_full_text_fetch is False for src in registry.sources)
    assert all(src.feed_url and src.feed_url.startswith("https://") for src in enabled)
