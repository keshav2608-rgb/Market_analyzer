"""Verified company, ticker, sector & regulator registry loader."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.models import Company, CompanyAlias, Sector, Ticker


class SectorSpec(BaseModel):
    sector_id: str
    sector_name: str


class TickerSpec(BaseModel):
    exchange: str
    symbol: str
    is_primary: bool = True


class AliasSpec(BaseModel):
    alias: str
    case_sensitive: bool = False
    is_ambiguous: bool = False


class CompanySpec(BaseModel):
    company_id: str
    canonical_name: str
    entity_type: str  # company | regulator | institution
    sector_id: str | None = None
    country: str | None = None
    is_public: bool = False
    tickers: list[TickerSpec] = Field(default_factory=list)
    aliases: list[AliasSpec] = Field(default_factory=list)

    @property
    def primary_ticker(self) -> TickerSpec | None:
        for t in self.tickers:
            if t.is_primary:
                return t
        return self.tickers[0] if self.tickers else None


class EntityRegistry(BaseModel):
    sectors: list[SectorSpec] = Field(default_factory=list)
    companies: list[CompanySpec] = Field(default_factory=list)


def load_entity_registry(path: Path) -> EntityRegistry:
    """Load and validate config/companies.yaml."""
    if not path.exists():
        raise FileNotFoundError(f"Company registry not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid entity registry format in {path}")
    return EntityRegistry.model_validate(raw)


def sync_entity_registry_to_db(session: Session, registry: EntityRegistry) -> None:
    """Upsert sectors, verified companies, aliases, and tickers into relational DB."""
    for sec in registry.sectors:
        existing_sec = session.get(Sector, sec.sector_id)
        if existing_sec is None:
            session.add(Sector(sector_id=sec.sector_id, sector_name=sec.sector_name))
        else:
            existing_sec.sector_name = sec.sector_name
    session.flush()

    for comp in registry.companies:
        existing_comp = session.get(Company, comp.company_id)
        if existing_comp is None:
            session.add(
                Company(
                    company_id=comp.company_id,
                    canonical_name=comp.canonical_name,
                    entity_type=comp.entity_type,
                    sector_id=comp.sector_id,
                    country=comp.country,
                    is_public=comp.is_public,
                )
            )
        else:
            existing_comp.canonical_name = comp.canonical_name
            existing_comp.entity_type = comp.entity_type
            existing_comp.sector_id = comp.sector_id
            existing_comp.country = comp.country
            existing_comp.is_public = comp.is_public
        session.flush()

        existing_aliases = {
            a.alias for a in session.query(CompanyAlias).filter_by(company_id=comp.company_id)
        }
        for al in comp.aliases:
            if al.alias not in existing_aliases:
                session.add(
                    CompanyAlias(
                        company_id=comp.company_id,
                        alias=al.alias,
                        case_sensitive=al.case_sensitive,
                        is_ambiguous=al.is_ambiguous,
                    )
                )

        existing_tickers = {
            (t.exchange, t.symbol)
            for t in session.query(Ticker).filter_by(company_id=comp.company_id)
        }
        for tk in comp.tickers:
            if (tk.exchange, tk.symbol) not in existing_tickers:
                session.add(
                    Ticker(
                        company_id=comp.company_id,
                        exchange=tk.exchange,
                        symbol=tk.symbol,
                        is_primary=tk.is_primary,
                    )
                )
    session.commit()
