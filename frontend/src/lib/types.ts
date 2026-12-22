export interface HealthResponse {
  status: string;
  db_ok: boolean;
  qdrant_exists: boolean;
  timestamp_utc: string;
  articles_stored: number;
  sources_total: number;
  sources_enabled: number;
  last_ingestion: {
    run_id: string;
    status: string;
    finished_at_utc: string | null;
    sources_succeeded: number;
    sources_failed: number;
  } | null;
}

export interface SourceHealthItem {
  source_id: string;
  source_name: string;
  authority_tier: string;
  region: string;
  category: string;
  enabled: boolean;
  verification_status: string;
  content_permissions: string;
  article_count: number;
  last_successful_fetch: string | null;
  last_failed_fetch: string | null;
  last_error: string | null;
}

export interface ArticleItem {
  article_id: string;
  title: string;
  content: string;
  source_id: string;
  publisher: string;
  authority_tier: string;
  region: string;
  original_url: string;
  published_at_utc: string | null;
  timestamp_precision: string;
  content_status: string;
  sentiment: string | null;
}

export interface ClusterItem {
  cluster_id: string;
  cluster_label: number;
  representative_title: string;
  article_count: number;
  source_count: number;
  mean_cosine_similarity: number;
  earliest_published_utc: string | null;
  latest_published_utc: string | null;
  members: Array<{
    article_id: string;
    title: string;
    original_url: string;
    published_at_utc: string | null;
    publisher: string;
    similarity_to_centroid: number;
  }>;
}

export interface SentimentSummary {
  model_name: string;
  by_company: Array<{
    company: string;
    mentions: number;
    avg_polarity: number;
    positive: number;
    neutral: number;
    negative: number;
  }>;
  by_sector: Array<{
    sector_id: string;
    mentions: number;
    avg_polarity: number;
  }>;
  note: string;
}

export interface CitationItem {
  citation_index: number;
  article_id: string;
  chunk_id: string;
  title: string;
  publisher: string;
  authority_tier: string;
  published_at_utc: string | null;
  timestamp_precision: string;
  original_url: string;
  content_status: string;
  text: string;
  score: number;
}

export interface AskResponse {
  question: string;
  answer: string;
  abstained: boolean;
  mode: string;
  llm_provider: string | null;
  llm_model: string | null;
  llm_available: boolean;
  latency_ms: number;
  citation_check: {
    all_citations_valid: boolean;
    invalid_indices: number[];
    valid_citation_ratio: number;
  };
  citations: CitationItem[];
}
