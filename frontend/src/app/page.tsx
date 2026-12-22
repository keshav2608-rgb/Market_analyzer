"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  ExternalLink,
  FileText,
  Layers,
  Newspaper,
  Search,
  Server,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  ArticleItem,
  AskResponse,
  ClusterItem,
  HealthResponse,
  SentimentSummary,
  SourceHealthItem,
} from "@/lib/types";

type TabId = "overview" | "news" | "research" | "clusters" | "sentiment" | "digest" | "health";

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "news", label: "News Explorer", icon: Newspaper },
  { id: "research", label: "AI Research", icon: Search },
  { id: "clusters", label: "Story Clusters", icon: Layers },
  { id: "sentiment", label: "Sentiment", icon: BarChart3 },
  { id: "digest", label: "Market Digest", icon: FileText },
  { id: "health", label: "System Health", icon: Server },
];

function formatDate(iso: string | null): string {
  if (!iso) return "Unavailable";
  return iso.replace("T", " ").slice(0, 16) + " UTC";
}

function SentimentBadge({ label }: { label: string | null }) {
  if (!label) {
    return (
      <span className="inline-flex items-center rounded border border-terminal-border px-1.5 py-0.5 font-mono text-[11px] text-terminal-fgMuted">
        unscored
      </span>
    );
  }
  const styles =
    label === "positive"
      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
      : label === "negative"
        ? "border-red-500/40 bg-red-500/10 text-red-300"
        : "border-slate-500/40 bg-slate-500/10 text-slate-300";
  return (
    <span className={`inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[11px] ${styles}`}>
      {label}
    </span>
  );
}

function TierBadge({ tier }: { tier: string }) {
  const isPrimary = tier === "primary";
  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[11px] ${
        isPrimary
          ? "border-amber-500/50 bg-amber-500/10 text-amber-300"
          : "border-terminal-border bg-terminal-muted text-terminal-fgMuted"
      }`}
    >
      {isPrimary && <ShieldCheck className="h-3 w-3" aria-hidden="true" />}
      {isPrimary ? "primary" : "reporting"}
    </span>
  );
}

export default function MarketPulseDashboard() {
  const [tab, setTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [sources, setSources] = useState<SourceHealthItem[]>([]);
  const [articles, setArticles] = useState<ArticleItem[]>([]);
  const [articleTotal, setArticleTotal] = useState(0);
  const [clusters, setClusters] = useState<ClusterItem[]>([]);
  const [clusterModel, setClusterModel] = useState<string | null>(null);
  const [sentiment, setSentiment] = useState<SentimentSummary | null>(null);
  const [events, setEvents] = useState<Array<{ event_type: string; count: number }>>([]);
  const [digestMd, setDigestMd] = useState<string>("");
  const [apiError, setApiError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  // Filters
  const [query, setQuery] = useState("");
  const [regionFilter, setRegionFilter] = useState("");
  const [tierFilter, setTierFilter] = useState("");

  // RAG Research state
  const [ragQuestion, setRagQuestion] = useState("What happened to NVIDIA and AMD after chip export curbs?");
  const [ragMode, setRagMode] = useState<"hybrid_rrf" | "dense" | "bm25">("hybrid_rrf");
  const [ragResult, setRagResult] = useState<AskResponse | null>(null);
  const [ragLoading, setRagLoading] = useState(false);
  const [ragError, setRagError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function loadCore() {
      setLoading(true);
      setApiError(null);
      try {
        const [hRes, sRes, aRes, cRes, sentRes, evRes, dRes] = await Promise.all([
          fetch("/api/v1/health"),
          fetch("/api/v1/health/sources"),
          fetch("/api/v1/articles?page_size=25"),
          fetch("/api/v1/clusters?limit=12"),
          fetch("/api/v1/sentiment/summary"),
          fetch("/api/v1/events/summary"),
          fetch("/api/v1/digest/latest"),
        ]);
        if (!hRes.ok) throw new Error(`API returned HTTP ${hRes.status}`);
        const [h, s, a, c, sent, ev, d] = await Promise.all([
          hRes.json(),
          sRes.json(),
          aRes.json(),
          cRes.json(),
          sentRes.json(),
          evRes.json(),
          dRes.json(),
        ]);
        if (!active) return;
        setHealth(h);
        setSources(s.sources || []);
        setArticles(a.items || []);
        setArticleTotal(a.total || 0);
        setClusters(c.clusters || []);
        setClusterModel(c.model_name || null);
        setSentiment(sent);
        setEvents(ev.events || []);
        setDigestMd(d.markdown || "");
      } catch (err) {
        if (!active) return;
        setApiError(
          err instanceof Error
            ? `Backend API unreachable (${err.message}). Start FastAPI on port 8000.`
            : "Backend API unreachable."
        );
      } finally {
        if (active) setLoading(false);
      }
    }
    loadCore();
    return () => {
      active = false;
    };
  }, []);

  async function runArticleFilter(e?: React.FormEvent) {
    if (e) e.preventDefault();
    const params = new URLSearchParams({ page_size: "40" });
    if (query.trim()) params.set("q", query.trim());
    if (regionFilter) params.set("region", regionFilter);
    if (tierFilter) params.set("authority_tier", tierFilter);
    try {
      const res = await fetch(`/api/v1/articles?${params.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setArticles(data.items || []);
      setArticleTotal(data.total || 0);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Failed to filter articles.");
    }
  }

  async function runAsk(e: React.FormEvent) {
    e.preventDefault();
    if (!ragQuestion.trim()) return;
    setRagLoading(true);
    setRagError(null);
    try {
      const res = await fetch("/api/v1/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: ragQuestion.trim(), mode: ragMode, top_k: 5 }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      setRagResult(await res.json());
    } catch (err) {
      setRagError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setRagLoading(false);
    }
  }

  return (
    <div className="flex min-h-screen bg-terminal-bg text-terminal-fg">
      {/* Left Terminal Navigation */}
      <aside className="hidden w-56 shrink-0 border-r border-terminal-border bg-terminal-card md:flex md:flex-col">
        <div className="border-b border-terminal-border px-4 py-4">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-terminal-accent" aria-hidden="true" />
            <span className="font-mono text-sm font-semibold tracking-wider text-terminal-fg">
              MARKETPULSE
            </span>
          </div>
          <p className="mt-1 text-[11px] text-terminal-fgMuted">
            Authentic news. Traceable evidence.
          </p>
        </div>

        <nav className="flex-1 space-y-1 p-2" aria-label="Primary Navigation">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`flex w-full cursor-pointer items-center gap-2.5 rounded px-3 py-2 text-left text-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-terminal-accent ${
                  active
                    ? "bg-terminal-muted font-medium text-terminal-fg"
                    : "text-terminal-fgMuted hover:bg-terminal-muted/60 hover:text-terminal-fg"
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${active ? "text-terminal-accent" : "text-slate-400"}`}
                  aria-hidden="true"
                />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-terminal-border p-3 font-mono text-[11px] text-terminal-fgMuted">
          <div>MODE: {health?.qdrant_exists ? "RAG READY" : "NO INDEX"}</div>
          <div className="mt-1">
            RECORDS: <span className="tabular-nums text-terminal-fg">{health?.articles_stored ?? "—"}</span>
          </div>
          <div className="mt-1">REAL DATA ONLY</div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-x-hidden">
        {/* Top bar */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-terminal-border bg-terminal-card px-4 py-3">
          <div>
            <h1 className="text-base font-semibold tracking-tight text-terminal-fg">
              {NAV_ITEMS.find((n) => n.id === tab)?.label}
            </h1>
            <p className="font-mono text-[11px] text-terminal-fgMuted">
              {health?.last_ingestion?.finished_at_utc
                ? `Last ingestion: ${formatDate(health.last_ingestion.finished_at_utc)} (${health.last_ingestion.sources_succeeded} OK / ${health.last_ingestion.sources_failed} failed)`
                : "No ingestion timestamp available"}
            </p>
          </div>

          <div className="flex flex-wrap gap-1 md:hidden">
            {NAV_ITEMS.map(({ id, label }) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`rounded border px-2 py-1 text-xs ${
                  tab === id
                    ? "border-terminal-accent bg-terminal-muted text-terminal-fg"
                    : "border-terminal-border text-terminal-fgMuted"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </header>

        <div className="p-4 lg:p-6">
          {apiError && (
            <div
              role="alert"
              className="mb-4 flex items-start gap-2 rounded border border-red-500/50 bg-red-500/10 p-3 text-sm text-red-200"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{apiError}</span>
            </div>
          )}

          {loading ? (
            <div className="rounded border border-terminal-border bg-terminal-card p-6 font-mono text-sm text-terminal-fgMuted">
              Loading authoritative records from FastAPI...
            </div>
          ) : (
            <>
              {tab === "overview" && (
                <div className="space-y-4">
                  {/* KPI Row */}
                  <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                    <div className="rounded border border-terminal-border bg-terminal-card p-3">
                      <div className="text-xs text-terminal-fgMuted">Authentic Articles</div>
                      <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">
                        {health?.articles_stored ?? 0}
                      </div>
                    </div>
                    <div className="rounded border border-terminal-border bg-terminal-card p-3">
                      <div className="text-xs text-terminal-fgMuted">Verified Enabled Feeds</div>
                      <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">
                        {health?.sources_enabled ?? 0}
                        <span className="ml-1 text-xs font-normal text-terminal-fgMuted">
                          / {health?.sources_total ?? 0}
                        </span>
                      </div>
                    </div>
                    <div className="rounded border border-terminal-border bg-terminal-card p-3">
                      <div className="text-xs text-terminal-fgMuted">Story Clusters</div>
                      <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">
                        {clusters.length}
                      </div>
                    </div>
                    <div className="rounded border border-terminal-border bg-terminal-card p-3">
                      <div className="text-xs text-terminal-fgMuted">Qdrant Vector Index</div>
                      <div className="mt-1 font-mono text-2xl font-semibold">
                        {health?.qdrant_exists ? "READY" : "MISSING"}
                      </div>
                    </div>
                  </div>

                  {/* Two-col overview */}
                  <div className="grid gap-4 lg:grid-cols-2">
                    <section className="rounded border border-terminal-border bg-terminal-card p-4">
                      <h2 className="mb-3 text-sm font-semibold text-terminal-fg">
                        Top Multi-Source Story Clusters
                      </h2>
                      <div className="divide-y divide-terminal-border">
                        {clusters.slice(0, 6).map((cl) => (
                          <div key={cl.cluster_id} className="py-2.5">
                            <div className="text-sm text-terminal-fg">{cl.representative_title}</div>
                            <div className="mt-1 flex flex-wrap gap-3 font-mono text-[11px] text-terminal-fgMuted tabular-nums">
                              <span>{cl.article_count} articles</span>
                              <span>{cl.source_count} sources</span>
                              <span>cos {cl.mean_cosine_similarity}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </section>

                    <section className="rounded border border-terminal-border bg-terminal-card p-4">
                      <h2 className="mb-3 text-sm font-semibold text-terminal-fg">
                        Classified Financial Events
                      </h2>
                      <div className="h-64">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={events.slice(0, 8)} layout="vertical" margin={{ left: 10, right: 16 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" horizontal={false} />
                            <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                            <YAxis
                              type="category"
                              dataKey="event_type"
                              stroke="#CBD5E1"
                              fontSize={11}
                              width={145}
                            />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#0F172A",
                                borderColor: "#334155",
                                color: "#F8FAFC",
                                fontSize: 12,
                              }}
                            />
                            <Bar dataKey="count" fill="#3B82F6" radius={[0, 2, 2, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </section>
                  </div>
                </div>
              )}

              {tab === "news" && (
                <div className="space-y-4">
                  <form
                    onSubmit={runArticleFilter}
                    className="flex flex-wrap gap-2 rounded border border-terminal-border bg-terminal-card p-3"
                  >
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Search headline or excerpt..."
                      aria-label="Search articles"
                      className="min-w-[220px] flex-1 rounded border border-terminal-border bg-terminal-bg px-3 py-1.5 text-sm text-terminal-fg placeholder:text-slate-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-terminal-accent"
                    />
                    <select
                      value={regionFilter}
                      onChange={(e) => setRegionFilter(e.target.value)}
                      aria-label="Filter by region"
                      className="rounded border border-terminal-border bg-terminal-bg px-2.5 py-1.5 text-sm text-terminal-fg"
                    >
                      <option value="">All regions</option>
                      <option value="US">US</option>
                      <option value="IN">IN</option>
                    </select>
                    <select
                      value={tierFilter}
                      onChange={(e) => setTierFilter(e.target.value)}
                      aria-label="Filter by authority tier"
                      className="rounded border border-terminal-border bg-terminal-bg px-2.5 py-1.5 text-sm text-terminal-fg"
                    >
                      <option value="">All tiers</option>
                      <option value="primary">Primary regulator</option>
                      <option value="secondary_reporting">Reporting</option>
                    </select>
                    <button
                      type="submit"
                      className="cursor-pointer rounded bg-terminal-accent px-3.5 py-1.5 text-sm font-medium text-black transition-colors hover:bg-amber-500"
                    >
                      Apply
                    </button>
                  </form>

                  <div className="font-mono text-xs text-terminal-fgMuted">
                    Showing {articles.length} of {articleTotal} authentic records
                  </div>

                  <div className="overflow-x-auto rounded border border-terminal-border bg-terminal-card">
                    <table className="w-full border-collapse text-left text-sm">
                      <thead className="border-b border-terminal-border bg-terminal-muted/60 font-mono text-[11px] text-terminal-fgMuted">
                        <tr>
                          <th className="px-3 py-2">Headline & Source</th>
                          <th className="px-3 py-2">Tier</th>
                          <th className="px-3 py-2">Sentiment</th>
                          <th className="px-3 py-2">Published (UTC)</th>
                          <th className="px-3 py-2">Link</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-terminal-border">
                        {articles.map((art) => (
                          <tr key={art.article_id} className="hover:bg-terminal-muted/30">
                            <td className="px-3 py-2.5">
                              <div className="font-medium text-terminal-fg">{art.title}</div>
                              <div className="mt-0.5 text-xs text-terminal-fgMuted">
                                {art.publisher} · <span className="font-mono">{art.content_status}</span>
                              </div>
                            </td>
                            <td className="px-3 py-2.5 align-top">
                              <TierBadge tier={art.authority_tier} />
                            </td>
                            <td className="px-3 py-2.5 align-top">
                              <SentimentBadge label={art.sentiment} />
                            </td>
                            <td className="whitespace-nowrap px-3 py-2.5 align-top font-mono text-xs text-terminal-fgMuted tabular-nums">
                              {formatDate(art.published_at_utc)}
                            </td>
                            <td className="px-3 py-2.5 align-top">
                              <a
                                href={art.original_url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 text-xs text-terminal-secondary hover:underline"
                              >
                                Source <ExternalLink className="h-3 w-3" aria-hidden="true" />
                              </a>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {tab === "research" && (
                <div className="space-y-4">
                  <form
                    onSubmit={runAsk}
                    className="space-y-3 rounded border border-terminal-border bg-terminal-card p-4"
                  >
                    <div className="flex flex-wrap gap-2">
                      <input
                        type="text"
                        value={ragQuestion}
                        onChange={(e) => setRagQuestion(e.target.value)}
                        aria-label="Ask a financial question"
                        className="min-w-[260px] flex-1 rounded border border-terminal-border bg-terminal-bg px-3 py-2 text-sm text-terminal-fg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-terminal-accent"
                      />
                      <select
                        value={ragMode}
                        onChange={(e) => setRagMode(e.target.value as "hybrid_rrf" | "dense" | "bm25")}
                        aria-label="Retrieval mode"
                        className="rounded border border-terminal-border bg-terminal-bg px-2.5 py-2 font-mono text-xs text-terminal-fg"
                      >
                        <option value="hybrid_rrf">hybrid_rrf</option>
                        <option value="dense">dense (Qdrant)</option>
                        <option value="bm25">bm25</option>
                      </select>
                      <button
                        type="submit"
                        disabled={ragLoading}
                        className="cursor-pointer rounded bg-terminal-accent px-4 py-2 text-sm font-medium text-black transition-colors hover:bg-amber-500 disabled:opacity-50"
                      >
                        {ragLoading ? "Retrieving..." : "Ask"}
                      </button>
                    </div>
                    <p className="text-xs text-terminal-fgMuted">
                      Strict grounding: returns only retrieved authentic evidence with original URLs. If Ollama is offline, no synthetic answer is fabricated.
                    </p>
                  </form>

                  {ragError && (
                    <div className="rounded border border-red-500/50 bg-red-500/10 p-3 text-sm text-red-200">
                      {ragError}
                    </div>
                  )}

                  {ragResult && (
                    <div className="space-y-4">
                      <div className="rounded border border-terminal-border bg-terminal-card p-4">
                        <div className="mb-2 flex flex-wrap items-center gap-3 font-mono text-[11px] text-terminal-fgMuted">
                          <span>mode: {ragResult.mode}</span>
                          <span>latency: {ragResult.latency_ms} ms</span>
                          <span>
                            LLM: {ragResult.llm_available ? ragResult.llm_model : "offline (evidence-only)"}
                          </span>
                          <span>
                            citations valid: {String(ragResult.citation_check.all_citations_valid)}
                          </span>
                        </div>
                        <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-terminal-fg">
                          {ragResult.answer}
                        </pre>
                      </div>

                      <div className="space-y-2">
                        <h3 className="font-mono text-xs uppercase tracking-wider text-terminal-fgMuted">
                          Retrieved Evidence ({ragResult.citations.length})
                        </h3>
                        {ragResult.citations.map((c) => (
                          <div
                            key={c.chunk_id}
                            className="rounded border border-terminal-border bg-terminal-card p-3"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-mono text-xs text-terminal-accent">
                                [{c.citation_index}] score {c.score}
                              </span>
                              <TierBadge tier={c.authority_tier} />
                            </div>
                            <div className="mt-1 text-sm font-medium text-terminal-fg">{c.title}</div>
                            <p className="mt-1 text-xs text-terminal-fgMuted">{c.text}</p>
                            <div className="mt-2 flex flex-wrap items-center gap-3 font-mono text-[11px] text-terminal-fgMuted">
                              <span>{c.publisher}</span>
                              <span>{formatDate(c.published_at_utc)}</span>
                              <a
                                href={c.original_url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 text-terminal-secondary hover:underline"
                              >
                                Original article <ExternalLink className="h-3 w-3" aria-hidden="true" />
                              </a>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {tab === "clusters" && (
                <div className="space-y-3">
                  <div className="font-mono text-xs text-terminal-fgMuted">
                    Embedding model: {clusterModel || "None"} · Time-windowed HDBSCAN (7-day cap)
                  </div>
                  {clusters.map((cl) => (
                    <div key={cl.cluster_id} className="rounded border border-terminal-border bg-terminal-card p-4">
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <h2 className="text-sm font-semibold text-terminal-fg">{cl.representative_title}</h2>
                        <span className="font-mono text-xs text-terminal-fgMuted tabular-nums">
                          {cl.article_count} articles · {cl.source_count} sources · cos {cl.mean_cosine_similarity}
                        </span>
                      </div>
                      <div className="mt-2 divide-y divide-terminal-border/60">
                        {cl.members.map((m) => (
                          <div key={m.article_id} className="flex flex-wrap items-center justify-between gap-2 py-1.5 text-xs">
                            <a
                              href={m.original_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-terminal-fg hover:text-terminal-secondary hover:underline"
                            >
                              {m.title}
                            </a>
                            <span className="font-mono text-[11px] text-terminal-fgMuted tabular-nums">
                              {m.publisher} · {m.similarity_to_centroid}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {tab === "sentiment" && (
                <div className="space-y-4">
                  <div className="rounded border border-terminal-border bg-terminal-card p-4">
                    <h2 className="text-sm font-semibold text-terminal-fg">
                      Company-Level Polarity (`{sentiment?.model_name}`)
                    </h2>
                    <p className="mt-1 text-xs text-terminal-fgMuted">{sentiment?.note}</p>
                    <div className="mt-3 h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={sentiment?.by_company || []}
                          layout="vertical"
                          margin={{ left: 20, right: 20 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" horizontal={false} />
                          <XAxis type="number" domain={[-1, 1]} stroke="#94A3B8" fontSize={11} />
                          <YAxis type="category" dataKey="company" width={190} stroke="#CBD5E1" fontSize={11} />
                          <ReferenceLine x={0} stroke="#64748B" />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#0F172A",
                              borderColor: "#334155",
                              color: "#F8FAFC",
                              fontSize: 12,
                            }}
                          />
                          <Bar dataKey="avg_polarity" radius={[0, 2, 2, 0]}>
                            {(sentiment?.by_company || []).map((row) => (
                              <Cell
                                key={row.company}
                                fill={row.avg_polarity >= 0 ? "#16A34A" : "#DC2626"}
                              />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}

              {tab === "digest" && (
                <div className="rounded border border-terminal-border bg-terminal-card p-5">
                  <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-terminal-fg">
                    {digestMd || "No digest generated yet."}
                  </pre>
                </div>
              )}

              {tab === "health" && (
                <div className="overflow-x-auto rounded border border-terminal-border bg-terminal-card">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="border-b border-terminal-border bg-terminal-muted/60 font-mono text-[11px] text-terminal-fgMuted">
                      <tr>
                        <th className="px-3 py-2">Source ID</th>
                        <th className="px-3 py-2">Publisher</th>
                        <th className="px-3 py-2">Tier</th>
                        <th className="px-3 py-2">Status</th>
                        <th className="px-3 py-2">Articles</th>
                        <th className="px-3 py-2">Last Fetch</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-terminal-border">
                      {sources.map((s) => (
                        <tr key={s.source_id} className="hover:bg-terminal-muted/30">
                          <td className="px-3 py-2 font-mono text-terminal-fg">{s.source_id}</td>
                          <td className="px-3 py-2 text-terminal-fg">{s.source_name}</td>
                          <td className="px-3 py-2">
                            <TierBadge tier={s.authority_tier} />
                          </td>
                          <td className="px-3 py-2 font-mono">
                            <span className={s.enabled ? "text-emerald-300" : "text-slate-400"}>
                              {s.enabled ? "enabled" : s.verification_status}
                            </span>
                          </td>
                          <td className="px-3 py-2 font-mono tabular-nums">{s.article_count}</td>
                          <td className="px-3 py-2 font-mono text-terminal-fgMuted">
                            {formatDate(s.last_successful_fetch)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      </main>
    </div>
  );
}
