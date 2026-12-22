"""Constructs the Phase 6 genuine real-article evaluation benchmark (50 questions).

Rules:
- Every answerable question derives strictly from authentic rows in data/marketpulse.db.
- Splits into dev (~20) and frozen held-out test (~30) grouped by cluster_id (zero leakage).
- Includes 8 explicit unanswerable questions (answerable=False).
- Never fabricates financial figures, citations, or URLs.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "marketpulse.db"
OUT_PATH = ROOT / "data" / "evaluation" / "benchmark_v1.jsonl"


def _build_question_from_article(
    row: sqlite3.Row,
    q_idx: int,
    split: str,
    qtype: str,
    question: str,
    relevant_rows: list[sqlite3.Row],
    difficulty: str = "medium",
) -> dict[str, object]:
    return {
        "question_id": f"MP-Q{q_idx:02d}",
        "split": split,
        "question": question,
        "expected_answer": f"{row['title']}. {row['content'][:220]}".strip(),
        "relevant_article_ids": [r["article_id"] for r in relevant_rows],
        "supporting_evidence": [r["content"][:240] or r["title"] for r in relevant_rows],
        "source_urls": [r["original_url"] for r in relevant_rows],
        "date_constraints": {"published_date": (row["published_at_utc"] or "")[:10] or None},
        "question_type": qtype,
        "difficulty": difficulty,
        "answerable": True,
        "cluster_group": row["cluster_id"] or row["article_id"],
        "annotation_notes": "Derived strictly from ingested RSS records (Phase 6 v1).",
    }


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # 1. Multi-article questions from top real clusters (split whole clusters cleanly!)
    clusters = conn.execute(
        """
        SELECT cluster_id, cluster_label, representative_title, representative_article_id,
               article_count, source_count
        FROM story_clusters
        ORDER BY source_count DESC, article_count DESC
        LIMIT 12
        """
    ).fetchall()

    items: list[dict[str, object]] = []
    used_article_ids: set[str] = set()
    used_clusters: set[str] = set()
    q_idx = 1

    cluster_templates = [
        ("What did multiple sources report about: {topic}?", "multi_article"),
        ("Summarize the market coverage on {topic}.", "multi_article"),
    ]
    for i, cl in enumerate(clusters):
        members = conn.execute(
            """
            SELECT a.article_id, a.title, a.content, a.original_url, a.published_at_utc,
                   ? as cluster_id
            FROM cluster_articles ca
            JOIN articles a ON a.article_id = ca.article_id
            WHERE ca.cluster_id = ?
            ORDER BY ca.similarity_to_centroid DESC
            LIMIT 4
            """,
            (cl["cluster_id"], cl["cluster_id"]),
        ).fetchall()
        if len(members) < 2:
            continue
        rep = members[0]
        # Clean short topic prompt (paraphrased by dropping publisher prefix & subtitle noise)
        short_topic = rep["title"].split(":")[0].split("|")[0].strip()
        if len(short_topic) < 18:
            short_topic = rep["title"][:90].strip()
        tmpl, qtype = cluster_templates[i % len(cluster_templates)]
        split = "dev" if i % 3 == 0 else "test"
        items.append(
            _build_question_from_article(
                rep,
                q_idx,
                split,
                qtype,
                tmpl.format(topic=short_topic),
                members,
                difficulty="hard" if len(members) >= 3 else "medium",
            )
        )
        used_clusters.add(cl["cluster_id"])
        for m in members:
            used_article_ids.add(m["article_id"])
        q_idx += 1

    # 2. Primary regulatory & official release questions (16 questions)
    primary_rows = conn.execute(
        """
        SELECT a.article_id, a.source_id, a.title, a.content, a.original_url, a.published_at_utc,
               (SELECT ca.cluster_id FROM cluster_articles ca WHERE ca.article_id = a.article_id LIMIT 1) as cluster_id
        FROM articles a
        JOIN sources s ON s.source_id = a.source_id
        WHERE s.authority_tier = 'primary' AND length(a.title) > 30
        ORDER BY a.published_at_utc DESC
        """
    ).fetchall()

    picked_primary = 0
    for row in primary_rows:
        if picked_primary >= 16:
            break
        if row["article_id"] in used_article_ids:
            continue
        if row["cluster_id"] and row["cluster_id"] in used_clusters:
            continue
        date_str = (row["published_at_utc"] or "")[:10]
        src_label = {
            "rbi_press": "RBI",
            "sebi_rss": "SEBI",
            "sec_press": "U.S. SEC",
            "fed_press_all": "Federal Reserve",
            "fed_monetary": "Federal Reserve",
        }.get(row["source_id"], row["source_id"])
        # Derive a keyword-anchored question without dumping the whole title verbatim
        q_text = f"What did {src_label} announce around {date_str} regarding {' '.join(row['title'].split()[:8])}?"
        qtype = "date_sensitive" if picked_primary % 2 == 0 else "single_article"
        split = "dev" if picked_primary < 6 else "test"
        items.append(
            _build_question_from_article(row, q_idx, split, qtype, q_text, [row], difficulty="easy")
        )
        used_article_ids.add(row["article_id"])
        if row["cluster_id"]:
            used_clusters.add(row["cluster_id"])
        picked_primary += 1
        q_idx += 1

    # 3. Company-specific, sector, earnings & event questions (14 questions)
    comp_rows = conn.execute(
        """
        SELECT a.article_id, a.title, a.content, a.original_url, a.published_at_utc,
               ae.normalized_name, ae.ticker_symbol, ae.sector_id,
               (SELECT ca.cluster_id FROM cluster_articles ca WHERE ca.article_id = a.article_id LIMIT 1) as cluster_id,
               (SELECT fe.event_type FROM financial_events fe WHERE fe.article_id = a.article_id LIMIT 1) as event_type
        FROM article_entities ae
        JOIN articles a ON a.article_id = ae.article_id
        WHERE ae.entity_type = 'company' AND length(a.content) > 40
        ORDER BY a.published_at_utc DESC
        """
    ).fetchall()

    picked_comp = 0
    for row in comp_rows:
        if picked_comp >= 14:
            break
        if row["article_id"] in used_article_ids:
            continue
        if row["cluster_id"] and row["cluster_id"] in used_clusters:
            continue
        name = row["normalized_name"].split(",")[0].replace(" Corporation", "").replace(" Limited", "").replace(" Inc.", "")
        lead_terms = " ".join(row["title"].split()[1:7])
        q_text = f"What recent news involves {name} regarding {lead_terms}?"
        qtype = "company_specific" if picked_comp % 3 != 0 else "sector_event"
        split = "dev" if picked_comp < 6 else "test"
        items.append(
            _build_question_from_article(row, q_idx, split, qtype, q_text, [row], difficulty="medium")
        )
        used_article_ids.add(row["article_id"])
        if row["cluster_id"]:
            used_clusters.add(row["cluster_id"])
        picked_comp += 1
        q_idx += 1

    # 4. Explicit unanswerable questions (8 questions -> split 4 dev / 4 test)
    unanswerables = [
        ("What was Apple's exact Q4 FY2028 revenue in USD?", "unanswerable"),
        ("Which Indian bank acquired Citibank India retail operations in December 2026?", "unanswerable"),
        ("What is the exact live NSE closing price of Reliance Industries right now?", "unanswerable"),
        ("Did the European Central Bank cut rates by 75 bps in January 2027?", "unanswerable"),
        ("What net profit did Infosys report for Q3 FY2028?", "unanswerable"),
        ("Why did SpaceX cancel its planned IPO on the Tokyo Stock Exchange?", "unanswerable"),
        ("What dividend per share did HDFC Bank announce for FY2029?", "unanswerable"),
        ("Which pharmaceutical firm merged with Sun Pharma in November 2026?", "unanswerable"),
    ]
    for i, (q_text, qtype) in enumerate(unanswerables):
        items.append(
            {
                "question_id": f"MP-Q{q_idx:02d}",
                "split": "dev" if i < 4 else "test",
                "question": q_text,
                "expected_answer": "Not found in the available articles.",
                "relevant_article_ids": [],
                "supporting_evidence": [],
                "source_urls": [],
                "date_constraints": {},
                "question_type": qtype,
                "difficulty": "medium",
                "answerable": False,
                "cluster_group": f"unanswerable-{i}",
                "annotation_notes": "Verifies abstention behavior; facts absent from corpus.",
            }
        )
        q_idx += 1

    # Assert zero cluster leakage between dev and test
    dev_groups = {it["cluster_group"] for it in items if it["split"] == "dev"}
    test_groups = {it["cluster_group"] for it in items if it["split"] == "test"}
    assert dev_groups.isdisjoint(test_groups), f"Leakage detected: {dev_groups & test_groups}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    dev_n = sum(1 for it in items if it["split"] == "dev")
    test_n = sum(1 for it in items if it["split"] == "test")
    ans_n = sum(1 for it in items if it["answerable"])
    print(f"Wrote {len(items)} questions to {OUT_PATH} (dev={dev_n}, test={test_n}, answerable={ans_n}, unanswerable={len(items)-ans_n})")
    conn.close()


if __name__ == "__main__":
    main()
