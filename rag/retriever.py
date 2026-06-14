"""
rag/retriever.py — GraphRAG retriever: fuses vector search + graph traversal + SQL
"""

import sqlite3
from pathlib import Path
from typing import Dict, Any, List

from rag import vector_store
from graph.knowledge_graph import get_graph
from groq_client import extract_entities

DB_PATH = Path(__file__).parent.parent / "db" / "database.db"


class GraphRAGRetriever:
    """
    Hybrid retriever combining:
    1. ChromaDB vector similarity search (semantic context)
    2. NetworkX 2-hop graph traversal (relationship context)
    3. Entity extraction from the question (Groq LLM)
    """

    def __init__(self, n_vector_results: int = 5, graph_hops: int = 2):
        self.n_vector = n_vector_results
        self.graph_hops = graph_hops

    def retrieve(self, question: str) -> Dict[str, Any]:
        """
        Full GraphRAG retrieval pipeline.

        Returns:
        {
            "vector_results":  [...],   # ChromaDB hits
            "graph_context":   str,     # NetworkX traversal summary
            "vector_context":  str,     # Formatted vector results
            "entities":        [...],   # Extracted entity names
            "entity_types":    {...},   # entity → node_type
        }
        """
        # ── 1. Vector similarity search ──────────────────────────────────────
        vector_hits = vector_store.query(question, n_results=self.n_vector)

        # ── 2. Entity extraction (from question + vector hits) ───────────────
        # Combine the question with top vector hit titles for richer extraction
        entity_context = question
        if vector_hits:
            entity_context += " " + " ".join(h["metadata"].get("startup", h["metadata"].get("name", "")) for h in vector_hits[:3])

        entities = extract_entities(entity_context)
        # Also pull startups/investors from vector metadata based on doc_type
        for hit in vector_hits:
            m = hit["metadata"]
            doc_type = m.get("doc_type", "funding_round")
            if doc_type == "funding_round":
                if m.get("startup"):
                    entities.append(m["startup"])
                for inv in m.get("investors", "").split(", "):
                    if inv.strip():
                        entities.append(inv.strip())
            elif doc_type == "startup":
                if m.get("name"):
                    entities.append(m["name"])
                for inv in m.get("investors", "").split(", "):
                    if inv.strip():
                        entities.append(inv.strip())
            elif doc_type == "investor":
                if m.get("name"):
                    entities.append(m["name"])
                for startup in m.get("startups", "").split(", "):
                    if startup.strip():
                        entities.append(startup.strip())

        entities = list(dict.fromkeys(entities))  # deduplicate while preserving order

        # ── 3. Graph traversal ───────────────────────────────────────────────
        kg = get_graph()
        graph_context = kg.get_context_string(entities[:6])

        # ── 4. Format vector context ─────────────────────────────────────────
        vector_context_parts = []
        for hit in vector_hits:
            m = hit["metadata"]
            sim = hit["similarity"]
            doc_type = m.get("doc_type", "funding_round")
            if doc_type == "funding_round":
                vector_context_parts.append(
                    f"• [{sim:.2f}] (Funding Round) {m.get('startup','')} — {m.get('stage','')} "
                    f"${float(m.get('amount_usd',0))/1e6:.1f}M ({m.get('year','')}) | "
                    f"Sector: {m.get('sector','')} | City: {m.get('city','')} | "
                    f"Investors: {m.get('investors','')}"
                )
            elif doc_type == "investor":
                amt = float(m.get("total_amount", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                vector_context_parts.append(
                    f"• [{sim:.2f}] (Investor Profile) {m.get('name','')} ({m.get('type','')}) | "
                    f"Rounds: {m.get('num_rounds','')} | Total invested in rounds: {amt_str} | "
                    f"Sectors: {m.get('sectors','')} | Startups: {m.get('startups','')}"
                )
            elif doc_type == "startup":
                amt = float(m.get("total_raised", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                vector_context_parts.append(
                    f"• [{sim:.2f}] (Startup Profile) {m.get('name','')} ({m.get('sector','')}) | "
                    f"City: {m.get('city','')} | Founded: {m.get('founding_year','')} | "
                    f"Total raised: {amt_str} | Investors: {m.get('investors','')}"
                )
            elif doc_type == "sector":
                amt = float(m.get("total_funding", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                vector_context_parts.append(
                    f"• [{sim:.2f}] (Sector Summary) {m.get('sector','')} | "
                    f"Startups count: {m.get('num_startups','')} | Total funding: {amt_str} | "
                    f"Key Investors: {m.get('investors','')}"
                )
            elif doc_type == "global_summary":
                amt = float(m.get("total_funding", 0))
                amt_str = f"${amt/1e9:.2f}B" if amt >= 1e9 else f"${amt/1e6:.1f}M"
                vector_context_parts.append(
                    f"• [{sim:.2f}] (Global Summary) Total Startups: {m.get('total_startups','')} | "
                    f"Total Funding: {amt_str} | Top Investors: {m.get('top_investors','')} | "
                    f"Top Startups: {m.get('top_startups','')}"
                )
        vector_context = "\n".join(vector_context_parts) if vector_context_parts else ""

        # ── 5. Resolve entity types from graph ───────────────────────────────
        entity_types = {}
        for entity in entities:
            matched = kg._fuzzy_find(entity)
            if matched and matched in kg.G:
                entity_types[entity] = kg.G.nodes[matched].get("node_type", "unknown")

        return {
            "vector_results": vector_hits,
            "graph_context":  graph_context,
            "vector_context": vector_context,
            "entities":       entities,
            "entity_types":   entity_types,
        }


def build_vector_index() -> int:
    """
    Build the ChromaDB index from SQLite funding round data and entity summaries.
    Call this once during setup.py.
    Returns number of documents indexed.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    ids, documents, metadatas = [], [], []

    # ── 1. Index Funding Rounds ──────────────────────────────────────────────
    round_query = """
        SELECT
            fr.id,
            s.name       AS startup,
            s.sector,
            s.city,
            s.description AS startup_desc,
            fr.stage,
            fr.amount_usd,
            fr.year,
            GROUP_CONCAT(i.name, ', ') AS investors
        FROM funding_rounds fr
        JOIN startups s ON s.id = fr.startup_id
        JOIN investments inv ON inv.round_id = fr.id
        JOIN investors i ON i.id = inv.investor_id
        GROUP BY fr.id
    """
    round_rows = cur.execute(round_query).fetchall()
    for row in round_rows:
        doc_text = (
            f"{row['startup']} raised a {row['stage']} round of "
            f"${row['amount_usd']/1e6:.1f}M in {row['year']}. "
            f"Sector: {row['sector']}. City: {row['city']}. "
            f"Investors: {row['investors']}. "
            f"{row['startup_desc']}"
        )
        ids.append(f"round_{row['id']}")
        documents.append(doc_text)
        metadatas.append({
            "doc_type":   "funding_round",
            "startup":    row["startup"],
            "sector":     row["sector"],
            "city":       row["city"],
            "stage":      row["stage"],
            "amount_usd": str(row["amount_usd"]),
            "year":       str(row["year"]),
            "investors":  row["investors"] or "",
        })

    # ── 2. Index Investor Profiles ───────────────────────────────────────────
    investor_query = """
        SELECT
            i.id,
            i.name,
            i.type,
            COUNT(DISTINCT fr.id) AS num_rounds,
            COALESCE(SUM(fr.amount_usd), 0) AS total_amount,
            GROUP_CONCAT(DISTINCT s.name) AS startups,
            GROUP_CONCAT(DISTINCT s.sector) AS sectors
        FROM investors i
        LEFT JOIN investments inv ON i.id = inv.investor_id
        LEFT JOIN funding_rounds fr ON inv.round_id = fr.id
        LEFT JOIN startups s ON fr.startup_id = s.id
        GROUP BY i.id
    """
    investor_rows = cur.execute(investor_query).fetchall()
    for row in investor_rows:
        startups = row["startups"].replace(",", ", ") if row["startups"] else "None"
        sectors = row["sectors"].replace(",", ", ") if row["sectors"] else "None"
        amt = float(row["total_amount"])
        amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
        doc_text = (
            f"Investor Profile: {row['name']} is a {row['type']} investor. "
            f"They have participated in {row['num_rounds']} funding rounds "
            f"with a total investment amount of {amt_str} across rounds. "
            f"Startups invested in: {startups}. "
            f"Sectors covered: {sectors}."
        )
        ids.append(f"investor_{row['id']}")
        documents.append(doc_text)
        metadatas.append({
            "doc_type":      "investor",
            "name":          row["name"],
            "type":          row["type"],
            "num_rounds":    str(row["num_rounds"]),
            "total_amount":  str(row["total_amount"]),
            "startups":      row["startups"] or "",
            "sectors":       row["sectors"] or "",
        })

    # ── 3. Index Startup Profiles ────────────────────────────────────────────
    startup_query = """
        SELECT
            s.id,
            s.name,
            s.sector,
            s.city,
            s.founding_year,
            s.description,
            COUNT(DISTINCT fr.id) AS num_rounds,
            COALESCE(SUM(fr.amount_usd), 0) AS total_raised,
            GROUP_CONCAT(DISTINCT i.name) AS investors
        FROM startups s
        LEFT JOIN funding_rounds fr ON s.id = fr.startup_id
        LEFT JOIN investments inv ON fr.id = inv.round_id
        LEFT JOIN investors i ON inv.investor_id = i.id
        GROUP BY s.id
    """
    startup_rows = cur.execute(startup_query).fetchall()
    for row in startup_rows:
        investors = row["investors"].replace(",", ", ") if row["investors"] else "None"
        amt = float(row["total_raised"])
        amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
        doc_text = (
            f"Startup Profile: {row['name']} is a {row['sector']} startup based in {row['city']}. "
            f"Founded in {row['founding_year']}. Description: {row['description']} "
            f"They have raised a total of {amt_str} across {row['num_rounds']} funding rounds. "
            f"Investors: {investors}."
        )
        ids.append(f"startup_{row['id']}")
        documents.append(doc_text)
        metadatas.append({
            "doc_type":      "startup",
            "name":          row["name"],
            "sector":        row["sector"],
            "city":          row["city"],
            "founding_year": str(row["founding_year"]),
            "total_raised":  str(row["total_raised"]),
            "num_rounds":    str(row["num_rounds"]),
            "investors":     row["investors"] or "",
        })

    # ── 4. Index Sector Summaries ────────────────────────────────────────────
    sector_query = """
        SELECT
            s.sector,
            COUNT(DISTINCT s.id) AS num_startups,
            COUNT(DISTINCT fr.id) AS num_rounds,
            COALESCE(SUM(fr.amount_usd), 0) AS total_funding,
            GROUP_CONCAT(DISTINCT s.name) AS startups,
            GROUP_CONCAT(DISTINCT i.name) AS investors
        FROM startups s
        LEFT JOIN funding_rounds fr ON s.id = fr.startup_id
        LEFT JOIN investments inv ON fr.id = inv.round_id
        LEFT JOIN investors i ON inv.investor_id = i.id
        GROUP BY s.sector
    """
    sector_rows = cur.execute(sector_query).fetchall()
    for row in sector_rows:
        startups = row["startups"].replace(",", ", ") if row["startups"] else "None"
        investors = row["investors"].replace(",", ", ") if row["investors"] else "None"
        amt = float(row["total_funding"])
        amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
        doc_text = (
            f"Sector Summary: {row['sector']} is a startup sector. "
            f"It has {row['num_startups']} startups and {row['num_rounds']} funding rounds, "
            f"raising a total of {amt_str} funding. "
            f"Startups: {startups}. "
            f"Key Investors: {investors}."
        )
        sector_id = row["sector"].lower().replace(" ", "_")
        ids.append(f"sector_{sector_id}")
        documents.append(doc_text)
        metadatas.append({
            "doc_type":      "sector",
            "sector":        row["sector"],
            "num_startups":  str(row["num_startups"]),
            "num_rounds":    str(row["num_rounds"]),
            "total_funding": str(row["total_funding"]),
            "startups":      row["startups"] or "",
            "investors":     row["investors"] or "",
        })

    # ── 5. Index Global Ecosystem Summary ────────────────────────────────────
    # Top 5 investors by count
    top_investors_query = """
        SELECT i.name, COUNT(DISTINCT fr.id) as num_rounds
        FROM investors i
        JOIN investments inv ON i.id = inv.investor_id
        JOIN funding_rounds fr ON inv.round_id = fr.id
        GROUP BY i.id
        ORDER BY num_rounds DESC
        LIMIT 5
    """
    top_investors_rows = cur.execute(top_investors_query).fetchall()
    top_investors_str = ", ".join(f"{r['name']} ({r['num_rounds']} rounds)" for r in top_investors_rows)

    # Top 5 startups by amount raised
    top_startups_query = """
        SELECT s.name, COALESCE(SUM(fr.amount_usd), 0) as total_raised
        FROM startups s
        JOIN funding_rounds fr ON s.id = fr.startup_id
        GROUP BY s.id
        ORDER BY total_raised DESC
        LIMIT 5
    """
    top_startups_rows = cur.execute(top_startups_query).fetchall()
    top_startups_str = ", ".join(f"{r['name']} (${r['total_raised']/1e6:.1f}M)" for r in top_startups_rows)

    # Global counts
    total_startups = cur.execute("SELECT COUNT(*) FROM startups").fetchone()[0]
    total_investors = cur.execute("SELECT COUNT(*) FROM investors").fetchone()[0]
    total_rounds = cur.execute("SELECT COUNT(*) FROM funding_rounds").fetchone()[0]
    total_funding = cur.execute("SELECT SUM(amount_usd) FROM funding_rounds").fetchone()[0] or 0

    amt_str = f"${total_funding/1e9:.2f}B" if total_funding >= 1e9 else f"${total_funding/1e6:.1f}M"
    doc_text = (
        f"Global Summary: The Indian startup funding ecosystem knowledge graph contains "
        f"{total_startups} startups, {total_investors} investors, and {total_rounds} funding rounds. "
        f"The total funding raised across all startups is {amt_str}. "
        f"Top investors by investment count: {top_investors_str}. "
        f"Top funded startups: {top_startups_str}."
    )
    ids.append("global_overview")
    documents.append(doc_text)
    metadatas.append({
        "doc_type":        "global_summary",
        "total_startups":  str(total_startups),
        "total_investors": str(total_investors),
        "total_rounds":    str(total_rounds),
        "total_funding":   str(total_funding),
        "top_investors":   top_investors_str,
        "top_startups":    top_startups_str,
    })

    conn.close()

    vector_store.clear_collection()
    vector_store.upsert_documents(ids, documents, metadatas)
    return len(ids)

