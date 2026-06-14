"""
groq_client.py — Groq LLM integration for NL→SQL and GraphRAG answers
"""

import os
import json
from typing import Dict, Any, List
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

_client: Groq | None = None

def get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Create a .env file with your key from https://console.groq.com")
        _client = Groq(api_key=api_key)
    return _client


MODEL = "llama-3.1-8b-instant"


def nl_to_sql(question: str, schema_context: str, graph_context: str = "") -> str:
    """
    Convert a natural-language question into a SQLite SQL query.
    Optionally enriched with graph context from NetworkX traversal.
    """
    system_prompt = f"""You are an expert SQLite query generator for a startup funding knowledge graph.

{schema_context}

GRAPH CONTEXT (entities retrieved from knowledge graph):
{graph_context if graph_context else "No additional graph context."}

RULES:
1. Return ONLY the raw SQL query — no markdown fences, no explanation, no comments.
2. The query must be valid SQLite syntax.
3. Use ROUND(amount_usd/1000000.0, 1) when showing amounts.
4. When joining investments, always GROUP BY fr.id and use GROUP_CONCAT(DISTINCT i.name, ', ') for investors.
5. Always add ORDER BY and LIMIT 20 for result readability unless counting.
6. If the question is ambiguous, write the most comprehensive reasonable SQL.
7. Use LIKE '%keyword%' for text matching on names/sectors."""

    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Write a SQL query for: {question}"}
        ],
        temperature=0.1,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


def graphrag_answer(
    question: str,
    sql: str,
    sql_rows: List[Dict[str, Any]],
    graph_context: str,
    vector_context: str,
) -> str:
    """
    Generate a comprehensive, insight-rich answer using:
    - SQL query results (structured data)
    - NetworkX graph traversal (relationship context)
    - ChromaDB vector search (semantic context)
    """
    rows_text = json.dumps(sql_rows[:20], indent=2) if sql_rows else "No results found."

    system_prompt = """You are an expert startup funding analyst and knowledge graph reasoning system.
You synthesize structured SQL data, graph relationship context, and semantic similarity context
to produce sharp, insight-rich answers about the Indian startup ecosystem.

Your answers should:
- Lead with the direct answer to the question
- Highlight interesting patterns, trends, or notable findings
- Reference specific startups, investors, and amounts when relevant
- Mention graph-derived insights (co-investors, relationships) when available
- Be concise but thorough (3-6 sentences)
- Use a professional yet conversational tone
- Format numbers as $XM or $XB for clarity"""

    user_prompt = f"""Question: {question}

SQL Query Used:
{sql}

SQL Results:
{rows_text}

Graph Relationship Context (from NetworkX traversal):
{graph_context if graph_context else "No additional graph context."}

Semantic Context (from vector similarity search):
{vector_context if vector_context else "No semantic context available."}

Please provide a comprehensive, insight-rich answer:"""

    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt}
        ],
        temperature=0.4,
        max_tokens=800,
    )
    return response.choices[0].message.content.strip()


def extract_entities(question: str) -> List[str]:
    """Extract startup/investor names from a natural-language question."""
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract all startup names, investor names, sectors, and city names "
                    "mentioned in the question. Return ONLY a JSON array of strings. "
                    "Example: [\"Zepto\", \"Tiger Global\", \"FinTech\", \"Bengaluru\"]. "
                    "If nothing found, return []."
                )
            },
            {"role": "user", "content": question}
        ],
        temperature=0.0,
        max_tokens=128,
    )
    raw = response.choices[0].message.content.strip()
    try:
        # Strip markdown if present
        if "```" in raw:
            raw = raw.split("```")[1].replace("json", "").strip()
        return json.loads(raw)
    except Exception:
        return []
