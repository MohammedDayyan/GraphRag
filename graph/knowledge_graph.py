"""
graph/knowledge_graph.py — NetworkX knowledge graph built from SQLite
"""

import sqlite3
import networkx as nx
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple

DB_PATH = Path(__file__).parent.parent / "db" / "database.db"


class KnowledgeGraph:
    """
    In-memory directed knowledge graph representing the startup funding ecosystem.

    Node types:
        startup   — company nodes  (color: #4F8EF7)
        investor  — investor nodes (color: #2ECC71)
        sector    — sector nodes   (color: #F39C12)
        city      — city nodes     (color: #9B59B6)

    Edge types (relation attribute):
        RAISED        startup → funding_round (via funding_rounds.stage)
        INVESTED_IN   investor → startup
        IN_SECTOR     startup → sector
        LOCATED_IN    startup → city
        CO_INVESTED   investor → investor (shared portfolio companies)
    """

    NODE_COLORS = {
        "startup":  "#4F8EF7",
        "investor": "#2ECC71",
        "sector":   "#F39C12",
        "city":     "#9B59B6",
        "round":    "#E74C3C",
    }

    def __init__(self):
        self.G = nx.DiGraph()
        self._built = False

    def build_from_db(self) -> None:
        """Populate the graph from SQLite."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        # ── Startups ──────────────────────────────────────────────────────────
        for row in cur.execute("SELECT * FROM startups"):
            self.G.add_node(
                row["name"],
                node_type="startup",
                sector=row["sector"],
                city=row["city"],
                founding_year=row["founding_year"],
                description=row["description"],
                color=self.NODE_COLORS["startup"],
                size=25,
            )
            # startup → sector
            sector_node = f"[Sector] {row['sector']}"
            self.G.add_node(sector_node, node_type="sector", color=self.NODE_COLORS["sector"], size=18)
            self.G.add_edge(row["name"], sector_node, relation="IN_SECTOR")

            # startup → city
            city_node = f"[City] {row['city']}"
            self.G.add_node(city_node, node_type="city", color=self.NODE_COLORS["city"], size=18)
            self.G.add_edge(row["name"], city_node, relation="LOCATED_IN")

        # ── Investors ────────────────────────────────────────────────────────
        for row in cur.execute("SELECT * FROM investors"):
            self.G.add_node(
                row["name"],
                node_type="investor",
                investor_type=row["type"],
                color=self.NODE_COLORS["investor"],
                size=22,
            )

        # ── Funding rounds & investments ─────────────────────────────────────
        query = """
            SELECT
                s.name       AS startup_name,
                i.name       AS investor_name,
                fr.stage,
                fr.amount_usd,
                fr.year,
                fr.id        AS round_id
            FROM funding_rounds fr
            JOIN startups  s ON s.id = fr.startup_id
            JOIN investments inv ON inv.round_id = fr.id
            JOIN investors i ON i.id = inv.investor_id
        """
        for row in cur.execute(query):
            # investor → startup (INVESTED_IN with metadata)
            if not self.G.has_edge(row["investor_name"], row["startup_name"]):
                self.G.add_edge(
                    row["investor_name"],
                    row["startup_name"],
                    relation="INVESTED_IN",
                    stage=row["stage"],
                    amount_usd=row["amount_usd"],
                    year=row["year"],
                )
            else:
                # Multiple rounds: update edge data to latest round
                existing = self.G[row["investor_name"]][row["startup_name"]]
                if row["year"] > existing.get("year", 0):
                    existing.update(stage=row["stage"], amount_usd=row["amount_usd"], year=row["year"])

        conn.close()
        self._built = True

    # ── Query Methods ─────────────────────────────────────────────────────────

    def get_neighbors(self, entity: str, hops: int = 1) -> Dict[str, Any]:
        """Return neighbors within N hops of an entity node."""
        if entity not in self.G:
            # Try fuzzy match
            entity = self._fuzzy_find(entity)
            if not entity:
                return {"found": False, "entity": entity, "neighbors": []}

        visited: Set[str] = set()
        frontier = {entity}
        for _ in range(hops):
            next_frontier: Set[str] = set()
            for node in frontier:
                for neighbor in list(self.G.successors(node)) + list(self.G.predecessors(node)):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
                        visited.add(neighbor)
            frontier = next_frontier

        neighbors = []
        for neighbor in visited:
            node_data = self.G.nodes[neighbor]
            edges_in = [(u, self.G[u][neighbor].get("relation","")) for u in self.G.predecessors(neighbor) if u == entity]
            edges_out = [(neighbor, self.G[neighbor][v].get("relation","")) for v in self.G.successors(neighbor) if v == entity]
            neighbors.append({
                "node": neighbor,
                "type": node_data.get("node_type", "unknown"),
                "relations": edges_in + edges_out,
            })
        return {"found": True, "entity": entity, "neighbors": neighbors}

    def get_subgraph(self, entities: List[str], hops: int = 2) -> nx.DiGraph:
        """Return a subgraph around a list of entity nodes."""
        nodes_to_include: Set[str] = set()
        for entity in entities:
            matched = self._fuzzy_find(entity)
            if matched:
                nodes_to_include.add(matched)
                # BFS expansion
                bfs = nx.single_source_shortest_path_length(self.G.to_undirected(), matched, cutoff=hops)
                nodes_to_include.update(bfs.keys())
        return self.G.subgraph(nodes_to_include).copy()

    def find_co_investors(self, startup_name: str) -> List[Dict[str, Any]]:
        """Find all investors in a startup and their co-investments."""
        matched = self._fuzzy_find(startup_name)
        if not matched:
            return []
        investors = [u for u in self.G.predecessors(matched) if self.G.nodes[u].get("node_type") == "investor"]
        result = []
        for inv in investors:
            edge = self.G[inv][matched]
            portfolio = [v for v in self.G.successors(inv) if self.G.nodes[v].get("node_type") == "startup" and v != matched]
            result.append({
                "investor": inv,
                "stage": edge.get("stage"),
                "year": edge.get("year"),
                "amount_usd": edge.get("amount_usd"),
                "other_portfolio": portfolio[:5],  # top 5
            })
        return result

    def get_context_string(self, entities: List[str]) -> str:
        """Produce a human-readable graph context string for Groq prompts."""
        if not entities:
            return ""
        lines = []
        for entity in entities[:5]:
            matched = self._fuzzy_find(entity)
            if not matched:
                continue
            node_data = self.G.nodes[matched]
            node_type = node_data.get("node_type", "unknown")
            lines.append(f"\n• {matched} ({node_type.upper()})")

            # Outgoing edges
            for _, target, data in self.G.out_edges(matched, data=True):
                rel = data.get("relation", "→")
                lines.append(f"  ─[{rel}]→ {target}")

            # Incoming edges
            for source, _, data in self.G.in_edges(matched, data=True):
                rel = data.get("relation", "←")
                src_type = self.G.nodes[source].get("node_type", "")
                if src_type == "investor":
                    stage = data.get("stage", "")
                    year  = data.get("year", "")
                    amt   = data.get("amount_usd", 0)
                    amt_m = f"${amt/1e6:.0f}M" if amt else ""
                    lines.append(f"  ←[{rel}]─ {source} ({stage} {amt_m} {year})")

        return "\n".join(lines) if lines else "No graph context found."

    def get_graph_stats(self) -> Dict[str, Any]:
        """Return summary statistics about the graph."""
        node_types = {}
        for _, data in self.G.nodes(data=True):
            t = data.get("node_type", "unknown")
            node_types[t] = node_types.get(t, 0) + 1

        edge_types = {}
        for _, _, data in self.G.edges(data=True):
            r = data.get("relation", "unknown")
            edge_types[r] = edge_types.get(r, 0) + 1

        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "node_types":  node_types,
            "edge_types":  edge_types,
        }

    def _fuzzy_find(self, name: str) -> str | None:
        """Case-insensitive substring node lookup."""
        name_lower = name.lower()
        # Exact match first
        if name in self.G:
            return name
        # Substring match
        for node in self.G.nodes():
            if name_lower in node.lower():
                return node
        return None


# Singleton instance
_graph: KnowledgeGraph | None = None

def get_graph() -> KnowledgeGraph:
    global _graph
    if _graph is None or not _graph._built:
        _graph = KnowledgeGraph()
        _graph.build_from_db()
    return _graph
