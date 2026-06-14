"""
graph/visualizer.py — Interactive knowledge graph visualization using PyVis
"""

import os
import webbrowser
from pathlib import Path
from typing import List, Optional
import networkx as nx
from pyvis.network import Network

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def _build_pyvis(G: nx.DiGraph, title: str, height: str = "750px") -> Network:
    """Configure and populate a PyVis Network from a NetworkX DiGraph."""
    net = Network(
        height=height,
        width="100%",
        bgcolor="#0f1117",
        font_color="#e0e0e0",
        directed=True,
        notebook=False,
    )
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -8000,
          "centralGravity": 0.3,
          "springLength": 120,
          "springConstant": 0.04,
          "damping": 0.09
        },
        "stabilization": {"iterations": 200}
      },
      "edges": {
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.6}},
        "color": {"inherit": false, "color": "#555577"},
        "smooth": {"enabled": true, "type": "curvedCW", "roundness": 0.2},
        "font": {"size": 9, "color": "#aaaacc", "strokeWidth": 0}
      },
      "nodes": {
        "borderWidth": 2,
        "borderWidthSelected": 4,
        "font": {"size": 12, "face": "Inter, sans-serif"}
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 100,
        "navigationButtons": true,
        "keyboard": {"enabled": true}
      }
    }
    """)

    # Node type → style mapping
    TYPE_STYLES = {
        "startup":  {"color": "#4F8EF7", "shape": "dot",     "size": 22},
        "investor": {"color": "#2ECC71", "shape": "diamond", "size": 20},
        "sector":   {"color": "#F39C12", "shape": "star",    "size": 16},
        "city":     {"color": "#9B59B6", "shape": "triangle","size": 14},
    }

    EDGE_COLORS = {
        "INVESTED_IN": "#2ECC71",
        "IN_SECTOR":   "#F39C12",
        "LOCATED_IN":  "#9B59B6",
        "RAISED":      "#E74C3C",
        "CO_INVESTED": "#1ABC9C",
    }

    for node, data in G.nodes(data=True):
        node_type = data.get("node_type", "startup")
        style = TYPE_STYLES.get(node_type, {"color": "#888888", "shape": "dot", "size": 18})

        # Build tooltip
        tooltip_parts = [f"<b>{node}</b>", f"Type: {node_type.title()}"]
        if node_type == "startup":
            tooltip_parts += [
                f"Sector: {data.get('sector','')}",
                f"City: {data.get('city','')}",
                f"Founded: {data.get('founding_year','')}",
            ]
            if data.get("description"):
                tooltip_parts.append(f"<i>{data['description'][:120]}...</i>")
        elif node_type == "investor":
            tooltip_parts.append(f"Investor Type: {data.get('investor_type','')}")

        net.add_node(
            node,
            label=node.replace("[Sector] ", "🏭 ").replace("[City] ", "📍 "),
            color=style["color"],
            shape=style["shape"],
            size=style["size"],
            title="<br>".join(tooltip_parts),
        )

    for u, v, data in G.edges(data=True):
        relation = data.get("relation", "→")
        edge_color = EDGE_COLORS.get(relation, "#666699")
        label = ""
        if relation == "INVESTED_IN":
            amt = data.get("amount_usd", 0)
            stage = data.get("stage", "")
            year = data.get("year", "")
            label = f"{stage} {year}"
            if amt:
                label += f" ${amt/1e6:.0f}M"
        net.add_edge(u, v, title=relation, label=label, color=edge_color, width=1.5)

    return net


def visualize_full_graph(graph_obj, filename: str = "full_graph.html") -> str:
    """Render the full knowledge graph to HTML and open in browser."""
    G = graph_obj.G
    output_path = OUTPUT_DIR / filename

    net = _build_pyvis(G, "Full Startup Funding Knowledge Graph")
    net.save_graph(str(output_path))

    webbrowser.open(output_path.as_uri())
    return str(output_path)


def visualize_subgraph(
    graph_obj,
    entities: List[str],
    filename: str = "subgraph.html",
    hops: int = 2,
) -> Optional[str]:
    """Render a subgraph around queried entities and open in browser."""
    subG = graph_obj.get_subgraph(entities, hops=hops)
    if subG.number_of_nodes() == 0:
        return None

    output_path = OUTPUT_DIR / filename
    net = _build_pyvis(subG, f"Subgraph: {', '.join(entities[:3])}", height="650px")
    net.save_graph(str(output_path))

    webbrowser.open(output_path.as_uri())
    return str(output_path)
