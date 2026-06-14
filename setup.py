"""
setup.py -- One-shot bootstrap script for the Startup Funding Explorer
Runs: DB seeding -> NetworkX graph build -> ChromaDB vector index
"""

import sys
from rich.console import Console
from rich.panel import Panel

console = Console()


def main():
    console.print(Panel.fit(
        "[bold cyan]** Startup Funding Explorer -- Setup **[/bold cyan]\n"
        "[dim]Initialising SQLite + NetworkX + ChromaDB[/dim]",
        border_style="cyan"
    ))

    # Step 1: Seed SQLite
    console.print("\n[bold]Step 1/3[/bold] Seeding SQLite database...")
    try:
        from db.seed import seed
        stats = seed()
        console.print(
            f"  [green]OK[/green] Database created: "
            f"{stats['startups']} startups, "
            f"{stats['investors']} investors, "
            f"{stats['funding_rounds']} rounds, "
            f"{stats['investments']} investments"
        )
    except Exception as e:
        console.print(f"  [red]FAILED:[/red] {e}")
        sys.exit(1)

    # Step 2: Build NetworkX graph
    console.print("\n[bold]Step 2/3[/bold] Building NetworkX knowledge graph...")
    try:
        from graph.knowledge_graph import get_graph
        kg = get_graph()
        gstats = kg.get_graph_stats()
        console.print(
            f"  [green]OK[/green] Graph built: "
            f"{gstats['total_nodes']} nodes, "
            f"{gstats['total_edges']} edges"
        )
        for ntype, count in gstats["node_types"].items():
            console.print(f"      {ntype}: {count}")
    except Exception as e:
        console.print(f"  [red]FAILED:[/red] {e}")
        sys.exit(1)

    # Step 3: Build ChromaDB vector index
    console.print("\n[bold]Step 3/3[/bold] Building ChromaDB vector index (model download ~90MB on first run)...")
    try:
        from rag.retriever import build_vector_index
        n_docs = build_vector_index()
        console.print(f"  [green]OK[/green] Vector index: {n_docs} funding events embedded")
    except Exception as e:
        console.print(f"  [red]FAILED:[/red] {e}")
        sys.exit(1)

    # Done
    console.print(Panel.fit(
        "[bold green]Setup complete![/bold green]\n\n"
        "Run the explorer:\n"
        "  [bold cyan]python app.py[/bold cyan]\n\n"
        "[dim]Make sure your .env file contains GROQ_API_KEY[/dim]",
        border_style="green"
    ))


if __name__ == "__main__":
    main()
