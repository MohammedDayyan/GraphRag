"""
app.py -- Startup Funding Explorer: GraphRAG + NetworkX + Groq
Interactive CLI combining Phase 1 (SQLite), Phase 2 (NetworkX), Phase 3 (GraphRAG)
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich.prompt import Prompt, Confirm
from rich import box
from rich.markup import escape

# Force UTF-8 output on Windows
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

console = Console(force_terminal=True)

BANNER = """
[bold cyan]
  ____  _             _              _____ _   _ _   _ 
 / ___|| |_ __ _ _ __| |_ _   _ _ _|  ___| | | | \\ | |
 \\___ \\| __/ _` | '__| __| | | | '_ \\ |_  | | | |  \\| |
  ___) | || (_| | |  | |_| |_| | |_) |  _| | |_| | |\\  |
 |____/ \\__\\__,_|_|   \\__|\\__,_| .__/|_|   \\___/|_| \\_|
                                |_|                      
[/bold cyan]
[bold yellow]  Startup Funding Knowledge Graph Explorer[/bold yellow]
[dim]  GraphRAG (ChromaDB) + Knowledge Graph (NetworkX) + SQL (SQLite) + LLM (Groq)[/dim]
"""

HELP_TEXT = """
[bold]Commands:[/bold]
  [cyan]<question>[/cyan]   -- Ask anything about Indian startup funding
  [cyan]graph[/cyan]        -- Visualize the full knowledge graph in browser
  [cyan]stats[/cyan]        -- Show database and graph statistics
  [cyan]sectors[/cyan]      -- List all sectors in the dataset
  [cyan]help[/cyan]         -- Show this help
  [cyan]quit[/cyan]         -- Exit

[bold]Example questions:[/bold]
  * Which AI startups raised Series A in 2023?
  * Who are the top 5 investors in FinTech?
  * Show the funding journey of Zepto
  * Which startups did Tiger Global invest in?
  * Compare EdTech funding in 2020 vs 2021
  * Which cities attracted the most EV investment?
  * Find startups that share investors with CRED
"""


def check_setup() -> bool:
    """Verify the database exists."""
    db_path = Path("db/database.db")
    if not db_path.exists():
        console.print(Panel(
            "[red]Database not found![/red]\n\n"
            "Run setup first:\n"
            "  [bold cyan]python setup.py[/bold cyan]",
            title="Setup Required",
            border_style="red"
        ))
        return False
    return True


def show_stats():
    """Display database and graph statistics."""
    from query_engine import get_db_stats, get_all_sectors
    from graph.knowledge_graph import get_graph

    db_stats = get_db_stats()
    kg = get_graph()
    g_stats = kg.get_graph_stats()
    sectors = get_all_sectors()

    # DB stats table
    db_table = Table(title="Database Statistics", box=box.ROUNDED, border_style="cyan")
    db_table.add_column("Table", style="bold")
    db_table.add_column("Records", justify="right", style="green")
    for k, v in db_stats.items():
        db_table.add_row(k.replace("_", " ").title(), str(v))
    console.print(db_table)

    # Graph stats table
    g_table = Table(title="Knowledge Graph Statistics", box=box.ROUNDED, border_style="magenta")
    g_table.add_column("Metric", style="bold")
    g_table.add_column("Value", justify="right", style="yellow")
    g_table.add_row("Total Nodes", str(g_stats["total_nodes"]))
    g_table.add_row("Total Edges", str(g_stats["total_edges"]))
    for ntype, count in g_stats["node_types"].items():
        g_table.add_row(f"  {ntype.title()} nodes", str(count))
    for rel, count in g_stats["edge_types"].items():
        g_table.add_row(f"  {rel} edges", str(count))
    console.print(g_table)

    # Sectors
    s_table = Table(title="Sectors", box=box.SIMPLE, border_style="dim")
    s_table.add_column("Sector", style="yellow")
    for sector in sectors:
        s_table.add_row(sector)
    console.print(s_table)


def format_results_table(rows: List[Dict[str, Any]]) -> Table | None:
    """Render SQL results as a rich Table."""
    if not rows:
        return None
    if "error" in rows[0]:
        console.print(f"[red]SQL Error:[/red] {rows[0]['error']}")
        return None

    table = Table(box=box.ROUNDED, border_style="dim", show_lines=False)
    headers = list(rows[0].keys())

    MONEY_COLS = {"amount_usd", "total_raised", "amount"}
    for h in headers:
        if h.lower() in MONEY_COLS:
            table.add_column(h.replace("_", " ").title(), justify="right", style="green")
        elif h.lower() in {"startup", "name", "startup_name"}:
            table.add_column(h.replace("_", " ").title(), style="bold cyan")
        elif h.lower() in {"investor", "investor_name", "investors"}:
            table.add_column(h.replace("_", " ").title(), style="green")
        elif h.lower() in {"year", "round_year", "founding_year"}:
            table.add_column(h.replace("_", " ").title(), justify="center", style="yellow")
        else:
            table.add_column(h.replace("_", " ").title())

    for row in rows:
        cells = []
        for h in headers:
            val = row[h]
            if val is None:
                cells.append("[dim]--[/dim]")
            elif h.lower() in MONEY_COLS and isinstance(val, (int, float)):
                if val >= 1_000_000_000:
                    cells.append(f"${val/1e9:.2f}B")
                elif val >= 1_000_000:
                    cells.append(f"${val/1e6:.1f}M")
                else:
                    cells.append(f"${val:,.0f}")
            else:
                cells.append(str(val))
        table.add_row(*cells)

    return table


def run_query_flow(question: str, retriever, kg, visualizer_mod):
    """Execute the full GraphRAG -> SQL -> Explain -> Visualize pipeline."""
    from groq_client import nl_to_sql, graphrag_answer
    from query_engine import run_query, SCHEMA_CONTEXT

    console.print()
    console.rule(f"[bold cyan]Query:[/bold cyan] {escape(question)}", style="cyan")

    # Step 1: GraphRAG Retrieval
    with console.status("[bold yellow]Retrieving context (vector + graph)...[/bold yellow]"):
        context = retriever.retrieve(question)

    entities = context["entities"]
    if entities:
        entity_str = "  ".join(f"[cyan]{escape(e)}[/cyan]" for e in entities[:8])
        console.print(f"\n[dim]Entities found:[/dim] {entity_str}")

    # Step 2: NL to SQL
    with console.status("[bold yellow]Groq: generating SQL...[/bold yellow]"):
        sql = nl_to_sql(question, SCHEMA_CONTEXT, context["graph_context"])

    console.print(Panel(
        f"[bold green]{escape(sql)}[/bold green]",
        title="[dim]Generated SQL[/dim]",
        border_style="dim",
        padding=(0, 1),
    ))

    # Step 3: Execute SQL
    with console.status("[bold yellow]Executing SQL on SQLite...[/bold yellow]"):
        rows = run_query(sql)

    n_results = len(rows) if rows and "error" not in rows[0] else 0
    console.print(f"[dim]Returned {n_results} result(s)[/dim]\n")

    result_table = format_results_table(rows)
    if result_table:
        console.print(result_table)

    # Step 4: GraphRAG Answer
    with console.status("[bold yellow]Groq: synthesizing GraphRAG answer...[/bold yellow]"):
        answer = graphrag_answer(
            question=question,
            sql=sql,
            sql_rows=rows,
            graph_context=context["graph_context"],
            vector_context=context["vector_context"],
        )

    console.print()
    console.print(Panel(
        f"[white]{escape(answer)}[/white]",
        title="[bold green]Groq GraphRAG Answer[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))

    # Step 5: Show vector context
    if context["vector_results"]:
        vector_table = Table(
            title="[dim]Semantic Context (ChromaDB top hits)[/dim]",
            box=box.SIMPLE,
            show_header=True,
            border_style="dim",
        )
        vector_table.add_column("Similarity", justify="center", style="yellow", width=10)
        vector_table.add_column("Category", style="magenta", width=18)
        vector_table.add_column("Entity", style="bold cyan", width=25)
        vector_table.add_column("Key Details", style="dim")

        for hit in context["vector_results"][:5]:
            m = hit["metadata"]
            doc_type = m.get("doc_type", "funding_round")
            sim = f"{hit['similarity']:.2f}"

            if doc_type == "funding_round":
                category = "Funding Round"
                entity = m.get("startup", "")
                amt = float(m.get("amount_usd", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                details = f"{m.get('stage','')} | {amt_str} ({m.get('year','')}) | Investors: {m.get('investors','')}"

            elif doc_type == "investor":
                category = "Investor Profile"
                entity = m.get("name", "")
                amt = float(m.get("total_amount", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                details = f"{m.get('type','')} | Rounds: {m.get('num_rounds','')} | Total: {amt_str} | Startups: {m.get('startups','')}"

            elif doc_type == "startup":
                category = "Startup Profile"
                entity = m.get("name", "")
                amt = float(m.get("total_raised", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                details = f"{m.get('sector','')} | {m.get('city','')} | Raised: {amt_str} | Investors: {m.get('investors','')}"

            elif doc_type == "sector":
                category = "Sector Summary"
                entity = m.get("sector", "")
                amt = float(m.get("total_funding", 0))
                amt_str = f"${amt/1e6:.1f}M" if amt >= 1e6 else f"${amt:,.0f}"
                details = f"Startups: {m.get('num_startups','')} | Rounds: {m.get('num_rounds','')} | Total: {amt_str}"

            elif doc_type == "global_summary":
                category = "Global Summary"
                entity = "Ecosystem Overview"
                amt = float(m.get("total_funding", 0))
                amt_str = f"${amt/1e9:.2f}B" if amt >= 1e9 else f"${amt/1e6:.1f}M"
                details = f"{m.get('total_startups','')} startups | {m.get('total_investors','')} investors | {m.get('total_rounds','')} rounds | Total funding: {amt_str}"

            else:
                category = "Unknown"
                entity = ""
                details = str(m)

            # Cap details string to prevent ugly line wrapping in narrow terminals
            capped_details = details[:80] + "..." if len(details) > 83 else details
            vector_table.add_row(
                sim,
                category,
                entity,
                capped_details
            )
        console.print(vector_table)

    # Step 6: Graph visualization
    if entities and Confirm.ask("\n[cyan]Open subgraph visualization in browser?[/cyan]", default=False):
        with console.status("Rendering graph..."):
            path = visualizer_mod.visualize_subgraph(kg, entities[:6], hops=2)
        if path:
            console.print(f"[green]Graph saved:[/green] {path}")
        else:
            console.print("[yellow]No matching nodes found in graph.[/yellow]")

    console.print()


def main():
    if not check_setup():
        sys.exit(1)

    console.print(BANNER)

    # Load components
    with console.status("[bold]Loading components...[/bold]"):
        from rag.retriever import GraphRAGRetriever
        from graph.knowledge_graph import get_graph
        import graph.visualizer as visualizer_mod

        retriever = GraphRAGRetriever()
        kg = get_graph()

    g_stats = kg.get_graph_stats()
    console.print(Panel(
        f"[green]OK[/green] Knowledge Graph: [bold]{g_stats['total_nodes']}[/bold] nodes, "
        f"[bold]{g_stats['total_edges']}[/bold] edges\n"
        f"[green]OK[/green] Components: SQLite + NetworkX + ChromaDB + Groq (llama3-70b)\n\n"
        f"[dim]Type [bold]help[/bold] for commands or ask a question to begin.[/dim]",
        title="[bold cyan]System Ready[/bold cyan]",
        border_style="cyan",
    ))

    # Main REPL loop
    while True:
        try:
            console.print()
            question = Prompt.ask("[bold cyan]?[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not question:
            continue

        cmd = question.lower()

        if cmd in {"quit", "exit", "q", "bye"}:
            console.print("\n[bold cyan]Goodbye![/bold cyan]\n")
            break

        elif cmd == "help":
            console.print(Panel(HELP_TEXT, title="Help", border_style="dim"))

        elif cmd == "stats":
            show_stats()

        elif cmd == "sectors":
            from query_engine import get_all_sectors
            sectors = get_all_sectors()
            table = Table(title="Sectors in Dataset", box=box.SIMPLE)
            table.add_column("Sector", style="yellow")
            for s in sectors:
                table.add_row(s)
            console.print(table)

        elif cmd == "graph":
            with console.status("Rendering full knowledge graph..."):
                path = visualizer_mod.visualize_full_graph(kg)
            console.print(f"[green]Full graph saved:[/green] {path}")

        else:
            try:
                run_query_flow(question, retriever, kg, visualizer_mod)
            except Exception as e:
                console.print(f"\n[red]Error:[/red] {escape(str(e))}")
                console.print("[dim]Check your GROQ_API_KEY in .env and try again.[/dim]")


if __name__ == "__main__":
    main()
