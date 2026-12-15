"""
Command-line interface for Job Market AI Assistant.
"""

import argparse
import sys

from rich.console import Console
from rich.table import Table

from .database import JobDatabase
from .embeddings import EmbeddingService, JobVectorIndex
from .ingestion import ingest_sample_data
from .rag import RAGEngine

console = Console()


def cmd_ingest(args):  # noqa: ARG001
    """Ingest sample data into database."""
    console.print("[bold]Ingesting sample data...[/bold]")

    db = JobDatabase()
    count = ingest_sample_data(db)

    console.print(f"[green]✓ Ingested {count} job postings[/green]")
    db.close()


def cmd_query(args):
    """Query the job market using RAG."""
    console.print(f"[bold]Query:[/bold] {args.question}")
    console.print()

    db = JobDatabase()

    # Ensure data is loaded
    if db.count_postings() == 0:
        console.print("[yellow]Loading sample data...[/yellow]")
        ingest_sample_data(db)

    # Build vector index
    console.print("[dim]Building vector index...[/dim]")
    postings = db.get_all_postings()
    embedding_service = EmbeddingService()
    vector_index = JobVectorIndex(embedding_service=embedding_service)
    vector_index.index_postings(postings)

    # Create RAG engine and query
    rag_engine = RAGEngine(db=db, vector_index=vector_index)
    response = rag_engine.query(args.question)

    console.print("[bold]Answer:[/bold]")
    console.print(response.answer)
    console.print()

    if response.sources:
        console.print("[bold]Sources:[/bold]")
        table = Table()
        table.add_column("Title")
        table.add_column("Company")
        table.add_column("Location")

        for job in response.sources[:5]:
            table.add_row(job.title, job.company, job.location)

        console.print(table)

    if response.is_fallback:
        console.print("[dim]Note: Using fallback mode (no LLM API configured)[/dim]")

    db.close()


def cmd_search(args):
    """Search for jobs."""
    console.print(f"[bold]Searching:[/bold] {args.query}")
    console.print()

    db = JobDatabase()

    if db.count_postings() == 0:
        console.print("[yellow]Loading sample data...[/yellow]")
        ingest_sample_data(db)

    # Build vector index
    console.print("[dim]Building vector index...[/dim]")
    postings = db.get_all_postings()
    embedding_service = EmbeddingService()
    vector_index = JobVectorIndex(embedding_service=embedding_service)
    vector_index.index_postings(postings)

    # Search
    results = vector_index.search(args.query, k=args.limit)

    console.print(f"[bold]Found {len(results)} results:[/bold]")
    console.print()

    table = Table()
    table.add_column("Score", width=8)
    table.add_column("Title")
    table.add_column("Company")
    table.add_column("Location")
    table.add_column("Skills")

    for job, score in results:
        table.add_row(
            f"{score:.2f}",
            job.title,
            job.company,
            job.location,
            ", ".join(job.skills[:3]),
        )

    console.print(table)
    db.close()


def cmd_stats(args):  # noqa: ARG001
    """Show database statistics."""
    db = JobDatabase()

    if db.count_postings() == 0:
        console.print("[yellow]No data loaded. Run 'ingest' first.[/yellow]")
        db.close()
        return

    console.print("[bold]Database Statistics[/bold]")
    console.print()

    console.print(f"Total jobs: {db.count_postings()}")
    console.print()

    # Seniority distribution
    console.print("[bold]Seniority Distribution:[/bold]")
    seniority = db.get_seniority_distribution()
    for level, count in seniority.items():
        console.print(f"  {level}: {count}")
    console.print()

    # Top skills
    console.print("[bold]Top Skills:[/bold]")
    skills_df = db.get_skill_statistics()
    for _, row in skills_df.head(10).iterrows():
        console.print(f"  {row['skill']}: {row['count']} ({row['percentage']}%)")

    db.close()


def cmd_serve(args):  # noqa: ARG001
    """Start the API server."""
    console.print("[bold]Starting API server...[/bold]")

    from .api import run_api

    run_api()


def cmd_ui(args):
    """Start the Streamlit UI."""
    import subprocess

    console.print("[bold]Starting Streamlit UI...[/bold]")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/job_market_ai/app.py",
            "--server.port",
            str(args.port),
        ]
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Job Market AI Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest sample data")
    ingest_parser.set_defaults(func=cmd_ingest)

    # Query command
    query_parser = subparsers.add_parser("query", help="Ask a question")
    query_parser.add_argument("question", help="Your question about the job market")
    query_parser.set_defaults(func=cmd_query)

    # Search command
    search_parser = subparsers.add_parser("search", help="Search for jobs")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("-n", "--limit", type=int, default=10, help="Number of results")
    search_parser.set_defaults(func=cmd_search)

    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show statistics")
    stats_parser.set_defaults(func=cmd_stats)

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start API server")
    serve_parser.set_defaults(func=cmd_serve)

    # UI command
    ui_parser = subparsers.add_parser("ui", help="Start Streamlit UI")
    ui_parser.add_argument("-p", "--port", type=int, default=8501, help="Port number")
    ui_parser.set_defaults(func=cmd_ui)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
