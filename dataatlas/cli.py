from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dataatlas.analysis import analyze_text_lengths
from dataatlas.hf import DataAtlasError, fetch_hub_metadata, fetch_viewer_metadata, validate_dataset_id
from dataatlas.models import DatasetReport
from dataatlas.sampling import guess_text_column, load_sample_rows

app = typer.Typer(
    help="DataAtlas: CLI-based Hugging Face dataset intelligence.",
    no_args_is_help=True,
)

console = Console()


@app.command()
def metadata(
    repo_id: str = typer.Argument(..., help="Hugging Face dataset id, e.g. owner/name"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Dataset config/subset"),
    split: Optional[str] = typer.Option(None, "--split", "-s", help="Dataset split"),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON"),
):
    """Fetch Hub and Dataset Viewer metadata."""
    try:
        repo_id = validate_dataset_id(repo_id)
        hub = fetch_hub_metadata(repo_id)

        viewer, warnings, selected_config, selected_split = fetch_viewer_metadata(
            repo_id,
            config=config,
            split=split,
        )

        report = DatasetReport(
            repo_id=repo_id,
            config=selected_config,
            split=selected_split,
            hub=hub,
            viewer=viewer,
            warnings=warnings,
        )

        if json_output:
            console.print_json(report.model_dump_json())
            return

        render_metadata(report)

    except DataAtlasError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


@app.command()
def analyze(
    repo_id: str = typer.Argument(..., help="Hugging Face dataset id, e.g. owner/name"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Dataset config/subset"),
    split: str = typer.Option("train", "--split", "-s", help="Dataset split"),
    max_rows: int = typer.Option(1000, "--max-rows", help="Maximum streamed rows to analyze"),
    tokenizer: str = typer.Option("gpt2", "--tokenizer", help="Tokenizer id"),
    text_column: Optional[str] = typer.Option(None, "--text-column", help="Override text column"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write JSON report to file"),
):
    """Run bounded sample analysis: text column, char length, token length."""
    try:
        repo_id = validate_dataset_id(repo_id)
        hub = fetch_hub_metadata(repo_id)

        viewer, warnings, selected_config, selected_split = fetch_viewer_metadata(
            repo_id,
            config=config,
            split=split,
        )

        rows = load_sample_rows(
            repo_id=repo_id,
            config=selected_config,
            split=selected_split or split,
            max_rows=max_rows,
        )

        selected_text_column = text_column or guess_text_column(rows)

        if selected_text_column is None:
            raise DataAtlasError("Could not infer a text column. Pass --text-column explicitly.")

        text_stats = analyze_text_lengths(
            rows=rows,
            text_column=selected_text_column,
            tokenizer_id=tokenizer,
        )

        report = DatasetReport(
            repo_id=repo_id,
            config=selected_config,
            split=selected_split or split,
            hub=hub,
            viewer=viewer,
            text_stats=text_stats,
            warnings=warnings,
        )

        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            console.print(f"[green]Wrote report:[/green] {output}")

        render_analysis(report)

    except DataAtlasError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc


def render_metadata(report: DatasetReport) -> None:
    console.print(Panel.fit(f"[bold]DataAtlas Metadata[/bold]\n{report.repo_id}"))

    table = Table(title="Hub")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Repo", report.hub.repo_id)
    table.add_row("SHA", report.hub.sha or "unknown")
    table.add_row("Author", report.hub.author or "unknown")
    table.add_row("Downloads", str(report.hub.downloads))
    table.add_row("Likes", str(report.hub.likes))
    console.print(table)

    viewer = Table(title="Dataset Viewer")
    viewer.add_column("Field")
    viewer.add_column("Value")
    viewer.add_row("Valid", str(report.viewer.is_valid))
    viewer.add_row("Configs", ", ".join(report.viewer.configs) or "unknown")
    viewer.add_row("Splits", ", ".join(report.viewer.splits) or "unknown")
    viewer.add_row("Selected config", str(report.config))
    viewer.add_row("Selected split", str(report.split))
    console.print(viewer)

    if report.viewer.features:
        schema = Table(title="Schema")
        schema.add_column("Column")
        schema.add_column("Type")

        for name, dtype in report.viewer.features.items():
            schema.add_row(str(name), json.dumps(dtype)[:120])

        console.print(schema)

    if report.warnings:
        console.print("[yellow]Warnings:[/yellow]")

        for warning in report.warnings:
            console.print(f"- {warning}")


def render_analysis(report: DatasetReport) -> None:
    render_metadata(report)

    if report.text_stats is None:
        return

    stats = report.text_stats

    table = Table(title="Text Length Analysis")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Text column", stats.text_column)
    table.add_row("Rows analyzed", str(stats.rows_analyzed))
    table.add_row("Min chars", str(stats.min_chars))
    table.add_row("Max chars", str(stats.max_chars))
    table.add_row("Mean chars", f"{stats.mean_chars:.2f}" if stats.mean_chars is not None else "unknown")
    table.add_row(
        "Median chars",
        f"{stats.median_chars:.2f}" if stats.median_chars is not None else "unknown",
    )
    table.add_row("Min tokens", str(stats.min_tokens))
    table.add_row("Max tokens", str(stats.max_tokens))
    table.add_row(
        "Mean tokens",
        f"{stats.mean_tokens:.2f}" if stats.mean_tokens is not None else "unknown",
    )
    table.add_row(
        "Median tokens",
        f"{stats.median_tokens:.2f}" if stats.median_tokens is not None else "unknown",
    )
    console.print(table)