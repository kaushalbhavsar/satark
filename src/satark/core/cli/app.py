"""SATARK command-line interface built with Typer and Rich."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from satark import __version__
from satark.core.config import load_settings
from satark.core.engine import AnalysisEngine
from satark.core.plugin import PluginContext
from satark.plugins import builtin_plugins, create_plugin
from satark.scoring.explainability import why_malicious
from satark.scoring.prioritization import prioritize

app = typer.Typer(
    name="satark",
    help="SATARK — Scalable Automated Technology for Analysis and Ranking of Known Threats",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """SATARK security analytics CLI."""


@app.command()
def version() -> None:
    """Show the SATARK version."""
    console.print(f"satark {__version__}")


@app.command("list-plugins")
def list_plugins() -> None:
    """List built-in analytics plugins."""
    table = Table(title="Built-in Plugins")
    table.add_column("Name")
    table.add_column("Domain")
    table.add_column("Status")
    table.add_column("Description")
    for name in builtin_plugins():
        plugin = create_plugin(name)
        status = "experimental" if plugin.meta.experimental else "supported"
        table.add_row(plugin.meta.name, plugin.meta.domain, status, plugin.meta.description)
    console.print(table)


@app.command()
def analyze(
    plugin: Annotated[str, typer.Option("--plugin", "-p", help="Plugin to run")] = "insider",
    data: Annotated[
        Path | None,
        typer.Option(
            "--data",
            "-d",
            exists=True,
            dir_okay=False,
            help="CSV, JSON, or JSONL of raw records",
        ),
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            "-t",
            min=0.0,
            max=1.0,
            help="Elevated risk threshold [default: SATARK_RISK_THRESHOLD or 0.7]",
        ),
    ] = None,
    explain: Annotated[
        bool, typer.Option("--explain/--no-explain", help="Print why-malicious answers")
    ] = True,
) -> None:
    """Run analysis with a plugin against optional input data."""
    if plugin not in builtin_plugins():
        available = ", ".join(builtin_plugins())
        raise typer.BadParameter(
            f"Unknown plugin '{plugin}'. Available: {available}", param_hint="--plugin"
        )
    settings = load_settings() if threshold is None else load_settings(risk_threshold=threshold)
    engine = AnalysisEngine(plugins=[create_plugin(plugin)], settings=settings)

    meta = engine.get_plugin(plugin).meta
    if meta.experimental:
        console.print(
            f"[yellow]'{plugin}' is experimental: it only matches pre-tagged events.[/yellow]"
        )

    if data is None:
        console.print("[yellow]No data provided; showing plugin metadata only.[/yellow]")
        console.print(f"{meta.name} v{meta.version} — {meta.description}")
        raise typer.Exit(code=0)

    context = PluginContext(config={"data_path": str(data)})
    try:
        events = engine.ingest_raw(plugin, _load_records(data), context)
        result = engine.analyze(plugin_name=plugin, events=events, context=context)
    except ValueError as exc:  # includes JSON decoding and event validation errors
        raise typer.BadParameter(f"Could not read {data}: {exc}", param_hint="--data") from exc
    findings = prioritize(result.findings)

    table = Table(title=f"Findings ({plugin})")
    table.add_column("Title")
    table.add_column("Severity")
    table.add_column("Risk")
    table.add_column("Confidence")
    for finding in findings:
        table.add_row(
            finding.detection.title,
            finding.detection.severity.value,
            f"{finding.score.value:.2f}",
            f"{finding.score.confidence:.2f}",
        )
    console.print(table)
    console.print(
        f"Processed {result.events_processed} events; "
        f"{len(result.elevated)} elevated (threshold={settings.risk_threshold:g})."
    )

    if explain:
        for finding in findings:
            console.print(f"\n[bold]{finding.detection.title}[/bold]")
            console.print(why_malicious(finding.detection, finding.score))
            console.print(finding.explanation)


@app.command()
def scan(
    path: Annotated[
        Path, typer.Argument(exists=True, help="Log file, or a folder to search for logs")
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", dir_okay=False, help="Where to write the HTML report")
    ] = Path("satark-report.html"),
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            "-t",
            min=0.0,
            max=1.0,
            help="Elevated risk threshold [default: SATARK_RISK_THRESHOLD or 0.7]",
        ),
    ] = None,
    policy: Annotated[
        Path | None,
        typer.Option(
            "--policy", "-p", exists=True, dir_okay=False, help="TOML file with risk scores"
        ),
    ] = None,
) -> None:
    """Find people with unusual activity in local logs and write an HTML report."""
    from satark.plugins.insider.event_risk import load_policy
    from satark.scan import scan as run_scan
    from satark.scan.report import render_report

    settings = load_settings() if threshold is None else load_settings(risk_threshold=threshold)
    try:
        risk_policy = load_policy(policy) if policy else None
    except (OSError, ValueError) as exc:  # includes TOML and validation errors
        raise typer.BadParameter(str(exc), param_hint="--policy") from exc
    result = run_scan(path, settings, risk_policy)

    for source in result.files:
        if source.problem:
            lost = f"{source.skipped:,} of {source.records:,} records skipped; "
            console.print(
                f"[yellow]{_safe(source.path)}:[/yellow] "
                f"{lost if source.skipped else ''}{_safe(source.problem)}"
            )
    if not result.events:
        console.print(f"[red]No usable events found in {_safe(path)}.[/red]")
        raise typer.Exit(code=1)

    if result.people:
        table = Table(title="People with unusual activity")
        for column in ("Person", "Risk", "Main reason", "From (UTC)"):
            table.add_column(column)
        for person in result.people[:10]:
            when, why = person.reason
            table.add_row(
                _safe(person.name),
                f"{person.risk:.2f}" + (" elevated" if person.elevated else ""),
                _safe(why),
                f"{when:%Y-%m-%d %H:%M}",
            )
        console.print(table)
        if len(result.people) > 10:
            console.print(f"...and {len(result.people) - 10} more in the report.")
    else:
        console.print("[green]No unusual activity found.[/green]")
    console.print(
        f"Analyzed {result.events:,} events for {result.people_seen:,} "
        f"{'person' if result.people_seen == 1 else 'people'}."
    )
    if result.people_without_history:
        console.print(
            f"{result.people_without_history:,} had only one active hour, "
            "so there was nothing to compare it with."
        )
    try:
        output.write_text(render_report(result), encoding="utf-8")
    except OSError as exc:
        raise typer.BadParameter(f"Cannot write report: {exc}", param_hint="--output") from exc
    console.print(f"Report: {_safe(output)}")


@app.command()
def generate(
    output: Annotated[Path, typer.Argument(help="New or empty folder for the dataset")],
    users: Annotated[int, typer.Option(min=7, help="Number of people to simulate")] = 20,
    days: Annotated[int, typer.Option(min=21, help="Number of calendar days")] = 60,
    seed: Annotated[int, typer.Option(help="The same seed gives the same dataset")] = 1,
) -> None:
    """Generate synthetic host agent logs with labelled insider scenarios."""
    from satark.synthetic import generate as run_generate
    from satark.synthetic import write_dataset

    dataset = run_generate(users=users, days=days, seed=seed)
    try:
        write_dataset(dataset, output)
    except OSError as exc:
        raise typer.BadParameter(str(exc), param_hint="OUTPUT") from exc
    console.print(
        f"Wrote {len(dataset.activities):,} synthetic activities for {users} people "
        f"to {_safe(output / 'logs')}, and the answers to {_safe(output / 'labels.csv')}."
    )


def _safe(value: object) -> str:
    """Make log-controlled text safe to print: no Rich markup or terminal escapes."""
    return escape(
        "".join(c if c.isprintable() else "\N{REPLACEMENT CHARACTER}" for c in str(value))
    )


@app.command()
def explain_finding(
    path: Annotated[Path, typer.Argument(help="JSON file containing a Finding dump")],
) -> None:
    """Print an explainability report for a serialized finding."""
    from satark.core.models.finding import Finding

    finding = Finding.model_validate_json(path.read_text(encoding="utf-8"))
    console.print(why_malicious(finding.detection, finding.score))
    console.print(finding.explanation)


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
        msg = "JSON input must be a list of records"
        raise typer.BadParameter(msg)
    # Default: CSV
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    app()
