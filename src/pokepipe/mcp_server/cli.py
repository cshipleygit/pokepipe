"""`pokepipe mcp ...` — the read-only MCP server for chat clients (Claude Desktop).

Also runnable as `python -m pokepipe.mcp_server ...`, which skips importing the other
stages' CLIs (and torch with them), so a chat client starts the server in well under a
second.
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from pydantic import ValidationError, validate_call
from rich.console import Console

app = typer.Typer(help="Read-only MCP server: ask a chat client about the collection.",
                  no_args_is_help=True)
# stderr: under the stdio transport, stdout belongs to the MCP protocol.
console = Console(stderr=True)

DataDirOpt = typer.Option(None, "--data-dir", help="Data directory (default: DATA_DIR / data/)")


def _reader(data_dir: Path | None):
    from pokepipe.config import get_settings
    from pokepipe.mcp_server.reader import PipelineReader

    s = get_settings()
    if data_dir is not None:
        return PipelineReader(data_dir, inbox=s.watch_inbox)
    return PipelineReader(s.data_dir, inbox=s.inbox_dir)


@app.command()
def serve(
    http: bool = typer.Option(False, "--http", help="Streamable HTTP on 127.0.0.1 "
                              "instead of stdio (for clients that connect to a URL)"),
    port: int = typer.Option(8811, help="Port for --http"),
    data_dir: Path = DataDirOpt,
):
    """Serve the collection and pipeline tools (stdio by default, for Claude Desktop)."""
    from pokepipe.mcp_server import server

    reader = _reader(data_dir)
    if not reader.data_dir.is_dir():  # shows in Claude Desktop's MCP log, not the chat
        console.print(f"warning: data dir {reader.data_dir} doesn't exist; every answer "
                      "will be empty", style="yellow", markup=False)
    if http:
        console.print(f"MCP server on http://127.0.0.1:{port}/mcp (data: {reader.data_dir})")
    try:
        server.serve(reader, "http" if http else "stdio", port)
    except server.SdkMissing as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1) from exc


@app.command()
def tools(data_dir: Path = DataDirOpt):
    """List the tools a chat client sees (works without the MCP SDK)."""
    from pokepipe.mcp_server.registry import tool_specs

    out = Console()
    for spec in tool_specs(_reader(data_dir)):
        out.print(f"[bold]{spec.name}[/] — {spec.title}\n  {spec.description}\n")


def parse_args(pairs: list[str]) -> dict[str, str]:
    """`key=value` pairs, values left as strings for the tool's validation to coerce
    ("5" → 5). Easier to type in PowerShell than a JSON object, whose quotes it mangles."""
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"expected key=value, got {pair!r}")
        out[key.strip()] = value
    return out


@app.command()
def call(
    name: str = typer.Argument(..., help="tool name, see `pokepipe mcp tools`"),
    args: list[str] = typer.Argument(None, help="arguments as key=value, e.g. set_id=sv3pt5"),
    data_dir: Path = DataDirOpt,
):
    """Call one tool and print its JSON result: what the chat client would get."""
    from pokepipe.mcp_server.reader import QueryError
    from pokepipe.mcp_server.registry import tool_specs

    specs = {s.name: s for s in tool_specs(_reader(data_dir))}
    if name not in specs:
        console.print(f"no tool {name!r}; tools: {', '.join(specs)}", style="red")
        raise typer.Exit(1)
    try:
        # validate_call applies the same Annotated limits the SDK puts in the schema.
        result = validate_call(specs[name].fn)(**parse_args(args or []))
    except (ValueError, ValidationError, QueryError) as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1) from exc
    # Card names aren't ASCII (Pokémon, Nidoran♀); a Windows console is cp1252.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    print(result.model_dump_json(indent=2))
