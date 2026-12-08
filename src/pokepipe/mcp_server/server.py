"""SDK glue: the registry's tools on an MCP server, over stdio or local HTTP.

This is the only module that imports the official `mcp` SDK (optional extra:
`pip install -e ".[mcp]"`), so the rest of the package and its tests work without it.

Every tool is annotated read-only, non-destructive, idempotent and closed-world, which
lets clients such as Claude Desktop call them without a confirmation prompt. The
annotations are hints a client trusts; the guarantee is the reader itself (see
reader.py) and the test that runs every tool against a data dir and diffs it.
"""

from __future__ import annotations

import functools
import logging
import sys
from collections.abc import Callable
from typing import Any, Literal

from pokepipe.mcp_server.reader import PipelineReader, QueryError
from pokepipe.mcp_server.registry import SERVER_INSTRUCTIONS, ToolSpec, tool_specs

HTTP_HOST = "127.0.0.1"  # never another interface: the data is the user's own
HTTP_PORT = 8811
INSTALL_HINT = 'the MCP SDK is not installed: pip install -e ".[mcp]"'


class SdkMissing(RuntimeError):
    pass


def _sdk():
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise SdkMissing(INSTALL_HINT) from exc
    return MCPServer, ToolError, ToolAnnotations


def _expected_errors_as_tool_errors(fn: Callable[..., Any], tool_error: type[Exception]):
    """A QueryError ("no set 'xyz', cached sets: ...") is an answer for the model, not
    a server fault: re-raise it as the SDK's ToolError so it is returned as an error
    result without a traceback in the log. `functools.wraps` keeps the signature the SDK
    builds the input schema from."""

    @functools.wraps(fn)
    def tool(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except QueryError as exc:
            raise tool_error(str(exc)) from exc

    return tool


def build_server(reader: PipelineReader, specs: list[ToolSpec] | None = None):
    """An `MCPServer` with every registered tool. Refuses a spec not marked read-only,
    so a write tool can't be exposed by flipping one flag in the registry."""
    MCPServer, ToolError, ToolAnnotations = _sdk()
    from pokepipe import __version__

    server = MCPServer(name="pokepipe", title="pokepipe collection & pipeline",
                       instructions=SERVER_INSTRUCTIONS, version=__version__)
    for spec in specs if specs is not None else tool_specs(reader):
        if not spec.read_only:
            raise ValueError(f"tool {spec.name!r} is not read-only; this server only reads")
        server.add_tool(
            _expected_errors_as_tool_errors(spec.fn, ToolError),
            name=spec.name, title=spec.title, description=spec.description,
            annotations=ToolAnnotations(
                title=spec.title, read_only_hint=True, destructive_hint=False,
                idempotent_hint=True, open_world_hint=False,
            ),
        )
    return server


def serve(reader: PipelineReader, transport: Literal["stdio", "http"] = "stdio",
          port: int = HTTP_PORT) -> None:
    """Run until the client disconnects (stdio) or Ctrl+C (http).

    stdio: stdout carries the protocol, so logging goes to stderr (Claude Desktop shows
    it in its MCP log). http: streamable HTTP at http://127.0.0.1:<port>/mcp, with the
    SDK's DNS-rebinding guard limited to loopback Host/Origin headers.
    """
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    server = build_server(reader)
    if transport == "stdio":
        server.run("stdio")
        return
    from mcp.server.transport_security import TransportSecuritySettings

    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[f"{HTTP_HOST}:*", "localhost:*"],
        allowed_origins=[f"http://{HTTP_HOST}:*", "http://localhost:*"],
    )
    server.run("streamable-http", host=HTTP_HOST, port=port, transport_security=security)
