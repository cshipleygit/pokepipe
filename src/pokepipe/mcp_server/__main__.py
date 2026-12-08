"""`python -m pokepipe.mcp_server serve`: the lean entry point for chat-client configs."""

from pokepipe.mcp_server.cli import app

if __name__ == "__main__":
    app(prog_name="pokepipe-mcp")
