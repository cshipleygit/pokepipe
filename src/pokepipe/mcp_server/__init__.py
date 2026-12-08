"""Read-only MCP server: lets a chat client (e.g. Claude Desktop) ask about the
collection and where each video is in the pipeline.

Layout, from the SDK outwards:
    models.py    typed tool outputs (Pydantic; their JSON schema is what the client sees)
    reader.py    `PipelineReader`: every tool, as a plain method that only reads data/
    registry.py  which reader methods are tools, with descriptions and size limits
    server.py    the only module that imports the `mcp` SDK (optional extra `[mcp]`)
    cli.py       `pokepipe mcp serve | tools | call`

Everything except server.py works, and is tested, without the SDK installed.
"""
