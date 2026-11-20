"""Query Context7 through its MCP endpoint (streamable HTTP).

Why this exists: the MCP endpoint `https://mcp.context7.com/mcp` is reachable on
this host, while the REST endpoint `https://context7.com/api/v1/...` times out.
This script speaks the MCP JSON-RPC protocol directly so documentation lookups
stay reproducible and can be quoted in dev-notes.

Usage:
    python scripts/context7_mcp.py resolve "pymilvus collection search"
    python scripts/context7_mcp.py docs /milvus-io/pymilvus "create_collection index search" --tokens 4000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

MCP_URL = "https://mcp.context7.com/mcp"
HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
}


def _parse_sse(text: str) -> dict:
    payloads = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    if payloads:
        return json.loads(payloads[-1])
    return json.loads(text)


class Context7Client:
    def __init__(self, timeout: float = 90.0) -> None:
        self._client = httpx.Client(timeout=timeout, follow_redirects=True)
        self._next_id = 0
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "mewhelp-dev", "version": "1.0"},
            },
        )

    def _rpc(self, method: str, params: dict) -> dict:
        self._next_id += 1
        response = self._client.post(
            MCP_URL,
            headers=HEADERS,
            json={"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params},
        )
        response.raise_for_status()
        body = _parse_sse(response.text)
        if "error" in body:
            raise RuntimeError(f"MCP error for {method}: {body['error']}")
        return body.get("result", {})

    def tools(self) -> list[dict]:
        return self._rpc("tools/list", {}).get("tools", [])

    def call(self, name: str, arguments: dict) -> str:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        parts: list[str] = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Context7 MCP query helper")
    sub = parser.add_subparsers(dest="command", required=True)

    resolve = sub.add_parser("resolve", help="resolve a library name to a Context7 id")
    resolve.add_argument("query")
    resolve.add_argument("--library-name", default=None)

    docs = sub.add_parser("docs", help="fetch documentation for a Context7 library id")
    docs.add_argument("library_id")
    docs.add_argument("query")
    docs.add_argument("--tokens", type=int, default=4000)

    sub.add_parser("tools", help="list available MCP tools")

    args = parser.parse_args()
    client = Context7Client()

    if args.command == "tools":
        for tool in client.tools():
            print(f"- {tool['name']}")
        return 0

    if args.command == "resolve":
        arguments = {"query": args.query}
        if args.library_name:
            arguments["libraryName"] = args.library_name
        print(client.call("resolve-library-id", arguments))
        return 0

    print(
        client.call(
            "query-docs",
            {"libraryId": args.library_id, "query": args.query},
        )
    )
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
