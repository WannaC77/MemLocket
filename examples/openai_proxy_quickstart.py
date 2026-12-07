"""Start MemLocket's local OpenAI/Anthropic fail-open proxy.

Usage:
    python openai_proxy_quickstart.py --port 8765  # default: ~/.memlocket/memlocket.db

Point your OpenAI-compatible client at the local base URL and add the optional
X-MemLocket-Vault / X-MemLocket-Cwd / X-MemLocket-Session headers. Every memory
failure is fail-open: the upstream model request still receives its normal answer.
"""
from __future__ import annotations

import argparse
import os

import uvicorn

from memlocket.factory import open_sdk
from memlocket.adapters.proxy import create_proxy_app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=None, help="Override the default ~/.memlocket/memlocket.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--upstream-openai",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com"),
    )
    parser.add_argument("--upstream-anthropic", default=os.environ.get("ANTHROPIC_BASE_URL"))
    parser.add_argument("--pack-timeout-ms", type=int, default=300)
    args = parser.parse_args()

    with open_sdk(args.db) as sdk:
        app = create_proxy_app(
            sdk,
            upstream_openai_base=args.upstream_openai,
            upstream_anthropic_base=args.upstream_anthropic,
            pack_timeout_ms=args.pack_timeout_ms,
        )
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
