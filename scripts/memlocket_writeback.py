#!/usr/bin/env python3
"""Fail-open post-turn writeback bridge for MemLocket.

The DSH host used for this deployment exposes MCP tools but no multi-hook
lifecycle list.  This script is the lightweight, host-agnostic writeback
boundary that an orchestrator may run after a substantive turn:

    python scripts/memlocket_writeback.py \
        --db "$MEMLOCKET_DB" --vault work --session-id "$SESSION_ID" \
        --user-text "..." --assistant-text "..."

Default mode is local-safe: it stages the turn, reinforces active memories
whose registered entities occur in the turn, and grows same-vault/privacy
co-occurrence links.  ``--enable-llm`` opts into the guarded ``ingest_turn``
path (the process must also have a configured LLM key).  ``--memory-id`` is an
explicit reinforcement mode for a memory the user has just confirmed.

Contract: the command always exits 0.  Malformed input, a corrupt/unreachable
database, a timeout, or an internal error is emitted as a JSON diagnostic and
never blocks the host conversation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memlocket.core.ingest import prefilter_turn  # noqa: E402
from memlocket.core.models import utc_now_iso  # noqa: E402
from memlocket.factory import open_sdk  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fail-open MemLocket post-turn writeback")
    parser.add_argument("--db", default=None, help="SQLite database path; defaults to MEMLOCKET_DB")
    parser.add_argument("--vault", default=None, help="Optional vault override")
    parser.add_argument("--cwd", default=None, help="Optional working directory for routing")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--source-msg-id", default="")
    parser.add_argument("--user-text", default="")
    parser.add_argument("--assistant-text", default="")
    parser.add_argument("--memory-id", action="append", default=[], help="Explicit memory id to reinforce")
    parser.add_argument("--weight", type=float, default=1.0, help="Weight for explicit --memory-id reinforcement")
    parser.add_argument("--entity-weight", type=float, default=0.5, help="Weight for automatically matched entity memories")
    parser.add_argument("--entity-limit", type=int, default=5)
    parser.add_argument("--reason", default="writeback:conversation")
    parser.add_argument("--enable-llm", action="store_true", help="Use guarded ingest_turn instead of local fallback")
    parser.add_argument("--use-jieba", action="store_true")
    return parser


def _turn_text(user_text: str, assistant_text: str) -> str:
    parts = []
    if user_text.strip():
        parts.append("USER: " + user_text.strip())
    if assistant_text.strip():
        parts.append("ASSISTANT: " + assistant_text.strip())
    return "\n".join(parts)


def _run(args: argparse.Namespace) -> dict[str, Any]:
    user_text = args.user_text or ""
    assistant_text = args.assistant_text or ""
    if not user_text.strip() and not assistant_text.strip() and not args.memory_id:
        return {"status": "skipped", "reason": "empty"}

    with open_sdk(args.db, use_jieba=args.use_jieba) as sdk:
        query = user_text or assistant_text or "explicit reinforcement"
        route = sdk.router.route(
            query=query,
            vault_id=args.vault,
            cwd=args.cwd,
            session_id=args.session_id,
        )
        vault = route.primary_vault or args.vault or "work"
        if route.is_incognito:
            return {"status": "no_write", "vault": vault, "reason": "router_incognito_gate"}

        if args.memory_id:
            reinforced = [
                sdk.reinforce(memory_id, weight=args.weight, reason=args.reason)
                for memory_id in args.memory_id
            ]
            links = sdk.db.reinforce_cooccurrence_links(args.memory_id) if len(args.memory_id) >= 2 else 0
            return {
                "status": "reinforced",
                "vault": vault,
                "reinforced": reinforced,
                "links_touched": links,
            }

        prefilter = prefilter_turn(user_text, assistant_text)
        if prefilter.action in {"no_write", "skip_noise"}:
            return {"status": prefilter.action, "vault": vault, "reason": prefilter.reason}

        turn = _turn_text(user_text, assistant_text)
        if args.enable_llm:
            result = sdk.ingest_turn(
                user_text=user_text,
                assistant_text=assistant_text,
                vault_id=vault,
                cwd=args.cwd,
                session_id=args.session_id,
                source_msg_id=args.source_msg_id,
            )
            return {
                "status": "ingested",
                "vault": vault,
                "result": result.model_dump(mode="json"),
            }

        staged = sdk.stage(
            turn,
            vault_id=vault,
            source_session=args.session_id or "",
            source_msg_id=args.source_msg_id or "",
        )
        matched_entity_ids = sdk.db.find_matching_entity_ids(turn, [vault])
        hits = sdk.db.entity_search(
            matched_entity_ids,
            limit=max(0, args.entity_limit),
            vault_ids=[vault],
            active_only=True,
            now_iso=utc_now_iso(),
        )
        hits = [memory_id for memory_id in hits if memory_id != staged.memory_id][: max(0, args.entity_limit)]
        mentions = sdk.db.record_memory_mention(hits, weight=args.entity_weight) if hits else 0
        links = sdk.db.reinforce_cooccurrence_links(hits) if len(hits) >= 2 else 0
        return {
            "status": "staged",
            "vault": vault,
            "staged_id": staged.memory_id,
            "matched_entities": len(matched_entity_ids),
            "entity_hits": len(hits),
            "mention_updated": mentions,
            "links_touched": links,
            "llm_enabled": False,
        }


def main(argv: list[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit:
        return 0
    try:
        payload = _run(args)
        print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    except BaseException as exc:  # fail-open boundary: never block the host
        diagnostic = {
            "status": "error",
            "fail_open": True,
            "error": type(exc).__name__,
            "message": str(exc)[:500],
        }
        print(json.dumps(diagnostic, ensure_ascii=False, separators=(",", ":")), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

