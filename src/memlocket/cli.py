"""Unified ``memlocket`` command line entry point."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Sequence

from memlocket import MemLocket
from memlocket.adapters.hooks_cli import run_hook_safe
from memlocket.factory import open_sdk
from memlocket.paths import default_db_path
from memlocket.ui.inspector import render_inspector_html


def _default_db() -> str:
    """Resolve the one shared default database path."""
    return str(default_db_path())


def _vault_stats_with_vectors(sdk: MemLocket) -> list[dict[str, Any]]:
    rows = sdk.db.vault_stats()
    vector_ids: set[str] = set()
    if sdk.vector_index is not None and hasattr(sdk.vector_index, "ids"):
        try:
            vector_ids = set(sdk.vector_index.ids())  # type: ignore[attr-defined]
        except Exception:
            vector_ids = set()
    for row in rows:
        active_ids = sdk.db.get_active_memory_ids([str(row["vault_id"])])
        row["vector_count"] = len(active_ids & vector_ids)
    return rows


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _add_db_option(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS on subparsers prevents a later default from overwriting a
    # global --db supplied before the subcommand.
    parser.add_argument(
        "--db", "--db-path",
        default=argparse.SUPPRESS,
        help="SQLite database path (default: $MEMLOCKET_DB or ~/.memlocket/memlocket.db)",
    )
    parser.add_argument(
        "--use-jieba",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable optional jieba tokenization (or set MEMLOCKET_USE_JIEBA=1)",
    )


def _stdin_timeout_seconds() -> float:
    raw = os.environ.get("MEMLOCKET_STDIN_TIMEOUT_MS")
    try:
        value = float(raw) / 1000.0 if raw else 0.2
    except (TypeError, ValueError):
        value = 0.2
    return max(0.05, min(value, 2.0))



def _try_nonblocking_fd_read(fd: int, timeout: float | None = None) -> bytes | None:
    """Non-blocking OS-level stdin probe that never locks _io.BufferedReader in a daemon thread.

    Returns bytes if handled at OS fd level, or None to fall back to stream read.
    """
    import time
    timeout = _stdin_timeout_seconds() if timeout is None else timeout

    if os.name == "nt":
        try:
            import ctypes
            import msvcrt

            handle = msvcrt.get_osfhandle(fd)
            kernel32 = ctypes.windll.kernel32
            file_type = kernel32.GetFileType(ctypes.c_void_p(handle)) & 0x7FFF
            if file_type == 1:  # FILE_TYPE_DISK (redirected file: never blocks)
                chunks: list[bytes] = []
                while True:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                return b"".join(chunks)
            if file_type == 3:  # FILE_TYPE_PIPE (PeekNamedPipe without locking BufferedReader)
                avail = ctypes.c_ulong(0)
                initial_deadline = time.monotonic() + max(0.005, float(timeout))
                quiet_deadline: float | None = None
                collected: list[bytes] = []
                while True:
                    ok = kernel32.PeekNamedPipe(
                        ctypes.c_void_p(handle),
                        None,
                        0,
                        None,
                        ctypes.byref(avail),
                        None,
                    )
                    if not ok:
                        break  # Closed/broken pipe = EOF
                    if avail.value > 0:
                        data = os.read(fd, min(avail.value, 65536))
                        if not data:
                            break
                        collected.append(data)
                        quiet_deadline = time.monotonic() + 0.075
                        continue
                    now = time.monotonic()
                    if collected:
                        if quiet_deadline is not None and now >= quiet_deadline:
                            break
                    elif now >= initial_deadline:
                        break
                    time.sleep(0.005)
                return b"".join(collected)
            return b""  # FILE_TYPE_CHAR / unknown console
        except Exception:
            return None
    else:
        try:
            import select

            ready, _, _ = select.select([fd], [], [], max(0.005, float(timeout)))
            if not ready:
                return b""
            chunks: list[bytes] = []
            quiet_deadline: float | None = None
            while True:
                r, _, _ = select.select([fd], [], [], 0.005)
                if r:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    quiet_deadline = time.monotonic() + 0.075
                    continue
                if quiet_deadline is not None and time.monotonic() >= quiet_deadline:
                    break
            return b"".join(chunks)
        except Exception:
            return None


def _read_stream_with_timeout(source: Any, timeout: float | None = None) -> Any:
    """Read a non-OS stdin-like test stream without ever waiting indefinitely for EOF."""
    timeout = _stdin_timeout_seconds() if timeout is None else timeout
    result: list[Any] = []
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            result.append(source.read())
        except BaseException as exc:  # daemon worker: report via local box only
            errors.append(exc)

    worker = threading.Thread(target=_reader, name="memlocket-stdin-read", daemon=True)
    try:
        worker.start()
        worker.join(max(0.001, float(timeout)))
    except Exception:
        return b""
    if worker.is_alive() or errors:
        return b""
    if not result:
        return b""
    return result[0]


def _read_stdin_bytes() -> bytes:
    """Best-effort non-blocking stdin read for fail-open lifecycle hooks.

    Uses OS-level non-blocking fd probing (PeekNamedPipe on Windows, select on POSIX)
    for real pipes so no daemon thread ever holds CPython's BufferedReader C lock at
    interpreter shutdown; falls back to bounded timeout read for in-memory test streams.
    """
    try:
        stream = sys.stdin
        if stream is None:
            return b""
        if hasattr(stream, "isatty") and stream.isatty():
            return b""
        fileno = getattr(stream, "fileno", None)
        if callable(fileno):
            try:
                fd = fileno()
                probed = _try_nonblocking_fd_read(fd)
                if probed is not None:
                    return probed
            except Exception:
                pass
        source = getattr(stream, "buffer", None) or stream
        data = _read_stream_with_timeout(source)
        if isinstance(data, bytes):
            return data
        if isinstance(data, bytearray):
            return bytes(data)
        if data is None:
            return b""
        return str(data).encode("utf-8")
    except Exception:
        return b""


def _read_stdin_text() -> str:
    return _read_stdin_bytes().decode("utf-8-sig", errors="replace")

def _print_json(value: Any) -> None:
    if hasattr(value, "model_dump_json"):
        text = value.model_dump_json(indent=2)
    else:
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    print(text)


def _write_text_file(path: str | Path, text: str) -> None:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memlocket",
        description="Local-first, Vault-isolated, auditable agent memory.",
    )
    parser.add_argument("--db", "--db-path", default=_default_db(), help="SQLite database path")
    parser.add_argument(
        "--use-jieba",
        action="store_true",
        default=_parse_bool(os.environ.get("MEMLOCKET_USE_JIEBA")),
        help="Enable optional jieba tokenization",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- lifecycle hooks -------------------------------------------------
    hook = sub.add_parser("hook", help="Run a lifecycle hook")
    hook.add_argument("action", choices=["session-start", "prompt-submit", "stop"])
    hook.add_argument("text", nargs="?", help="Optional prompt/turn text")
    hook.add_argument("--user-text")
    hook.add_argument("--assistant-text", default="")
    hook.add_argument("--cwd")
    hook.add_argument("--vault", "--vault-id", dest="vault_id")
    hook.add_argument("--session", "--session-id", dest="session_id")
    hook.add_argument("--source-msg-id", default="")
    hook.add_argument("--format", "--output-format", dest="output_format", choices=["text", "json"], default=None)
    hook.add_argument("--mixed-secondary")
    hook.add_argument("--transcript-path")
    hook.add_argument("--enable-llm", action="store_true")
    _add_db_option(hook)

    # ---- servers ---------------------------------------------------------
    serve_mcp = sub.add_parser("serve-mcp", help="Serve standard MCP JSON-RPC over stdio")
    serve_mcp.add_argument("--vault", "--default-vault", dest="vault_id", default="work")
    _add_db_option(serve_mcp)

    serve_proxy = sub.add_parser("serve-proxy", help="Serve the OpenAI/Anthropic local proxy")
    serve_proxy.add_argument("--host", default="127.0.0.1")
    serve_proxy.add_argument("--port", type=int, default=8765)
    serve_proxy.add_argument(
        "--upstream-openai",
        default=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com",
    )
    serve_proxy.add_argument("--upstream-anthropic", default=os.environ.get("ANTHROPIC_BASE_URL"))
    serve_proxy.add_argument("--pack-timeout-ms", type=int, default=300)
    serve_proxy.add_argument("--enable-background-ingest", action="store_true")
    _add_db_option(serve_proxy)

    serve_rest = sub.add_parser("serve-rest", help="Serve the REST adapter and inspector")
    serve_rest.add_argument("--host", default="127.0.0.1")
    serve_rest.add_argument("--port", type=int, default=8766)
    serve_rest.add_argument("--no-inspector", action="store_true")
    _add_db_option(serve_rest)

    inspector = sub.add_parser("inspector", help="Launch or export the offline inspector")
    inspector.add_argument("--host", default="127.0.0.1")
    inspector.add_argument("--port", type=int, default=8766)
    inspector.add_argument("--no-browser", action="store_true")
    inspector.add_argument("--html-out", help="Write the self-contained HTML and exit")
    _add_db_option(inspector)

    # ---- direct SDK operations ------------------------------------------
    pack = sub.add_parser("pack", help="Build and print a ContextPack")
    pack.add_argument("query", nargs="?")
    pack.add_argument("--query", "-q", dest="query_opt")
    pack.add_argument("--vault", dest="vault_id")
    pack.add_argument("--cwd")
    pack.add_argument("--session", dest="session_id")
    pack.add_argument("--l0-budget", type=int, default=350)
    pack.add_argument("--total-budget", type=int, default=1500)
    pack.add_argument("--context-only", action="store_true")
    _add_db_option(pack)

    add = sub.add_parser("add", help="Add a memory")
    add.add_argument("content", nargs="?")
    add.add_argument("--content", dest="content_opt")
    add.add_argument("--vault", "--vault-id", dest="vault_id", default="work")
    add.add_argument("--type", dest="memory_type", default="semantic",
                     choices=["semantic", "episodic", "procedural"])
    add.add_argument("--privacy", dest="privacy_level", default="normal",
                     choices=["public", "normal", "sensitive"])
    add.add_argument("--context-scope", default="")
    add.add_argument("--pinned", action="store_true")
    add.add_argument("--confidence", type=float, default=0.85)
    add.add_argument("--ttl-hours", type=float)
    _add_db_option(add)

    forget = sub.add_parser("forget", help="Hard-delete a memory")
    forget.add_argument("memory_id", nargs="?")
    forget.add_argument("--memory-id", "--id", dest="memory_id_opt")
    _add_db_option(forget)

    conflicts = sub.add_parser("conflicts", help="List pending conflicts")
    conflicts.add_argument("--vault", dest="vault_id")
    _add_db_option(conflicts)

    resolve = sub.add_parser("resolve", help="Resolve a pending conflict")
    resolve.add_argument("conflict_id")
    resolve.add_argument("decision", choices=["keep_new", "keep_old", "keep_both"])
    resolve.add_argument("--force-pinned", action="store_true")
    _add_db_option(resolve)

    export = sub.add_parser("export", help="Export memories")
    export.add_argument("--format", dest="export_format", choices=["json", "markdown"], default="json")
    export.add_argument("--out", "--output", help="Output path; stdout when omitted")
    export.add_argument(
        "--include-sensitive",
        nargs="?",
        const=True,
        default=False,
        type=_parse_bool,
    )
    _add_db_option(export)

    import_cmd = sub.add_parser("import", help="Import a MemLocket JSON snapshot or JSONL rule dataset")
    import_cmd.add_argument("input_file", nargs="?")
    import_cmd.add_argument("--file", "--input", dest="file_opt")
    import_cmd.add_argument("--json", dest="json_text")
    import_cmd.add_argument("--format", dest="import_format", choices=["auto", "json", "jsonl"], default="auto")
    import_cmd.add_argument("--merge-strategy", choices=["skip_existing", "overwrite"], default="skip_existing")
    _add_db_option(import_cmd)

    init = sub.add_parser("init", help="Initialize the local database")
    init.add_argument("--vault", help="Optionally create a vault and write .memlocket-vault here")
    _add_db_option(init)

    search = sub.add_parser("search", help="Search active memories")
    search.add_argument("query")
    search.add_argument("--vault", dest="vault_id")
    search.add_argument("--cwd")
    search.add_argument("--limit", type=int, default=10)
    _add_db_option(search)

    ingest = sub.add_parser("ingest", help="Ingest one conversation turn")
    ingest.add_argument("user_text", nargs="?")
    ingest.add_argument("--user-text", dest="user_text_opt")
    ingest.add_argument("--assistant-text", default="")
    ingest.add_argument("--vault", dest="vault_id")
    ingest.add_argument("--cwd")
    ingest.add_argument("--session", "--session-id", dest="session_id")
    ingest.add_argument("--source-msg-id", default="")
    _add_db_option(ingest)

    pin = sub.add_parser("pin", help="Pin a memory after explicit review")
    pin.add_argument("memory_id")
    _add_db_option(pin)

    unpin = sub.add_parser("unpin", help="Unpin a memory")
    unpin.add_argument("memory_id")
    _add_db_option(unpin)

    reinforce = sub.add_parser("reinforce", help="Record an explicit real-use confirmation")
    reinforce.add_argument("memory_id")
    reinforce.add_argument("--weight", type=float, default=1.0)
    _add_db_option(reinforce)

    pin_suggestions = sub.add_parser(
        "pin-suggestions", help="List high-frequency durable pin candidates"
    )
    pin_suggestions.add_argument("--vault", dest="vault_id")
    pin_suggestions.add_argument("--min-mentions", type=int, default=3)
    pin_suggestions.add_argument("--min-ema", type=float, default=1.5)
    pin_suggestions.add_argument("--limit", type=int, default=5)
    _add_db_option(pin_suggestions)

    reflect = sub.add_parser("reflect", help="Run offline reflection and optional rule distillation")
    reflect.add_argument("--vault", dest="vault_id")
    reflect.add_argument("--days", type=int, default=14)
    reflect.add_argument("--enable-llm", action="store_true")
    reflect.add_argument("--apply", action="store_true")
    _add_db_option(reflect)

    vaults = sub.add_parser("vaults", help="List vaults and active-memory counts")
    _add_db_option(vaults)

    changes = sub.add_parser("changes", help="List recent memory changes")
    changes.add_argument("--days", type=int, default=7)
    changes.add_argument("--vault", dest="vault_id")
    changes.add_argument("--include-sensitive", action="store_true")
    _add_db_option(changes)

    reviews = sub.add_parser("reviews", help="List procedural memories needing review")
    reviews.add_argument("--days", type=int, default=90)
    reviews.add_argument("--vault", dest="vault_id")
    _add_db_option(reviews)

    validate = sub.add_parser("validate", help="Mark a procedural memory as reviewed")
    validate.add_argument("memory_id", nargs="?")
    validate.add_argument("--memory-id", dest="memory_id_opt")
    _add_db_option(validate)

    dead_letters = sub.add_parser("dead-letters", help="Inspect failed ingest payloads")
    dead_letters.add_argument("--vault", dest="vault_id")
    dead_letters.add_argument("--limit", type=int, default=50)
    _add_db_option(dead_letters)

    cleanup = sub.add_parser("cleanup", help="Prune staging rows and old audit logs")
    cleanup.add_argument("--staging-minutes", type=int, default=30)
    cleanup.add_argument("--audit-days", type=int, default=30)
    cleanup.add_argument("--audit-max-rows", type=int, default=10000)
    _add_db_option(cleanup)

    rebuild_fts = sub.add_parser("rebuild-fts", help="Rebuild the FTS5 index")
    _add_db_option(rebuild_fts)

    rebuild_vectors = sub.add_parser("rebuild-vectors", help="Rebuild the vector sidecar")
    _add_db_option(rebuild_vectors)

    stats = sub.add_parser("stats", help="Show vault and storage statistics")
    _add_db_option(stats)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        _reconfigure = getattr(_stream, "reconfigure", None)
        if callable(_reconfigure):
            try:
                _reconfigure(encoding="utf-8")
            except Exception:
                pass
    parser = _build_parser()
    args = parser.parse_args(argv)
    db_path = getattr(args, "db", None) or _default_db()
    use_jieba = bool(getattr(args, "use_jieba", _parse_bool(os.environ.get("MEMLOCKET_USE_JIEBA"))))

    try:
        if args.command == "hook":
            action = args.action
            stdin_text = _read_stdin_bytes()
            user_text = args.user_text if args.user_text is not None else args.text
            hook_options = {
                "user_text": user_text,
                "assistant_text": args.assistant_text,
                "cwd": args.cwd,
                "vault_id": args.vault_id,
                "session_id": args.session_id,
                "source_msg_id": args.source_msg_id,
                "enable_llm": args.enable_llm,
                "mixed_secondary": args.mixed_secondary,
                "transcript_path": args.transcript_path,
                "use_jieba": use_jieba,
            }
            if args.output_format is not None:
                hook_options["output_format"] = args.output_format
            rc, output, error = run_hook_safe(
                action,
                db_path=db_path,
                stdin_text=stdin_text,
                **hook_options,
            )
            try:
                if output:
                    sys.stdout.write(output)
                    if not output.endswith("\n"):
                        sys.stdout.write("\n")
                if error:
                    sys.stderr.write(error)
                    if not error.endswith("\n"):
                        sys.stderr.write("\n")
            except Exception:
                # Broken pipes/closed host descriptors must never turn a
                # fail-open hook into a non-zero process exit.
                pass
            # Hooks are intentionally fail-open; run_hook_safe already made rc 0.
            return 0

        if args.command == "serve-mcp":
            from memlocket.adapters.mcp_server import MCPServer

            for stream in (sys.stdin, sys.stdout):
                reconfigure = getattr(stream, "reconfigure", None)
                if callable(reconfigure):
                    try:
                        reconfigure(encoding="utf-8")
                    except Exception:
                        pass
            with open_sdk(db_path, use_jieba) as sdk:
                MCPServer(sdk, default_vault=args.vault_id).serve_stdio(
                    getattr(sys.stdin, "buffer", sys.stdin),
                    getattr(sys.stdout, "buffer", sys.stdout),
                )
            return 0

        if args.command == "serve-proxy":
            import uvicorn
            from memlocket.adapters.proxy import create_proxy_app

            with open_sdk(db_path, use_jieba) as sdk:
                app = create_proxy_app(
                    sdk,
                    upstream_openai_base=args.upstream_openai,
                    upstream_anthropic_base=args.upstream_anthropic,
                    pack_timeout_ms=args.pack_timeout_ms,
                    enable_background_ingest=args.enable_background_ingest,
                )
                uvicorn.run(app, host=args.host, port=args.port)
            return 0

        if args.command == "serve-rest":
            import uvicorn
            from memlocket.adapters.rest import create_rest_app

            with open_sdk(db_path, use_jieba) as sdk:
                app = create_rest_app(sdk, mount_inspector=not args.no_inspector)
                uvicorn.run(app, host=args.host, port=args.port)
            return 0

        if args.command == "inspector":
            if args.html_out:
                _write_text_file(args.html_out, render_inspector_html())
                return 0
            import uvicorn
            from memlocket.adapters.rest import create_rest_app

            with open_sdk(db_path, use_jieba) as sdk:
                app = create_rest_app(sdk, mount_inspector=True)
                if not args.no_browser:
                    browser_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
                    url = f"http://{browser_host}:{args.port}/inspector"
                    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
                uvicorn.run(app, host=args.host, port=args.port)
            return 0

        if args.command == "pack":
            query = args.query_opt if args.query_opt is not None else (args.query or "")
            with open_sdk(db_path, use_jieba) as sdk:
                result = sdk.pack(
                    query=query,
                    vault_id=args.vault_id,
                    cwd=args.cwd,
                    session_id=args.session_id,
                    l0_budget=max(0, args.l0_budget),
                    total_budget=max(0, args.total_budget),
                )
                if args.context_only:
                    print(result.rendered_context)
                else:
                    print(result.model_dump_json(indent=2))
            return 0

        if args.command == "add":
            content = args.content_opt if args.content_opt is not None else args.content
            if content is None:
                content = _read_stdin_bytes().decode("utf-8-sig").strip()
            if not content:
                raise ValueError("content is required")
            with open_sdk(db_path, use_jieba) as sdk:
                item = sdk.add(
                    content=content,
                    vault_id=args.vault_id,
                    memory_type=args.memory_type,
                    privacy_level=args.privacy_level,
                    context_scope=args.context_scope,
                    is_pinned=bool(args.pinned),
                    confidence=args.confidence,
                    ttl_hours=args.ttl_hours,
                )
                _print_json(item)
            return 0

        if args.command == "forget":
            memory_id = args.memory_id_opt if args.memory_id_opt is not None else args.memory_id
            if not memory_id:
                raise ValueError("memory_id is required")
            with open_sdk(db_path, use_jieba) as sdk:
                deleted = bool(sdk.forget(memory_id))
            _print_json({"memory_id": memory_id, "deleted": deleted})
            return 0 if deleted else 1

        if args.command == "conflicts":
            with open_sdk(db_path, use_jieba) as sdk:
                _print_json(sdk.list_conflicts(vault_id=args.vault_id))
            return 0

        if args.command == "resolve":
            with open_sdk(db_path, use_jieba) as sdk:
                result = sdk.resolve_conflict(
                    conflict_id=args.conflict_id,
                    decision=args.decision,
                    force_pinned=bool(args.force_pinned),
                )
                _print_json(result)
            return 0

        if args.command == "export":
            with open_sdk(db_path, use_jieba) as sdk:
                if args.export_format == "json":
                    text = sdk.export_json(include_sensitive=bool(args.include_sensitive))
                else:
                    text = sdk.export_markdown(include_sensitive=bool(args.include_sensitive))
            if args.out:
                _write_text_file(args.out, text)
            else:
                print(text)
            return 0

        if args.command == "import":
            source: str | None = None
            if args.json_text is not None:
                text = args.json_text
            else:
                source = args.file_opt if args.file_opt is not None else args.input_file
                if source:
                    text = Path(source).expanduser().read_text(encoding="utf-8-sig")
                else:
                    text = _read_stdin_bytes().decode("utf-8-sig")
            if not text.strip():
                raise ValueError("import content is required")
            fmt = getattr(args, "import_format", "auto")
            if fmt == "auto":
                if source and str(source).lower().endswith(".jsonl"):
                    fmt = "jsonl"
                else:
                    try:
                        parsed = json.loads(text)
                        fmt = "json" if isinstance(parsed, dict) and (
                            "memories" in parsed or "schema_version" in parsed
                        ) else "jsonl"
                    except json.JSONDecodeError:
                        fmt = "jsonl"
            with open_sdk(db_path, use_jieba) as sdk:
                if fmt == "jsonl":
                    counts = sdk.import_jsonl(text, merge_strategy=args.merge_strategy)
                else:
                    counts = sdk.import_json(text, merge_strategy=args.merge_strategy)
                _print_json(counts)
            return 0

        if args.command == "init":
            with open_sdk(db_path, use_jieba) as sdk:
                if args.vault:
                    sdk.create_vault(args.vault.strip("/"))
                marker_path: Path | None = None
                if args.vault:
                    marker_path = Path.cwd() / ".memlocket-vault"
                    marker_path.write_text(args.vault.strip("/") + "\n", encoding="utf-8")
                _print_json({
                    "db": str(Path(db_path).expanduser()),
                    "vault": args.vault,
                    "marker": str(marker_path) if marker_path else None,
                })
            return 0

        if args.command == "search":
            limit = max(1, min(int(args.limit), 100))
            with open_sdk(db_path, use_jieba) as sdk:
                items = sdk.search(
                    args.query,
                    vault_id=args.vault_id,
                    cwd=args.cwd,
                    limit=limit,
                )
                _print_json([item.model_dump(mode="json") for item in items])
            return 0

        if args.command == "ingest":
            user_text = args.user_text_opt if args.user_text_opt is not None else args.user_text
            if not user_text:
                raise ValueError("user_text is required")
            with open_sdk(db_path, use_jieba) as sdk:
                result = sdk.ingest_turn(
                    user_text=user_text,
                    assistant_text=args.assistant_text,
                    vault_id=args.vault_id,
                    cwd=args.cwd,
                    session_id=args.session_id,
                    source_msg_id=args.source_msg_id,
                )
                _print_json(result)
            return 0

        if args.command in {"pin", "unpin"}:
            with open_sdk(db_path, use_jieba) as sdk:
                changed = (
                    sdk.pin(args.memory_id)
                    if args.command == "pin"
                    else sdk.unpin(args.memory_id)
                )
            _print_json({"memory_id": args.memory_id, "is_pinned": args.command == "pin", "changed": bool(changed)})
            return 0 if changed else 1

        if args.command == "reinforce":
            with open_sdk(db_path, use_jieba) as sdk:
                result = sdk.reinforce(args.memory_id, weight=args.weight)
                _print_json(result)
            return 0

        if args.command == "pin-suggestions":
            with open_sdk(db_path, use_jieba) as sdk:
                rows = sdk.suggest_pins(
                    vault_id=args.vault_id,
                    min_mentions=max(0, int(args.min_mentions)),
                    min_ema=max(0.0, float(args.min_ema)),
                    limit=max(0, min(int(args.limit), 100)),
                )
                _print_json(rows)
            return 0

        if args.command == "reflect":
            llm = None
            if args.enable_llm:
                from memlocket.core.llm import OpenAICompatLLM

                llm = OpenAICompatLLM()
            with open_sdk(db_path, use_jieba) as sdk:
                report = sdk.reflect(
                    vault_id=args.vault_id,
                    days=max(0, int(args.days)),
                    llm=llm,
                    apply=bool(args.apply),
                )
                _print_json(report)
            return 0

        if args.command in {"vaults", "stats"}:
            with open_sdk(db_path, use_jieba) as sdk:
                rows = _vault_stats_with_vectors(sdk)
                payload: dict[str, Any] = {
                    "db": str(Path(db_path).expanduser()),
                    "vaults": rows,
                }
                if args.command == "stats":
                    payload["totals"] = {
                        "active": sum(row["active_count"] for row in rows),
                        "expired": sum(row["expired_count"] for row in rows),
                        "conflicts": sum(row["conflict_count"] for row in rows),
                        "staging": sum(row["staging_count"] for row in rows),
                        "dead_letters": sum(row["dead_letter_count"] for row in rows),
                        "vectors": sum(row["vector_count"] for row in rows),
                    }
                _print_json(payload)
            return 0

        if args.command == "changes":
            with open_sdk(db_path, use_jieba) as sdk:
                items = sdk.list_recent_changes(
                    days=max(0, int(args.days)),
                    vault_id=args.vault_id,
                    include_sensitive=bool(args.include_sensitive),
                )
                _print_json([item.model_dump(mode="json") for item in items])
            return 0

        if args.command == "reviews":
            with open_sdk(db_path, use_jieba) as sdk:
                items = sdk.list_needs_review(
                    review_days=max(0, int(args.days)),
                    vault_id=args.vault_id,
                )
                _print_json([item.model_dump(mode="json") for item in items])
            return 0

        if args.command == "validate":
            memory_id = args.memory_id_opt if args.memory_id_opt is not None else args.memory_id
            if not memory_id:
                raise ValueError("memory_id is required")
            with open_sdk(db_path, use_jieba) as sdk:
                validated = bool(sdk.mark_validated(memory_id))
            _print_json({"memory_id": memory_id, "validated": validated})
            return 0 if validated else 1

        if args.command == "dead-letters":
            with open_sdk(db_path, use_jieba) as sdk:
                _print_json(
                    sdk.db.list_dead_letters(
                        vault_id=args.vault_id,
                        limit=max(1, min(int(args.limit), 1000)),
                    )
                )
            return 0

        if args.command == "cleanup":
            with open_sdk(db_path, use_jieba) as sdk:
                staging_deleted = sdk.cleanup_expired_staging(
                    older_than_minutes=max(0, int(args.staging_minutes))
                )
                audit_deleted = sdk.prune_audit_logs(
                    keep_days=max(0, int(args.audit_days)),
                    max_rows=max(0, int(args.audit_max_rows)),
                )
                _print_json({
                    "staging_deleted": staging_deleted,
                    "audit_deleted": audit_deleted,
                })
            return 0

        if args.command == "rebuild-fts":
            with open_sdk(db_path, use_jieba) as sdk:
                _print_json({"rebuilt": sdk.db.rebuild_fts()})
            return 0

        if args.command == "rebuild-vectors":
            with open_sdk(db_path, use_jieba) as sdk:
                _print_json({"rebuilt": sdk.rebuild_vectors()})
            return 0

        parser.error(f"unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(f"memlocket: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
