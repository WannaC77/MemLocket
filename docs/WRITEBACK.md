# Post-turn writeback (MCP fallback)

This deployment's host exposes the MemLocket MCP server but has no lifecycle
hook list to extend.  Use this lightweight boundary after a substantive turn
when the orchestrator can invoke a process; otherwise use the MCP tools
`memory_remember`, `memory_reinforce`, and `memory_inspect` according to the
same convention.

## Command

```bash
python scripts/memlocket_writeback.py \
  --db "$MEMLOCKET_DB" \
  --vault work \
  --session-id "$SESSION_ID" \
  --user-text "user turn text" \
  --assistant-text "assistant turn text"
```

Default local-safe mode does not call an LLM.  It:

1. stages the turn in the 5-minute hot buffer;
2. matches registered entities in the turn and reinforces active same-vault
   memories with the configured entity weight;
3. grows same-vault, same-privacy `co_occurs` links when two or more active
   memories are hit.

Use `--enable-llm` only when the process has an explicitly configured LLM key;
that path calls the guarded `ingest_turn` consolidation pipeline.

To reinforce a memory the user just confirmed explicitly, pass one or more
`--memory-id` values; that path calls `memory_reinforce` semantics and does not
stage a turn.

## Fail-open contract

The script always exits `0`.  Empty input, malformed arguments, a corrupt or
unreachable database, a timeout, or an internal error is emitted as a JSON
diagnostic on stderr and never blocks the host conversation.  A host may log
that diagnostic, but must not treat it as a reason to stop the turn.

## Trigger convention

- New durable fact or preference: call the MCP `memory_remember` tool, or run
  this script with the turn text.
- Explicit user confirmation of an existing memory: call
  `memory_reinforce` or pass `--memory-id`.
- End of a substantive turn: run this script in local-safe mode; inspect
  `mention_count`, `mention_ema`, `memory_links`, and `pin_suggestions` with
  `memory_inspect`/`pack` when validating the loop.
- Never run writeback for no-write/incognito turns; the script returns
  `no_write` and does not persist the raw turn.

