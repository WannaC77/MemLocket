# MemLocket 14-Day Dogfooding Checklist

This checklist turns the Week 4 release gate into a real, low-friction daily habit.
It is intentionally a **personal-use record**, not a synthetic benchmark. Keep one
copy per 14-day trial and store it outside the memory database.

## Acceptance definitions

| Measure | Definition | Target |
| :--- | :--- | :---: |
| Daily sample size | Memories/changes manually opened and checked that day | >= 20 when available |
| Dirty entry | Wrong, stale-but-active, duplicated, noise, or privacy-inappropriate entry | Count individually |
| Dirty-entry rate | `dirty_entries / sampled_entries` | **<= 10%** |
| Manual correction | Human edit, hard delete, correction/replacement, or conflict adjudication that changes stored memory | Count individually |
| Manual-correction rate | `manual_corrections / sampled_entries` | **<= 10%** |
| Conflict decision | A pending conflict explicitly resolved with `keep_new`, `keep_old`, or `keep_both` | Record count |
| Fail-open event | Adapter/engine error where the upstream chat continued | Must be 0 undetected events |

> A conflict decision is not automatically a defect. Record the reason: changing
> requirements, ambiguous source text, an intentionally pinned rule, or a true bug.

## 14-day log

Use one row per calendar day. Leave blank only when no interaction occurred and write
`no use` in Notes. Do not backfill from memory at the end of the trial.

| Day | Date | Sampled entries | Dirty entries | Manual corrections | Conflict decisions | Fail-open exceptions | Notes / evidence path |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 |  |  |  |  |  |  |  |
| 2 |  |  |  |  |  |  |  |
| 3 |  |  |  |  |  |  |  |
| 4 |  |  |  |  |  |  |  |
| 5 |  |  |  |  |  |  |  |
| 6 |  |  |  |  |  |  |  |
| 7 |  |  |  |  |  |  |  |
| 8 |  |  |  |  |  |  |  |
| 9 |  |  |  |  |  |  |  |
| 10 |  |  |  |  |  |  |  |
| 11 |  |  |  |  |  |  |  |
| 12 |  |  |  |  |  |  |  |
| 13 |  |  |  |  |  |  |  |
| 14 |  |  |  |  |  |  |  |

## 14-day totals

| Metric | Total / formula | Observed | Target | Result |
| :--- | :--- | ---: | ---: | :---: |
| Samples | Sum of sampled entries |  | >= 280 |  |
| Dirty entries | Sum of dirty entries |  |  |  |
| Dirty-entry rate | `dirty / samples` |  | <= 10% |  |
| Manual corrections | Sum of corrections |  |  |  |
| Manual-correction rate | `corrections / samples` |  | <= 10% |  |
| Conflict decisions | Sum of decisions |  | recorded |  |
| Fail-open exceptions | Sum of exceptions |  | every one logged |  |

## Scripted sampling guide (offline, read-only)

Run from the repository root and point `--db`/the environment variable at the real
personal database. The script prints IDs and short excerpts; it never edits anything.

```powershell
$env:MEMLOCKET_DB = "C:\path\to\memlocket.db"
$env:PYTHONUTF8 = "1"
@'
import json, os
from memlocket import MemLocket

db = os.environ["MEMLOCKET_DB"]
with MemLocket(db) as ml:
    items = ml.list_recent_changes(days=1)
    print(json.dumps([
        {
            "memory_id": m.memory_id,
            "vault": m.vault_id,
            "type": m.memory_type.value,
            "privacy": m.privacy_level.value,
            "pinned": m.is_pinned,
            "ttl_expires_at": m.ttl_expires_at,
            "content": m.content[:160],
            "created_at": m.created_at,
        }
        for m in items
    ], ensure_ascii=False, indent=2))
'@ | python -
```

For a fixed-size spot check, first collect the IDs, shuffle them with a documented
random seed, and inspect at most 20 per day:

```powershell
@'
import random
from memlocket import MemLocket
ml = MemLocket(r"C:\path\to\memlocket.db")
ids = [m.memory_id for m in ml.list_recent_changes(days=1)]
rng = random.Random(20260101)
rng.shuffle(ids)
print("\n".join(ids[:20]))
ml.close()
'@ | python -
```

## Conflict and fail-open review

1. Open the inspector with `memlocket inspector --db <path>`.
2. Review `conflict_pending` items and record the decision type and reason.
3. For every adapter exception, record timestamp, adapter, operation, whether the
   upstream request continued, and the evidence path. A caught error that silently
   drops a turn is still a dirty entry unless the user explicitly requested no-write.
4. Export a privacy-scoped JSON snapshot at the end of the trial and keep it in an
   encrypted backup. Do not attach raw sensitive entries to a public issue.

## Sign-off

| Reviewer | Date | Dirty-entry gate | Correction gate | Notes |
| :--- | :---: | :---: | :---: | :--- |
|  |  |  |  |  |
