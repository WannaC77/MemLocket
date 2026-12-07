"""Thin FastAPI REST adapter for non-Python agents.

All persistence, privacy gates, governance, and export logic stay in the SDK.
This module only translates HTTP payloads into SDK calls and maps SDK errors to
meaningful status codes.
"""
from __future__ import annotations

import math
import json
from datetime import date, datetime
from enum import Enum
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from memlocket import __version__
from memlocket.core.models import MemoryStatus
from memlocket.ui.inspector import render_inspector_html


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _dump(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(item) for item in value]
    return value


def _require_text(payload: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise HTTPException(status_code=400, detail=f"One of {', '.join(keys)} is required")


def _coerce_bool(value: Any, default: bool = False, field: str = "value") -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise HTTPException(status_code=400, detail=f"{field} must be a boolean")


def _coerce_int(
    value: Any,
    default: int,
    field: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if value is None or value == "":
        result = default
    else:
        try:
            result = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail=f"{field} must be an integer") from exc
    if minimum is not None and result < minimum:
        raise HTTPException(status_code=400, detail=f"{field} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise HTTPException(status_code=400, detail=f"{field} must be <= {maximum}")
    return result


def _coerce_float(
    value: Any,
    default: float,
    field: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if value is None or value == "":
        result = default
    else:
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail=f"{field} must be a number") from exc
    if not math.isfinite(result):
        raise HTTPException(status_code=400, detail=f"{field} must be a finite number")
    if minimum is not None and result < minimum:
        raise HTTPException(status_code=400, detail=f"{field} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise HTTPException(status_code=400, detail=f"{field} must be <= {maximum}")
    return result



def _contains_sensitive(value: Any) -> bool:
    """Recursively detect a sensitive privacy marker in SDK-shaped payloads."""
    if isinstance(value, dict):
        level = value.get("privacy_level")
        if str(getattr(level, "value", level) or "").lower() == "sensitive":
            return True
        return any(_contains_sensitive(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_sensitive(child) for child in value)
    return False


def create_rest_app(sdk: Any, llm: Any | None = None, mount_inspector: bool = True) -> FastAPI:
    """Create the stable REST surface consumed by the offline inspector and agents."""
    app = FastAPI(title="MemLocket REST", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["null", "http://localhost", "http://127.0.0.1"],
            allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": exc.errors()})

    @app.get("/health")
    def health() -> dict[str, Any]:
        vaults: Any = []
        try:
            vaults = sdk.db.list_vaults()
        except Exception:
            pass
        return {"status": "ok", "service": "memlocket-rest", "vaults": vaults}

    # ---- Vaults -----------------------------------------------------------
    @app.get("/v1/vaults")
    def list_vaults() -> Any:
        return _dump(sdk.db.list_vaults())

    @app.post("/v1/vaults")
    def create_vault(payload: dict[str, Any]) -> dict[str, Any]:
        vault_id = _require_text(payload, "vault_id", "vault", "id")
        parent = payload.get("parent_vault")
        description = str(payload.get("description") or "")
        sdk.create_vault(
            vault_id,
            parent_vault=str(parent) if parent else None,
            description=description,
        )
        return {"vault_id": vault_id, "created": True}

    # ---- Context pack -----------------------------------------------------
    @app.post("/v1/pack")
    def pack(payload: dict[str, Any]) -> Any:
        query = str(payload.get("query") or "")
        kwargs: dict[str, Any] = {
            "vault_id": (payload.get("vault_id") or payload.get("vault")),
            "cwd": payload.get("cwd"),
            "session_id": (payload.get("session_id") or payload.get("session")),
            "mixed_secondary": (payload.get("mixed_secondary") or payload.get("secondary_vault")),
            "incognito": _coerce_bool(payload.get("incognito"), False),
            "l0_budget": _coerce_int(payload.get("l0_budget"), 350, "l0_budget", minimum=0),
            "total_budget": _coerce_int(payload.get("total_budget"), 1500, "total_budget", minimum=0),
        }
        try:
            result = sdk.pack(query=query, **kwargs)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dump(result)

    # ---- Memories ---------------------------------------------------------
    @app.post("/v1/memories")
    def add_memory(payload: dict[str, Any]) -> Any:
        content = _require_text(payload, "content")
        kwargs: dict[str, Any] = {
            "content": content,
            "vault_id": str((payload.get("vault_id") or payload.get("vault")) or "work"),
            "memory_type": str(payload.get("memory_type") or payload.get("type") or "semantic"),
            "privacy_level": str(payload.get("privacy_level") or payload.get("privacy") or "normal"),
            "context_scope": str(payload.get("context_scope") or ""),
            "is_pinned": _coerce_bool(payload.get("is_pinned", payload.get("pinned")), False),
            "confidence": _coerce_float(payload.get("confidence"), 0.85, "confidence", minimum=0.0, maximum=1.0),
            "ttl_hours": (None if payload.get("ttl_hours") in (None, "") else _coerce_float(payload.get("ttl_hours"), 0.0, "ttl_hours", minimum=0.0)),
            "ttl_expires_at": payload.get("ttl_expires_at"),
            "created_at": payload.get("created_at"),
            "last_validated_at": payload.get("last_validated_at"),
            "status": str(payload.get("status") or "active"),
            "source_session": str(payload.get("source_session") or payload.get("session_id") or ""),
            "source_msg_id": str(payload.get("source_msg_id") or ""),
            "raw_excerpt": str(payload.get("raw_excerpt") or ""),
            "write_reason": str(payload.get("write_reason") or ""),
        }
        if payload.get("entity_ids") is not None:
            kwargs["entity_ids"] = payload.get("entity_ids")
        try:
            item = sdk.add(**kwargs)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dump(item)

    @app.post("/v1/memories/stage")
    def stage_memory(payload: dict[str, Any]) -> Any:
        content = _require_text(payload, "content")
        try:
            item = sdk.stage(
                content,
                vault_id=str((payload.get("vault_id") or payload.get("vault")) or "work"),
                source_session=str(payload.get("source_session") or payload.get("session_id") or ""),
                source_msg_id=str(payload.get("source_msg_id") or ""),
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dump(item)

    @app.delete("/v1/memories/{memory_id}")
    def delete_memory(memory_id: str) -> dict[str, Any]:
        deleted = bool(sdk.forget(memory_id))
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"memory_id": memory_id, "deleted": True}

    @app.post("/v1/memories/{memory_id}/reinforce")
    def reinforce_memory(
        memory_id: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        body = payload or {}
        weight = _coerce_float(
            body.get("weight"), 1.0, "weight", minimum=0.0, maximum=20.0
        )
        reason = str(body.get("reason") or "explicit").strip() or "explicit"
        try:
            return _dump(sdk.reinforce(memory_id, weight=weight, reason=reason))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/memories/{memory_id}/pin")
    def pin_memory(
        memory_id: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = payload or {}
        is_pinned = _coerce_bool(body.get("is_pinned"), True, "is_pinned")
        try:
            changed = sdk.pin(memory_id) if is_pinned else sdk.unpin(memory_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"memory_id": memory_id, "is_pinned": is_pinned, "changed": bool(changed)}

    @app.post("/v1/ingest")
    def ingest(payload: dict[str, Any]) -> Any:
        user_text = _require_text(payload, "user_text", "prompt", "content")
        try:
            result = sdk.ingest_turn(
                user_text=user_text,
                assistant_text=str(payload.get("assistant_text") or ""),
                vault_id=(payload.get("vault_id") or payload.get("vault")),
                cwd=payload.get("cwd"),
                session_id=payload.get("session_id"),
                source_msg_id=str(payload.get("source_msg_id") or ""),
                llm=llm,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dump(result)

    # ---- Conflicts --------------------------------------------------------
    @app.get("/v1/conflicts")
    def conflicts(vault_id: str | None = None, include_sensitive: bool = False) -> Any:
        rows = _dump(sdk.list_conflicts(vault_id=vault_id))
        if not include_sensitive:
            rows = [row for row in rows if not _contains_sensitive(row)]
        return rows

    @app.post("/v1/conflicts/{conflict_id}/resolve")
    def resolve_conflict(conflict_id: str, payload: dict[str, Any]) -> Any:
        decision = str(payload.get("decision") or payload.get("resolution") or "").strip()
        if decision not in {"keep_new", "keep_old", "keep_both"}:
            raise HTTPException(
                status_code=400,
                detail="decision must be keep_new, keep_old, or keep_both",
            )

        existing = sdk.db.get_memory(conflict_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Conflict not found")
        if existing.status != MemoryStatus.CONFLICT_PENDING:
            raise HTTPException(status_code=400, detail="Memory is not conflict_pending")

        try:
            result = sdk.resolve_conflict(
                conflict_id=conflict_id,
                decision=decision,
                force_pinned=_coerce_bool(payload.get("force_pinned"), False),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            if "not found" in str(exc).lower():
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            # Illegal state transitions and malformed decisions map to 400.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dump(result)

    # ---- Governance views ------------------------------------------------
    @app.get("/v1/changes")
    def recent_changes(
        days: int = Query(default=7, ge=0),
        vault_id: str | None = None,
        include_sensitive: bool = False,
    ) -> Any:
        # Privacy-safe default. Sensitive records require an explicit opt-in.
        return _dump(
            sdk.list_recent_changes(
                days=days,
                vault_id=vault_id,
                include_sensitive=bool(include_sensitive),
            )
        )

    @app.get("/v1/reviews")
    def needs_review(
        review_days: int = Query(default=90, ge=0),
        vault_id: str | None = None,
        days: int | None = None,
        include_sensitive: bool = False,
    ) -> Any:
        effective_days = review_days if days is None else _coerce_int(days, review_days, "days", minimum=0)
        items = sdk.list_needs_review(review_days=effective_days, vault_id=vault_id)
        if not include_sensitive:
            # Core's review query has no include_sensitive flag. Filtering in
            # the adapter preserves the Inspector's no-secret-by-default rule.
            items = [
                item
                for item in items
                if getattr(getattr(item, "privacy_level", None), "value", "normal") != "sensitive"
            ]
        return _dump(items)

    @app.post("/v1/reviews/{memory_id}/validate")
    def validate_memory(memory_id: str) -> dict[str, Any]:
        validated = bool(sdk.mark_validated(memory_id))
        if not validated:
            raise HTTPException(status_code=404, detail="Memory not found or already validated")
        return {"memory_id": memory_id, "validated": True}

    @app.get("/v1/audit")
    def audit(
        event_type: str | None = None,
        vault_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
        include_payload: bool = False,
    ) -> Any:
        records = _dump(
            sdk.db.list_audit_logs(
                event_type=event_type,
                vault_id=vault_id,
                limit=limit,
            )
        )
        if include_payload:
            return records
        return [
            {
                "log_id": record.get("log_id"),
                "event_type": record.get("event_type"),
                "vault_id": record.get("vault_id"),
                "latency_ms": record.get("latency_ms"),
                "created_at": record.get("created_at"),
                "query_chars": len(str(record.get("query_text") or "")),
                "report_bytes": len(str(record.get("report_json") or "")),
            }
            for record in records
        ]

    # ---- Personal evolution ---------------------------------------------
    @app.get("/v1/pin-suggestions")
    def pin_suggestions(
        vault_id: str | None = None,
        min_mentions: int = Query(default=3, ge=0),
        min_ema: float = Query(default=1.5, ge=0.0),
        min_confidence: float = Query(default=0.80, ge=0.0, le=1.0),
        limit: int = Query(default=5, ge=1, le=100),
        include_sensitive: bool = False,
    ) -> Any:
        return _dump(
            sdk.suggest_pins(
                vault_id=vault_id,
                min_mentions=min_mentions,
                min_ema=min_ema,
                min_confidence=min_confidence,
                limit=limit,
                include_sensitive=bool(include_sensitive),
            )
        )

    @app.post("/v1/reflect")
    def reflect(payload: dict[str, Any] | None = None) -> Any:
        body = payload or {}
        try:
            days = _coerce_int(body.get("days"), 14, "days", minimum=0, maximum=3650)
            apply_changes = _coerce_bool(body.get("apply"), False, "apply")
            include_sensitive = _coerce_bool(
                body.get("include_sensitive"), False, "include_sensitive"
            )
            use_llm = _coerce_bool(
                body.get("enable_llm", body.get("use_llm")),
                llm is not None,
                "enable_llm",
            )
            result = sdk.reflect(
                vault_id=(body.get("vault_id") or body.get("vault")),
                days=days,
                llm=llm if use_llm else None,
                apply=apply_changes,
                include_sensitive=include_sensitive,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _dump(result)

    # ---- Export / import --------------------------------------------------
    @app.get("/v1/export/json")
    def export_json(include_sensitive: bool = False) -> JSONResponse:
        try:
            payload = json.loads(sdk.export_json(include_sensitive=bool(include_sensitive)))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc
        return JSONResponse(content=payload)

    @app.get("/v1/export/markdown")
    def export_markdown(include_sensitive: bool = False) -> Response:
        try:
            text = sdk.export_markdown(include_sensitive=bool(include_sensitive))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc
        return Response(content=text, headers={"content-type": "text/markdown; charset=utf-8"})

    @app.post("/v1/import/json")
    async def import_json(
        request: Request,
        merge_strategy: str | None = None,
    ) -> dict[str, int]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        document: str
        strategy = merge_strategy
        if isinstance(body, str):
            document = body
        elif isinstance(body, dict):
            strategy = strategy or body.get("merge_strategy")
            if isinstance(body.get("json"), str):
                document = body["json"]
            elif isinstance(body.get("json_str"), str):
                document = body["json_str"]
            elif isinstance(body.get("json_data"), str):
                document = body["json_data"]
            elif isinstance(body.get("payload"), str):
                document = body["payload"]
            elif isinstance(body.get("data"), str):
                document = body["data"]
            elif isinstance(body.get("content"), str):
                document = body["content"]
            elif isinstance(body.get("data"), (dict, list)):
                document = json.dumps(body["data"], ensure_ascii=False)
            elif any(key in body for key in ("schema_version", "memories", "vaults")):
                document = json.dumps(body, ensure_ascii=False)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide json/json_str/data or a full MemLocket export object",
                )
        else:
            raise HTTPException(status_code=400, detail="Import body must be an object or JSON string")

        strategy = str(strategy or "skip_existing")
        if strategy not in {"skip_existing", "overwrite"}:
            raise HTTPException(status_code=400, detail="merge_strategy must be skip_existing or overwrite")
        try:
            counts = sdk.import_json(document, merge_strategy=strategy)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"Import failed: {exc}") from exc
        return _dump(counts)

    # ---- Offline inspector ------------------------------------------------
    if mount_inspector:
        @app.get("/inspector", response_class=HTMLResponse)
        def inspector() -> HTMLResponse:
            return HTMLResponse(content=render_inspector_html(), status_code=200)

    app.state.memlocket_rest = {
        "sdk": sdk,
        "llm": llm,
        "mount_inspector": mount_inspector,
    }
    return app


__all__ = ["create_rest_app"]
