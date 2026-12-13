"""L0 + L1 RRF retriever with physical half-life decay, 1-hop expansion, and Context Pack Report."""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timedelta, timezone
from typing import Literal

from memlocket.core.db import MemoryDB
from memlocket.core.models import (
    HALF_LIFE_MENTION_EMA_DAYS,
    MAX_MENTION_EMA,
    FREQ_BOOST_MAX,
    FREQ_EMA_SATURATION,
    ContextPack,
    ContextPackReport,
    ExcludedTrace,
    MemoryItem,
    MemoryType,
    PrivacyLevel,
    RouteDecision,
    SelectedTrace,
    compute_effective_mention_ema,
    compute_freq_boost,
    parse_iso_utc,
)
from memlocket.core.router import check_hard_gate
from memlocket.core.tokenizer import BilingualTokenizer, estimate_tokens, jaccard_token_overlap
from memlocket.core.governance import rank_pin_candidates
from memlocket.core.vector import Embedder, VectorIndex

# 6 explicit physical parameters (no hidden magic-number proliferation)
RRF_K = 60.0
W_VECTOR = 1.0
W_FTS = 0.9
W_ENTITY = 0.8
HALF_LIFE_SEMANTIC_DAYS = 180.0
HALF_LIFE_EPISODIC_DAYS = 30.0
FLOOR_SEMANTIC = 0.60
FLOOR_EPISODIC = 0.30
PROCEDURAL_REVIEW_DAYS = 90.0
FTS_MIN_RELATIVE_BM25 = 0.30
FTS_PRUNE_MIN_TOP_BM25 = 2.0
FTS_TWO_HIT_MIN_RELATIVE_BM25 = 0.10
FTS_TWO_HIT_MIN_TOP_BM25 = 20.0
VEC_ONLY_MIN_SIM = 0.14
VEC_MIN_RELATIVE_SIM = 0.35
VEC_PRUNE_MIN_TOP_SIM = 0.25
VEC_FLAT_MIN_EXCESS = 0.08
VEC_CORROBORATE_MIN_RELATIVE_SIM = 0.85
L1_MIN_RELATIVE_SCORE = 0.55
OVERSIZED_TRUNCATE_MIN_BUDGET = 80


def _truncate_to_token_budget(text: str, token_budget: int) -> str:
    """Head-truncate oversized text cleanly so top-1 recall is never starved."""
    suffix = " ... [truncated]"
    suffix_tokens = estimate_tokens(suffix)
    target = max(16, token_budget - suffix_tokens)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= target:
            lo = mid
        else:
            hi = mid - 1
    head = text[:lo].rstrip()
    return f"{head}{suffix}" if head else text[: max(1, min(len(text), 40))]


def compute_decay(item: MemoryItem, now_utc: datetime) -> float:
    """Physical half-life decay; procedural rules and pinned items never decay."""
    if item.is_pinned or item.memory_type == MemoryType.PROCEDURAL:
        return 1.0
    anchor_str = item.last_mentioned_at or item.updated_at or item.created_at
    anchor_dt = parse_iso_utc(anchor_str)
    delta_days = max(0.0, (now_utc - anchor_dt).total_seconds() / 86400.0)
    if item.memory_type == MemoryType.SEMANTIC:
        return max(FLOOR_SEMANTIC, 2.0 ** (-delta_days / HALF_LIFE_SEMANTIC_DAYS))
    return max(FLOOR_EPISODIC, 2.0 ** (-delta_days / HALF_LIFE_EPISODIC_DAYS))


class HybridRetriever:
    """Two-layer L0/L1 retriever backed by SQLite hard gates and glass-box reporting."""

    def __init__(
        self,
        db: MemoryDB,
        embedder: Embedder | None = None,
        vector_index: VectorIndex | None = None,
        tokenizer: BilingualTokenizer | None = None,
        embedder_init_error: str | None = None,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.vector_index = vector_index
        self.tokenizer = tokenizer or db.tokenizer
        self.embedder_init_error = embedder_init_error

    def pack(
        self,
        query: str,
        route: RouteDecision,
        l0_budget: int = 350,
        total_budget: int = 1500,
        hot_buffer_minutes: int = 5,
        enable_1hop: bool = True,
        persist_audit: bool = True,
        now_utc: datetime | None = None,
        max_l1_items: int | None = None,
        l0_mode: Literal["always", "relevant"] = "always",
        min_l1_score: float = 0.0,
    ) -> ContextPack:
        """Build a glass-box pack while keeping primary recall starvation-free."""
        if l0_mode not in {"always", "relevant"}:
            raise ValueError(f"Unsupported l0_mode: {l0_mode}")
        if min_l1_score < 0.0:
            raise ValueError("min_l1_score must be >= 0.0")
        t0 = time.perf_counter()
        now = now_utc or datetime.now(timezone.utc)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        ancestors = set(self.db.get_vault_ancestors(route.primary_vault))
        allow_sensitive_vault = None if route.is_mixed else route.primary_vault
        allowed_vaults = list(dict.fromkeys(route.allowed_vaults or [route.primary_vault]))
        selected_traces: list[SelectedTrace] = []
        excluded_traces: list[ExcludedTrace] = []
        excluded_keys: set[tuple[str, str]] = set()
        seen_ids: set[str] = set()
        needs_review_ids: list[str] = []

        def exclude(item: MemoryItem, reason: str) -> None:
            key = (item.memory_id, reason)
            if key in excluded_keys:
                return
            excluded_keys.add(key)
            preview = item.content[:160] if item.privacy_level != PrivacyLevel.SENSITIVE else None
            excluded_traces.append(
                ExcludedTrace(
                    memory_id=item.memory_id,
                    vault_id=item.vault_id,
                    reason=reason,
                    content_preview=preview,
                )
            )

        # ---- Stage 1 signals (read-only) computed before L0 relevance gating ----
        l0_vaults = list(dict.fromkeys([route.primary_vault, *ancestors, "shared"]))
        recall_vaults = list(dict.fromkeys([*allowed_vaults, *l0_vaults])) if l0_mode == "relevant" else allowed_vaults
        fts_hits = self.db.fts_search(
            query,
            limit=30,
            vault_ids=recall_vaults,
            active_only=True,
            now_iso=now_iso,
        )
        top_fts_abs_bm25 = abs(fts_hits[0][1]) if fts_hits and fts_hits[0][1] < 0 else 0.0
        if top_fts_abs_bm25 > 0.0:
            effective_fts_hits = [(mid, score) for mid, score in fts_hits if float(score) < 0.0]
        else:
            effective_fts_hits = list(fts_hits)
        fts_ranks = {mid: idx + 1 for idx, (mid, _) in enumerate(effective_fts_hits)}
        fts_scores = {mid: float(score) for mid, score in effective_fts_hits}

        matched_eids = self.db.find_matching_entity_ids(query, recall_vaults)
        ent_hits = self.db.entity_search(
            matched_eids,
            limit=20,
            vault_ids=recall_vaults,
            active_only=True,
            now_iso=now_iso,
        )
        ent_ranks = {mid: idx + 1 for idx, mid in enumerate(ent_hits)}

        vec_ranks: dict[str, int] = {}
        vec_scores: dict[str, float] = {}
        top_vec_sim = 0.0
        vec_baseline = 0.0
        top_vec_excess = 0.0
        use_anisotropy_gate = False
        mode = "fts_only_degraded"
        degraded_reason: str | None = None
        query_vector = None
        if self.embedder is not None and self.vector_index is not None and len(self.vector_index) > 0:
            try:
                active_ids = self.db.get_active_memory_ids(recall_vaults, now_iso)
                query_vector = self.embedder.embed([query])[0]
                vec_hits = self.vector_index.search(query_vector, top_k=30, allowed_ids=active_ids)
                vec_ranks = {mid: idx + 1 for idx, (mid, _) in enumerate(vec_hits)}
                vec_scores = {mid: float(score) for mid, score in vec_hits}
                top_vec_sim = float(vec_hits[0][1]) if vec_hits else 0.0
                if len(vec_hits) >= 4:
                    vec_baseline = max(0.0, float(statistics.median(score for _, score in vec_hits)))
                    top_vec_excess = max(0.0, top_vec_sim - vec_baseline)
                    use_anisotropy_gate = True
                mode = "hybrid_rrf"
            except Exception as exc:
                vec_ranks = {}
                vec_scores = {}
                top_vec_sim = 0.0
                vec_baseline = 0.0
                top_vec_excess = 0.0
                use_anisotropy_gate = False
                query_vector = None
                mode = "fts_only_degraded"
                degraded_reason = f"vector_search_failed:{type(exc).__name__}: {str(exc)[:160]}"
        elif self.embedder_init_error:
            degraded_reason = self.embedder_init_error
        elif self.vector_index is not None:
            rebuild_reason = getattr(self.vector_index, "rebuild_required_reason", None)
            if rebuild_reason:
                degraded_reason = f"vector_rebuild_required:{rebuild_reason}"

        def _vec_signal_passes(mid: str) -> bool:
            sim = vec_scores.get(mid, 0.0)
            if sim < VEC_ONLY_MIN_SIM:
                return False
            if top_vec_sim >= VEC_PRUNE_MIN_TOP_SIM and sim < VEC_MIN_RELATIVE_SIM * top_vec_sim:
                return False
            if use_anisotropy_gate:
                if top_vec_excess < VEC_FLAT_MIN_EXCESS:
                    return False
                excess = max(0.0, sim - vec_baseline)
                if excess < VEC_MIN_RELATIVE_SIM * top_vec_excess:
                    return False
            return True

        # ---- Stage 0: L0 injection (pinned + short-lived WAL staging) ----
        l0_items: list[MemoryItem] = []
        l0_tokens = 0
        for item in self.db.fetch_l0_pinned(l0_vaults, allow_sensitive_vault, now_iso=now_iso):
            if item.ttl_expires_at and parse_iso_utc(item.ttl_expires_at) <= now:
                exclude(item, "EXPIRED_TTL")
                continue
            if l0_mode == "relevant":
                mid = item.memory_id
                is_relevant = (
                    mid in ent_ranks
                    or mid in fts_ranks
                    or (mid in vec_ranks and _vec_signal_passes(mid))
                )
                if not is_relevant:
                    exclude(item, "L0_NOT_RELEVANT")
                    seen_ids.add(mid)
                    continue
            tokens = estimate_tokens(item.content)
            if l0_tokens + tokens > l0_budget:
                exclude(item, "BUDGET_EXCEEDED")
                continue
            l0_items.append(item)
            seen_ids.add(item.memory_id)
            l0_tokens += tokens
            selected_traces.append(
                SelectedTrace(
                    memory_id=item.memory_id,
                    vault_id=item.vault_id,
                    layer="l0_pinned",
                    memory_type=item.memory_type.value,
                    score=1.0,
                    decay=1.0,
                    tokens_est=tokens,
                    recall_count=item.recall_count,
                    mention_count=item.mention_count,
                    mention_ema=round(compute_effective_mention_ema(item.mention_ema, item.last_mentioned_at, now), 4),
                    freq_boost=1.0,
                    reason="L0_PINNED",
                )
            )

        cutoff_iso = (now - timedelta(minutes=hot_buffer_minutes)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        staging_audit: list[tuple[str, MemoryItem]] = []
        for item in self.db.fetch_staging_hot_buffer(
            route.primary_vault,
            cutoff_iso,
            allow_sensitive_vault=allow_sensitive_vault,
            now_iso=now_iso,
            audit_exclusions=staging_audit,
        ):
            if item.memory_id in seen_ids:
                continue
            tokens = estimate_tokens(item.content)
            if l0_tokens + tokens > l0_budget:
                exclude(item, "BUDGET_EXCEEDED")
                continue
            l0_items.append(item)
            seen_ids.add(item.memory_id)
            l0_tokens += tokens
            selected_traces.append(
                SelectedTrace(
                    memory_id=item.memory_id,
                    vault_id=item.vault_id,
                    layer="l0_staging",
                    memory_type=item.memory_type.value,
                    score=1.0,
                    decay=1.0,
                    tokens_est=tokens,
                    recall_count=item.recall_count,
                    mention_count=item.mention_count,
                    mention_ema=round(compute_effective_mention_ema(item.mention_ema, item.last_mentioned_at, now), 4),
                    freq_boost=1.0,
                    reason="L0_HOT_BUFFER",
                )
            )
        for reason, item in staging_audit:
            if item.memory_id not in seen_ids:
                exclude(item, reason)

        if route.is_mixed and route.secondary_vault:
            secondary_audit: list[tuple[str, MemoryItem]] = []
            secondary_safe = self.db.fetch_staging_hot_buffer(
                route.secondary_vault,
                cutoff_iso,
                allow_sensitive_vault=None,
                now_iso=now_iso,
                audit_exclusions=secondary_audit,
            )
            for item in secondary_safe:
                exclude(item, "BLOCKED_BY_VAULT")
            for reason, item in secondary_audit:
                exclude(item, reason)

        main_candidate_ids = list(dict.fromkeys([*fts_ranks.keys(), *ent_ranks.keys(), *vec_ranks.keys()]))
        main_candidate_set = set(main_candidate_ids)
        candidate_map = self.db.get_memories_by_ids(main_candidate_ids)

        # Independent bounded audit probes never enter RRF or consume slots.
        audit_ids: list[str] = [mid for mid, _ in self.db.fts_search(query, limit=20)]
        if query_vector is not None and self.vector_index is not None:
            try:
                audit_ids.extend(mid for mid, _ in self.vector_index.search(query_vector, top_k=20))
            except Exception:
                pass
        audit_ids = list(dict.fromkeys(mid for mid in audit_ids if mid not in main_candidate_set))

        # ---- Stage 2: hard gate + RRF x decay on the main channel ----
        scored: list[tuple[float, float, float, dict[str, int], MemoryItem]] = []
        for mid in main_candidate_ids:
            if mid in seen_ids:
                continue
            item = candidate_map.get(mid)
            if item is None:
                key = (mid, "DELETED_OR_MISSING")
                if key not in excluded_keys:
                    excluded_keys.add(key)
                    excluded_traces.append(
                        ExcludedTrace(memory_id=mid, vault_id="unknown", reason="DELETED_OR_MISSING")
                    )
                continue

            allowed, reject_reason = check_hard_gate(item, route, ancestors, now)
            if not allowed:
                exclude(item, reject_reason or "BLOCKED")
                continue

            # Prune weak vector-only matches (noise floor, relative tail drop, and
            # model-agnostic anisotropy excess-similarity separation).
            vec_sim = vec_scores.get(mid, 0.0)
            if mid in vec_ranks and mid not in fts_ranks and mid not in ent_ranks:
                if not _vec_signal_passes(mid):
                    exclude(item, "LOW_RELEVANCE")
                    continue

            # Prune weak FTS tail matches when the top FTS hit is strongly matched
            # and neither entity matching nor strong vector similarity corroborates it.
            # For 2-hit queries, require an extreme BM25 gap (<10% of >=20 top) so
            # genuine dual-fact queries are preserved while single-bigram noise drops.
            if use_anisotropy_gate and top_vec_excess >= VEC_FLAT_MIN_EXCESS:
                strong_vec_corroboration = (
                    vec_sim >= VEC_ONLY_MIN_SIM
                    and max(0.0, vec_sim - vec_baseline) >= VEC_CORROBORATE_MIN_RELATIVE_SIM * top_vec_excess
                )
            else:
                strong_vec_corroboration = (
                    vec_sim >= VEC_ONLY_MIN_SIM
                    and (
                        top_vec_sim < VEC_PRUNE_MIN_TOP_SIM
                        or vec_sim >= VEC_CORROBORATE_MIN_RELATIVE_SIM * top_vec_sim
                    )
                )
            if (
                mid in fts_ranks
                and mid not in ent_ranks
                and not strong_vec_corroboration
            ):
                item_abs_bm25 = abs(fts_scores.get(mid, 0.0))
                weak_multi_hit = (
                    len(effective_fts_hits) >= 3
                    and top_fts_abs_bm25 >= FTS_PRUNE_MIN_TOP_BM25
                    and item_abs_bm25 < FTS_MIN_RELATIVE_BM25 * top_fts_abs_bm25
                )
                weak_two_hit = (
                    len(effective_fts_hits) == 2
                    and top_fts_abs_bm25 >= FTS_TWO_HIT_MIN_TOP_BM25
                    and item_abs_bm25 < FTS_TWO_HIT_MIN_RELATIVE_BM25 * top_fts_abs_bm25
                )
                if weak_multi_hit or weak_two_hit:
                    exclude(item, "LOW_RELEVANCE")
                    continue

            ranks: dict[str, int] = {}
            rrf_score = 0.0
            if mid in fts_ranks:
                ranks["fts"] = fts_ranks[mid]
                rrf_score += W_FTS / (RRF_K + fts_ranks[mid])
            if mid in ent_ranks:
                ranks["ent"] = ent_ranks[mid]
                rrf_score += W_ENTITY / (RRF_K + ent_ranks[mid])
            if mid in vec_ranks:
                ranks["vec"] = vec_ranks[mid]
                rrf_score += W_VECTOR / (RRF_K + vec_ranks[mid])

            decay = compute_decay(item, now)
            freq_boost = compute_freq_boost(item, now)
            final_score = (
                rrf_score
                * decay
                * freq_boost
                * (0.85 + 0.15 * item.confidence)
            )
            scored.append((final_score, decay, freq_boost, ranks, item))

            if item.memory_type == MemoryType.PROCEDURAL:
                val_dt = parse_iso_utc(item.last_validated_at)
                if (now - val_dt).total_seconds() / 86400.0 > PROCEDURAL_REVIEW_DAYS:
                    needs_review_ids.append(item.memory_id)

        audit_map = self.db.get_memories_by_ids(audit_ids)
        for mid in audit_ids:
            if mid in seen_ids:
                continue
            item = audit_map.get(mid)
            if item is None:
                key = (mid, "DELETED_OR_MISSING")
                if key not in excluded_keys:
                    excluded_keys.add(key)
                    excluded_traces.append(
                        ExcludedTrace(memory_id=mid, vault_id="unknown", reason="DELETED_OR_MISSING")
                    )
                continue
            allowed, reject_reason = check_hard_gate(item, route, ancestors, now)
            if not allowed:
                exclude(item, reject_reason or "BLOCKED")

        scored.sort(key=lambda tup: tup[0], reverse=True)

        # ---- Stage 3: budgeted packing with Mixed 70/30 and dedupe ----
        l1_budget = max(0, total_budget - l0_tokens)
        primary_budget = int(l1_budget * 0.70) if route.is_mixed else l1_budget
        secondary_budget = l1_budget - primary_budget if route.is_mixed else 0

        l1_items: list[MemoryItem] = []
        l1_tokens = 0
        primary_used = 0
        secondary_used = 0
        accepted_token_sets: list[list[str]] = [self.tokenizer.tokenize(item.content) for item in l0_items]

        top_l1_score = 0.0
        top_l1_ranks: dict[str, int] = {}
        for final_score, decay, freq_boost, ranks, item in scored:
            if max_l1_items is not None and len(l1_items) >= max_l1_items:
                exclude(item, "BUDGET_EXCEEDED")
                continue
            if min_l1_score > 0.0 and final_score < min_l1_score:
                exclude(item, "SCORE_FLOOR")
                continue
            top_has_entity_corroboration = "ent" in top_l1_ranks and len(top_l1_ranks) >= 2
            min_items_before_tail_prune = 1 if top_has_entity_corroboration else 2
            if (
                len(l1_items) >= min_items_before_tail_prune
                and top_l1_score > 0.0
                and len(ranks) == 1
                and "ent" not in ranks
                and final_score < L1_MIN_RELATIVE_SCORE * top_l1_score
            ):
                exclude(item, "LOW_RELEVANCE")
                continue
            item_tokens = self.tokenizer.tokenize(item.content)
            if any(jaccard_token_overlap(item_tokens, previous) > 0.80 for previous in accepted_token_sets):
                exclude(item, "DUPLICATE")
                continue
            tokens = estimate_tokens(item.content)
            pack_item = item
            select_reason = "TOP_RRF"
            is_secondary = bool(route.is_mixed and route.secondary_vault and item.vault_id == route.secondary_vault)
            if is_secondary:
                if secondary_used + tokens > secondary_budget:
                    exclude(item, "BUDGET_EXCEEDED")
                    continue
                secondary_used += tokens
            else:
                if primary_used + tokens > primary_budget:
                    if not l1_items and primary_budget >= OVERSIZED_TRUNCATE_MIN_BUDGET:
                        truncated = _truncate_to_token_budget(item.content, primary_budget)
                        pack_item = item.model_copy(update={"content": truncated})
                        tokens = estimate_tokens(pack_item.content)
                        select_reason = "TOP_RRF_TRUNCATED"
                    else:
                        exclude(item, "BUDGET_EXCEEDED")
                        continue
                primary_used += tokens

            l1_items.append(pack_item)
            if top_l1_score == 0.0:
                top_l1_score = final_score
                top_l1_ranks = dict(ranks)
            seen_ids.add(item.memory_id)
            accepted_token_sets.append(item_tokens)
            l1_tokens += tokens
            selected_traces.append(
                SelectedTrace(
                    memory_id=item.memory_id,
                    vault_id=item.vault_id,
                    layer="l1_rrf",
                    memory_type=item.memory_type.value,
                    score=round(final_score, 6),
                    decay=round(decay, 4),
                    ranks=ranks,
                    tokens_est=tokens,
                    recall_count=item.recall_count,
                    mention_count=item.mention_count,
                    mention_ema=round(compute_effective_mention_ema(item.mention_ema, item.last_mentioned_at, now), 4),
                    freq_boost=round(freq_boost, 6),
                    reason=select_reason,
                )
            )

        # ---- Stage 4: strict 1-hop expansion through the same hard gate ----
        if enable_1hop and l1_items and (l0_tokens + l1_tokens) < total_budget:
            seed_ids = [item.memory_id for item in l1_items[:3]]
            neighbors = self.db.get_1hop_neighbors(seed_ids, min_strength=0.7, limit=6)
            neighbor_ids = [nid for nid, _, _ in neighbors if nid not in seen_ids]
            neighbor_map = self.db.get_memories_by_ids(neighbor_ids)
            added_1hop = 0
            for neighbor_id, relation_type, strength in neighbors:
                if added_1hop >= 2 or neighbor_id in seen_ids:
                    continue
                neighbor = neighbor_map.get(neighbor_id)
                if neighbor is None:
                    continue
                allowed, reject_reason = check_hard_gate(neighbor, route, ancestors, now)
                if not allowed:
                    exclude(neighbor, reject_reason or "BLOCKED")
                    continue
                tokens = estimate_tokens(neighbor.content)
                if l0_tokens + l1_tokens + tokens > total_budget:
                    exclude(neighbor, "BUDGET_EXCEEDED")
                    continue
                l1_items.append(neighbor)
                seen_ids.add(neighbor.memory_id)
                l1_tokens += tokens
                added_1hop += 1
                selected_traces.append(
                    SelectedTrace(
                        memory_id=neighbor.memory_id,
                        vault_id=neighbor.vault_id,
                        layer="l1_1hop",
                        memory_type=neighbor.memory_type.value,
                        score=round(strength, 4),
                        decay=round(compute_decay(neighbor, now), 4),
                        tokens_est=tokens,
                        recall_count=neighbor.recall_count,
                        mention_count=neighbor.mention_count,
                        mention_ema=round(compute_effective_mention_ema(neighbor.mention_ema, neighbor.last_mentioned_at, now), 4),
                        freq_boost=round(compute_freq_boost(neighbor, now), 6),
                        reason=f"1HOP_{relation_type.upper()}",
                    )
                )

        # ---- Stage 5: separate pending-conflict slot ----
        conflict_items = self.db.fetch_conflicts_pending(allowed_vaults, allow_sensitive_vault)[:2]

        pin_candidate_items = self.db.list_pin_candidates(
            allowed_vaults,
            min_mentions=3,
            min_confidence=0.80,
            include_sensitive=False,
            limit=50,
            now_iso=now_iso,
        )
        pin_suggestions = rank_pin_candidates(
            pin_candidate_items,
            now_utc=now,
            min_ema=1.5,
            limit=3,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        report = ContextPackReport(
            vault=route.primary_vault,
            mode=mode,
            degraded_reason=degraded_reason,
            is_mixed=route.is_mixed,
            route_source=route.source,
            latency_ms=latency_ms,
            tokens_used={"l0": l0_tokens, "l1": l1_tokens, "total": l0_tokens + l1_tokens, "budget": total_budget},
            selected=selected_traces,
            excluded=excluded_traces,
            conflicts_pending=[
                {"memory_id": conflict.memory_id, "vault_id": conflict.vault_id, "content": conflict.content}
                for conflict in conflict_items
            ],
            needs_review_ids=sorted(set(needs_review_ids)),
            pin_suggestions=pin_suggestions,
        )

        recalled_ids = [item.memory_id for item in l1_items]
        if persist_audit:
            self.db.persist_pack_audit(
                recalled_memory_ids=recalled_ids,
                event_type="pack",
                vault_id=route.primary_vault,
                report_dict=report.model_dump(),
                query_text=query,
                latency_ms=latency_ms,
            )
        elif recalled_ids:
            self.db.bump_recall_stats(recalled_ids)

        rendered = _render_context_pack(l0_items, l1_items, conflict_items, route)
        return ContextPack(
            l0_items=l0_items,
            l1_items=l1_items,
            conflict_items=conflict_items,
            rendered_context=rendered,
            report=report,
        )


def _render_context_pack(
    l0_items: list[MemoryItem],
    l1_items: list[MemoryItem],
    conflict_items: list[MemoryItem],
    route: RouteDecision,
) -> str:
    sections: list[str] = [f"# Memory Context (vault: {route.primary_vault})"]
    if l0_items:
        lines = ["## L0 Core Rules & Hot Buffer"]
        for m in l0_items:
            tag = "HOT" if m.status.value == "staging" else m.vault_id
            lines.append(f"- [{tag}/{m.memory_type.value}] {m.content}")
        sections.append("\n".join(lines))
    if l1_items:
        lines = ["## L1 Relevant Memories"]
        for m in l1_items:
            scope = f" (scope: {m.context_scope})" if m.context_scope else ""
            lines.append(f"- [{m.vault_id}/{m.memory_type.value}] {m.content}{scope}")
        sections.append("\n".join(lines))
    if conflict_items:
        lines = ["## Pending Conflicts (Ask User Before Assuming)"]
        for c in conflict_items:
            lines.append(f"- [CONFLICT/{c.vault_id}] {c.content}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
