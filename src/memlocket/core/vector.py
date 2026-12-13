"""Zero-dependency vector index and OpenAI-compatible embedder adapters."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from memlocket.core.tokenizer import BilingualTokenizer

_DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
_DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-zh-v1.5"
_FILE_LOCK_TIMEOUT_SECONDS = 10.0


class Embedder(ABC):
    """Pluggable text embedding provider."""

    model_id: str
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return float32 array of shape (len(texts), dim)."""


class HashTestEmbedder(Embedder):
    """Deterministic zero-dependency n-gram hashing embedder for offline tests & CI."""

    def __init__(self, dim: int = 256) -> None:
        self.model_id = f"hash-test-{dim}"
        self.dim = dim
        self._tok = BilingualTokenizer()

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in self._tok.tokenize(text):
                h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(h[:4], "little") % self.dim
                sign = 1.0 if (h[4] & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


@dataclass
class EmbedderConfig:
    """Environment-driven configuration for the OpenAI-compatible embedder."""

    api_key: str = ""
    base_url: str = _DEFAULT_OPENAI_BASE
    model: str = ""
    dim: int | None = None
    timeout_sec: float = 30.0
    batch_size: int = 64
    max_retries: int = 2

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "EmbedderConfig":
        source = os.environ if env is None else env

        def _float(name: str, default: float) -> float:
            try:
                return float(source.get(name) or default)
            except (TypeError, ValueError):
                return default

        def _int(name: str, default: int) -> int:
            try:
                return int(source.get(name) or default)
            except (TypeError, ValueError):
                return default

        dim_raw = source.get("MEMLOCKET_EMBED_DIM")
        try:
            dim = int(dim_raw) if dim_raw else None
        except (TypeError, ValueError):
            dim = None
        return cls(
            api_key=source.get("MEMLOCKET_EMBED_API_KEY")
            or source.get("OPENAI_API_KEY")
            or "",
            base_url=(
                source.get("MEMLOCKET_EMBED_BASE_URL")
                or source.get("OPENAI_BASE_URL")
                or _DEFAULT_OPENAI_BASE
            ).rstrip("/"),
            model=(source.get("MEMLOCKET_EMBED_MODEL") or "").strip(),
            dim=dim,
            timeout_sec=max(0.1, _float("MEMLOCKET_EMBED_TIMEOUT", 30.0)),
            batch_size=max(1, _int("MEMLOCKET_EMBED_BATCH_SIZE", 64)),
            max_retries=max(0, _int("MEMLOCKET_EMBED_MAX_RETRIES", 2)),
        )


class FastEmbedder(Embedder):
    """Optional local CPU ONNX embedder powered by fastembed (no API key)."""

    def __init__(
        self,
        model_name: str = _DEFAULT_FASTEMBED_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        cleaned_name = (model_name or _DEFAULT_FASTEMBED_MODEL).strip() or _DEFAULT_FASTEMBED_MODEL
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed; run: pip install 'memlocket[local-vec]'"
            ) from exc
        kwargs: dict[str, Any] = {"model_name": cleaned_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        if threads is not None:
            kwargs["threads"] = threads
        self._model = TextEmbedding(**kwargs)
        self.model_name = cleaned_name
        self.model_id = f"fastembed:{cleaned_name}"
        self.cache_dir = cache_dir
        self.threads = threads
        self.dim = 0
        probe = self.embed(["memlocket"])
        if probe.ndim != 2 or probe.shape[1] <= 0:
            raise RuntimeError(f"FastEmbedder returned an invalid probe shape: {probe.shape}")
        self.dim = int(probe.shape[1])

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = [np.asarray(vec, dtype=np.float32).reshape(-1) for vec in self._model.embed(texts)]
        if len(rows) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, received {len(rows)}")
        mat = np.vstack(rows).astype(np.float32, copy=False)
        if self.dim and mat.shape[1] != self.dim:
            raise ValueError(f"Embedding dim mismatch: expected {self.dim}, got {mat.shape[1]}")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (mat / norms).astype(np.float32, copy=False)


def build_embedder_from_env(env: dict[str, str] | None = None) -> "Embedder | None":
    """Build an embedder only when explicitly configured.

    Returning ``None`` when ``MEMLOCKET_EMBED_MODEL`` is absent for the default
    OpenAI backend is the offline safety contract: importing or starting the CLI
    must never trigger network I/O or local model downloads unexpectedly.
    """
    source = os.environ if env is None else env
    backend = (source.get("MEMLOCKET_EMBED_BACKEND") or "openai").strip().lower()
    if backend in {"none", "off"}:
        return None
    if backend in {"fastembed", "local"}:
        model_name = (
            source.get("MEMLOCKET_EMBED_MODEL") or _DEFAULT_FASTEMBED_MODEL
        ).strip() or _DEFAULT_FASTEMBED_MODEL
        cache_dir = (source.get("MEMLOCKET_EMBED_CACHE_DIR") or "").strip() or None
        threads_raw = (source.get("MEMLOCKET_EMBED_THREADS") or "").strip()
        threads: int | None = None
        if threads_raw:
            try:
                parsed_threads = int(threads_raw)
                if parsed_threads > 0:
                    threads = parsed_threads
            except ValueError:
                threads = None
        return FastEmbedder(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=threads,
        )
    if backend == "openai":
        config = EmbedderConfig.from_env(env)
        return OpenAICompatEmbedder(config=config) if config.model else None
    raise ValueError(f"Unsupported MEMLOCKET_EMBED_BACKEND: {backend!r}")


class OpenAICompatEmbedder(Embedder):
    """Standard-library OpenAI-compatible embeddings client."""

    def __init__(
        self,
        *,
        model: str = "",
        api_key: str = "",
        base_url: str = _DEFAULT_OPENAI_BASE,
        dim: int | None = None,
        timeout_sec: float = 30.0,
        batch_size: int = 64,
        max_retries: int = 2,
        config: EmbedderConfig | None = None,
    ) -> None:
        cfg = config or EmbedderConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
            dim=dim,
            timeout_sec=timeout_sec,
            batch_size=batch_size,
            max_retries=max_retries,
        )
        self.api_key = cfg.api_key
        self.base_url = (cfg.base_url or _DEFAULT_OPENAI_BASE).rstrip("/")
        self.model_id = cfg.model.strip()
        self.dim = max(0, int(cfg.dim or 0))
        self.timeout_sec = max(0.1, float(cfg.timeout_sec))
        self.batch_size = max(1, int(cfg.batch_size))
        self.max_retries = max(0, int(cfg.max_retries))
        self._dim_lock = threading.Lock()

    def _endpoint_url(self) -> str:
        root = self.base_url.rstrip("/")
        if root.endswith("/embeddings"):
            return root
        if not self.model_id:
            raise RuntimeError("MEMLOCKET_EMBED_MODEL is not configured")
        # A bare host gets the canonical /v1 prefix. Custom provider roots such
        # as /v3 or /v1beta/openai are preserved verbatim.
        from urllib.parse import urlsplit

        path = urlsplit(root).path.rstrip("/")
        if not path:
            return root + "/v1/embeddings"
        return root + "/embeddings"

    def _request_batch(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self.model_id, "input": batch}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self._endpoint_url(), data=body, headers=headers, method="POST"
        )
        attempts = self.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                    parsed = json.loads(response.read().decode("utf-8"))
                data = parsed.get("data") if isinstance(parsed, dict) else None
                if not isinstance(data, list) or not data:
                    raise RuntimeError("Embedding response missing data[]")
                ordered = sorted(data, key=lambda row: int(row.get("index", 0)))
                vectors: list[list[float]] = []
                for row in ordered:
                    vector = row.get("embedding") if isinstance(row, dict) else None
                    if not isinstance(vector, list) or not vector:
                        raise RuntimeError("Embedding response contains an invalid vector")
                    vectors.append([float(value) for value in vector])
                if len(vectors) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} embeddings, received {len(vectors)}"
                    )
                return vectors
            except urllib.error.HTTPError as exc:
                last_error = exc
                retryable = exc.code == 429 or exc.code in {500, 502, 503, 504}
                if not retryable or attempt >= attempts - 1:
                    detail = ""
                    try:
                        detail = exc.read().decode("utf-8", errors="replace")[:240]
                    except Exception:
                        pass
                    raise RuntimeError(f"Embedding HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt >= attempts - 1:
                    raise RuntimeError(f"Embedding request failed: {exc}") from exc
            delay = min(2.0, 0.25 * (2**attempt)) + random.uniform(0.0, 0.05)
            time.sleep(delay)
        raise RuntimeError(f"Embedding request failed: {last_error}")

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batches: list[np.ndarray] = []
        inferred_dim = self.dim
        for start in range(0, len(texts), self.batch_size):
            vectors = self._request_batch(texts[start : start + self.batch_size])
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim != 2:
                raise RuntimeError("Embedding provider returned a non-matrix payload")
            with self._dim_lock:
                if inferred_dim and arr.shape[1] != inferred_dim:
                    raise ValueError(
                        f"Embedding dim mismatch: expected {inferred_dim}, got {arr.shape[1]}"
                    )
                if not inferred_dim:
                    inferred_dim = int(arr.shape[1])
                    self.dim = inferred_dim
            batches.append(arr)
        return np.vstack(batches) if batches else np.zeros((0, self.dim), dtype=np.float32)


class VectorIndex(ABC):
    """Abstract ID-only vector index;正文 always lives in SQLite."""

    rebuild_required_reason: str | None = None

    @abstractmethod
    def upsert(self, memory_id: str, vector: np.ndarray) -> None:
        ...

    def upsert_batch(self, memory_ids: list[str], vectors: np.ndarray) -> None:
        for mid, vec in zip(memory_ids, vectors):
            self.upsert(mid, vec)

    @abstractmethod
    def delete(self, memory_id: str) -> None:
        ...

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 30,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        ...

    @abstractmethod
    def clear(self) -> None:
        ...


class NumpyVectorIndex(VectorIndex):
    """Cross-process-safe float16 cosine index backed by atomic sidecar files."""

    def __init__(self, base_path: str | Path, model_id: str, dim: int) -> None:
        raw_base = str(base_path)
        self._persistent = raw_base != ":memory:"
        base = Path(raw_base)
        self._base = base
        self.vec_path = Path(f"{base}.vec.npy") if self._persistent else None
        self.meta_path = Path(f"{base}.ids.json") if self._persistent else None
        self.lock_path = Path(f"{base}.vec.lock") if self._persistent else None
        self._legacy_vec_path = base.with_suffix(".vec.npy") if self._persistent else None
        self._legacy_meta_path = base.with_suffix(".ids.json") if self._persistent else None
        if self._persistent:
            assert self.vec_path and self.meta_path and self._legacy_vec_path and self._legacy_meta_path
            if not self.vec_path.exists() and self._legacy_vec_path.exists():
                if self._legacy_meta_path.exists():
                    self.vec_path = self._legacy_vec_path
                    self.meta_path = self._legacy_meta_path
        self.model_id = model_id
        self.dim = dim
        self._ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self._matrix: np.ndarray = np.zeros((0, dim), dtype=np.float16)
        self._lock = threading.RLock()
        self._loaded_signature: tuple[int, int, int, int] | None = None
        self.rebuild_required_reason: str | None = None
        self._load()

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        if not self._persistent or self.lock_path is None:
            yield
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o600)
        locked = False
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                deadline = time.monotonic() + _FILE_LOCK_TIMEOUT_SECONDS
                while True:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring vector lock: {self.lock_path}")
                        time.sleep(0.01 + random.uniform(0.0, 0.01))
            else:
                import fcntl

                deadline = time.monotonic() + _FILE_LOCK_TIMEOUT_SECONDS
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring vector lock: {self.lock_path}")
                        time.sleep(0.01 + random.uniform(0.0, 0.01))
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)

    def _signature(self) -> tuple[int, int, int, int] | None:
        if not self._persistent or self.meta_path is None or self.vec_path is None:
            return None
        try:
            meta = self.meta_path.stat()
            vec = self.vec_path.stat()
            return (meta.st_mtime_ns, meta.st_size, vec.st_mtime_ns, vec.st_size)
        except OSError:
            return None

    @staticmethod
    def _empty_matrix(dim: int) -> np.ndarray:
        return np.zeros((0, dim), dtype=np.float16)

    def _reset_memory(self) -> None:
        self._ids = []
        self._id_to_row = {}
        self._matrix = self._empty_matrix(self.dim)

    def _remove_sidecars(self) -> None:
        if not self._persistent:
            return
        for path in (self.vec_path, self.meta_path):
            if path is not None:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    def _load_unlocked(self) -> None:
        self._reset_memory()
        self._loaded_signature = None
        if not self._persistent or self.meta_path is None or self.vec_path is None:
            return
        if not (self.vec_path.exists() and self.meta_path.exists()):
            return
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            meta_model = str(meta.get("model_id") or "unknown")
            meta_dim = int(meta.get("dim", -1))
            if meta_model != self.model_id:
                # Model changed: stale coordinates are not comparable. Remove
                # them so a later rebuild starts from a clean, explicit state.
                self.rebuild_required_reason = f"model_mismatch:{meta_model}->{self.model_id}"
                self._remove_sidecars()
                return
            if self.dim > 0 and meta_dim != self.dim:
                self.rebuild_required_reason = f"dim_mismatch:{meta_dim}->{self.dim}"
                self._remove_sidecars()
                return
            if meta_dim <= 0:
                self.rebuild_required_reason = f"invalid_meta_dim:{meta_dim}"
                self._remove_sidecars()
                return
            if self.dim <= 0:
                # An auto-dimension embedder learns its size on first use; on
                # reopen the persisted metadata supplies the same dimension.
                self.dim = meta_dim
                self._matrix = self._empty_matrix(self.dim)
            ids = [str(mid) for mid in meta.get("ids", [])]
            loaded = np.load(self.vec_path, allow_pickle=False)
            if loaded.shape != (len(ids), self.dim) or len(set(ids)) != len(ids):
                self._remove_sidecars()
                return
            self._ids = ids
            self._id_to_row = {mid: idx for idx, mid in enumerate(ids)}
            self._matrix = loaded.astype(np.float16, copy=False)
            self._loaded_signature = self._signature()
            self.rebuild_required_reason = None
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            self._reset_memory()
            self._loaded_signature = None

    def _reload_if_stale(self) -> None:
        if not self._persistent:
            return
        current = self._signature()
        if current != self._loaded_signature:
            self._load_unlocked()

    def _load(self) -> None:
        with self._lock, self._file_lock():
            self._load_unlocked()

    @staticmethod
    def _atomic_replace(source: Path, destination: Path) -> None:
        """Atomically replace a file, tolerating transient Windows AV/read handles."""
        for attempt in range(10):
            try:
                os.replace(source, destination)
                return
            except PermissionError:
                if attempt >= 9:
                    raise
                time.sleep(0.015 * (attempt + 1))

    def _persist_unlocked(self) -> None:
        if not self._persistent or self.vec_path is None or self.meta_path is None:
            return
        self.vec_path.parent.mkdir(parents=True, exist_ok=True)
        nonce = f"{os.getpid()}.{threading.get_ident()}"
        tmp_vec = Path(f"{self.vec_path}.{nonce}.tmp")
        tmp_meta = Path(f"{self.meta_path}.{nonce}.tmp")
        try:
            with open(tmp_vec, "wb") as handle:
                np.save(handle, self._matrix, allow_pickle=False)
            payload = {"model_id": self.model_id, "dim": self.dim, "ids": self._ids}
            tmp_meta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            self._atomic_replace(tmp_vec, self.vec_path)
            self._atomic_replace(tmp_meta, self.meta_path)
            self._loaded_signature = self._signature()
        finally:
            for tmp in (tmp_vec, tmp_meta):
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v = v / norm
        return v.astype(np.float16)

    def upsert(self, memory_id: str, vector: np.ndarray) -> None:
        v = self._normalize(vector)
        with self._lock, self._file_lock():
            self._reload_if_stale()
            if self.dim <= 0:
                self.dim = int(v.shape[0])
                self._matrix = self._empty_matrix(self.dim)
            if v.shape[0] != self.dim:
                raise ValueError(f"Expected vector dim {self.dim}, got {v.shape[0]}")
            if memory_id in self._id_to_row:
                self._matrix[self._id_to_row[memory_id]] = v
            else:
                self._id_to_row[memory_id] = len(self._ids)
                self._ids.append(memory_id)
                self._matrix = (
                    v.reshape(1, self.dim)
                    if self._matrix.shape[0] == 0
                    else np.vstack([self._matrix, v.reshape(1, self.dim)])
                )
            self._persist_unlocked()

    def upsert_batch(self, memory_ids: list[str], vectors: np.ndarray) -> None:
        """Bulk upsert with one cross-process lock and one atomic flush."""
        if not memory_ids:
            return
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D vector matrix, got shape {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = (arr / norms).astype(np.float16)
        with self._lock, self._file_lock():
            self._reload_if_stale()
            if self.dim <= 0 and arr.shape[1] > 0:
                self.dim = int(arr.shape[1])
                self._matrix = self._empty_matrix(self.dim)
            if arr.shape != (len(memory_ids), self.dim):
                raise ValueError(f"Expected vectors shape ({len(memory_ids)}, {self.dim}), got {arr.shape}")
            new_rows: list[np.ndarray] = []
            for memory_id, vector in zip(memory_ids, normed):
                if memory_id in self._id_to_row:
                    self._matrix[self._id_to_row[memory_id]] = vector
                else:
                    self._id_to_row[memory_id] = len(self._ids)
                    self._ids.append(memory_id)
                    new_rows.append(vector)
            if new_rows:
                block = np.vstack(new_rows)
                self._matrix = (
                    block if self._matrix.shape[0] == 0 else np.vstack([self._matrix, block])
                )
            self._persist_unlocked()

    def delete(self, memory_id: str) -> None:
        with self._lock, self._file_lock():
            self._reload_if_stale()
            idx = self._id_to_row.pop(memory_id, None)
            if idx is None:
                return
            last_idx = len(self._ids) - 1
            if idx != last_idx:
                moved_id = self._ids[last_idx]
                self._ids[idx] = moved_id
                self._id_to_row[moved_id] = idx
                self._matrix[idx] = self._matrix[last_idx]
            self._ids.pop()
            self._matrix = self._matrix[:last_idx]
            self._persist_unlocked()

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 30,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        with self._lock, self._file_lock():
            self._reload_if_stale()
            if self._matrix.shape[0] == 0:
                return []
            if allowed_ids is not None and not allowed_ids:
                return []
            q = self._normalize(query_vector).astype(np.float32)
            if q.shape[0] != self.dim:
                raise ValueError(f"Expected query dim {self.dim}, got {q.shape[0]}")
            scores = self._matrix.astype(np.float32) @ q
            if allowed_ids is None:
                candidate_rows = np.arange(scores.shape[0])
            else:
                candidate_rows = np.fromiter(
                    (idx for idx, mid in enumerate(self._ids) if mid in allowed_ids),
                    dtype=np.int64,
                )
            if candidate_rows.size == 0:
                return []
            candidate_scores = scores[candidate_rows]
            k = min(top_k, candidate_scores.shape[0])
            if k == candidate_scores.shape[0]:
                local_order = np.argsort(-candidate_scores)
            else:
                part = np.argpartition(-candidate_scores, k - 1)[:k]
                local_order = part[np.argsort(-candidate_scores[part])]
            top_rows = candidate_rows[local_order]
            return [
                (self._ids[int(row)], float(scores[int(row)]))
                for row in top_rows
                if scores[int(row)] > 0.0
            ]

    def clear(self) -> None:
        with self._lock, self._file_lock():
            self._reset_memory()
            self._remove_sidecars()
            self._loaded_signature = None

    def ids(self) -> set[str]:
        with self._lock, self._file_lock():
            self._reload_if_stale()
            return set(self._ids)

    def __len__(self) -> int:
        with self._lock, self._file_lock():
            self._reload_if_stale()
            return len(self._ids)


__all__ = [
    "Embedder",
    "EmbedderConfig",
    "FastEmbedder",
    "HashTestEmbedder",
    "NumpyVectorIndex",
    "OpenAICompatEmbedder",
    "VectorIndex",
    "build_embedder_from_env",
]
