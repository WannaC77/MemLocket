"""Zero-C-extension bilingual tokenizer for SQLite FTS5 and token estimator."""

from __future__ import annotations

import math
import re
from typing import Iterable

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
_SPLIT_SUB_RE = re.compile(r"[_\-.]+")

# Lightweight high-frequency Chinese & English query stopwords (used only at query time)
_SINGLE_CHAR_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "吗",
        "呢",
        "吧",
        "啊",
        "哦",
        "我",
        "你",
        "他",
        "她",
        "它",
        "是",
        "在",
        "有",
        "和",
        "与",
        "就",
        "都",
        "这",
        "那",
        "么",
        "什",
        "怎",
        "哪",
    }
)

_QUERY_STOPWORDS = frozenset(
    {
        *_SINGLE_CHAR_STOPWORDS,
        "一个",
        "怎么",
        "怎么办",
        "什么",
        "是什么",
        "如何",
        "为什么",
        "可以",
        "帮我",
        "请问",
        "一下",
        "喜欢",
        "平时",
        "最近",
        "个人",
        "去哪",
        "还是",
        "或者",
        "以及",
        "关于",
        "对于",
        "这个",
        "那个",
        "这些",
        "那些",
        "有点",
        "比较",
        "一般",
        "通常",
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
        "have",
        "has",
        "had",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "as",
        "about",
        "into",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "why",
        "when",
        "where",
        "now",
        "also",
        "many",
        "much",
    }
)
QUERY_STOPWORDS = _QUERY_STOPWORDS


class BilingualTokenizer:
    """Produces space-delimited tokens suitable for SQLite FTS5 unicode61.

    - Chinese text is segmented into overlapping 2-grams (so 2-char Chinese words
      always hit FTS5 inverted indexes with zero C extensions), plus optional jieba.
    - English and code identifiers keep both full tokens (e.g. 'bge-m3', '_multiarray_umath')
      and split sub-tokens ('bge', 'm3', 'multiarray', 'umath').
    """

    def __init__(self, use_jieba: bool = False) -> None:
        self._jieba = None
        self.mode = "cjk_bigram_v1"
        if use_jieba:
            try:
                import jieba  # type: ignore

                self._jieba = jieba
                self.mode = "cjk_bigram_jieba_v1"
            except ImportError:
                # Gracefully degrade to zero-dependency CJK bigram
                self._jieba = None

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        tokens: list[str] = []

        # 1. English / numeric / code identifiers
        for match in _ALNUM_RE.finditer(text):
            raw = match.group(0).lower().strip(".-")
            if not raw:
                continue
            tokens.append(raw)
            if "_" in raw or "-" in raw or "." in raw:
                for sub in _SPLIT_SUB_RE.split(raw):
                    if len(sub) >= 2 and sub != raw:
                        tokens.append(sub)

        # 2. Chinese segments
        for match in _CJK_RE.finditer(text):
            seg = match.group(0)
            n = len(seg)
            if n == 1:
                tokens.append(seg)
            else:
                for i in range(n - 1):
                    tokens.append(seg[i : i + 2])
                if self._jieba is not None:
                    for word in self._jieba.cut_for_search(seg):
                        w = word.strip()
                        if len(w) >= 2:
                            tokens.append(w)

        return tokens

    def to_fts_string(self, text: str) -> str:
        """Convert arbitrary text into space-joined FTS5 index payload."""
        return " ".join(self.tokenize(text))

    def build_fts_query(self, query: str, max_terms: int = 24) -> str:
        """Build an injection-safe FTS5 MATCH query string with boundary-noise pruning."""
        if not query:
            return ""
        raw_tokens: list[str] = []
        # 1. Alphanumeric / code tokens
        for match in _ALNUM_RE.finditer(query):
            raw = match.group(0).lower().strip(".-")
            if not raw:
                continue
            raw_tokens.append(raw)
            if "_" in raw or "-" in raw or "." in raw:
                for sub in _SPLIT_SUB_RE.split(raw):
                    if len(sub) >= 2 and sub != raw:
                        raw_tokens.append(sub)

        # 2. Chinese segments: avoid cross-word garbage bigrams (e.g. "算和"/"格是"/"用什")
        for match in _CJK_RE.finditer(query):
            seg = match.group(0)
            n = len(seg)
            if n == 1:
                raw_tokens.append(seg)
            elif self._jieba is not None:
                for word in self._jieba.cut_for_search(seg):
                    w = word.strip()
                    if not w or w in _QUERY_STOPWORDS:
                        continue
                    if len(w) >= 2:
                        raw_tokens.append(w)
                        if len(w) >= 3:
                            for i in range(len(w) - 1):
                                raw_tokens.append(w[i : i + 2])
            else:
                for i in range(n - 1):
                    bg = seg[i : i + 2]
                    if bg[0] in _SINGLE_CHAR_STOPWORDS or bg[1] in _SINGLE_CHAR_STOPWORDS:
                        continue
                    raw_tokens.append(bg)

        seen: set[str] = set()
        filtered: list[str] = []
        for tok in raw_tokens:
            if tok in seen or tok in _QUERY_STOPWORDS:
                continue
            seen.add(tok)
            filtered.append(tok)
            if len(filtered) >= max_terms:
                break

        # Fallback if all tokens were stopwords / pruned
        if not filtered:
            for tok in self.tokenize(query):
                if tok not in seen:
                    seen.add(tok)
                    filtered.append(tok)
                    if len(filtered) >= max_terms:
                        break

        if not filtered:
            return ""

        escaped = ['"' + tok.replace('"', '""') + '"' for tok in filtered]
        return " OR ".join(escaped)


def estimate_tokens(text: str) -> int:
    """Conservative token count estimator for Chinese + English mixed text."""
    if not text:
        return 0
    cjk_chars = sum(len(m.group(0)) for m in _CJK_RE.finditer(text))
    other_chars = len(text) - cjk_chars
    # Conservative: ~1.25 tokens per CJK char, ~1 token per 3.5 ASCII chars
    return max(1, math.ceil(cjk_chars * 1.25 + other_chars / 3.5))


def jaccard_token_overlap(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0
