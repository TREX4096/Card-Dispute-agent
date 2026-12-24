"""BM25 search over policy/policy.md, used by the search_policy tool.

The policy document is split into sections at each markdown heading; the
`search_policy` tool returns the 3 best-matching sections for a query.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

_POLICY_PATH = Path(__file__).resolve().parents[2] / "policy" / "policy.md"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class PolicySection:
    heading: str
    text: str


def _parse_sections(markdown: str) -> list[PolicySection]:
    sections: list[PolicySection] = []
    heading: str | None = None
    buf: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("#"):
            if heading is not None:
                sections.append(PolicySection(heading, "\n".join(buf).strip()))
            heading = line.lstrip("#").strip()
            buf = []
        else:
            buf.append(line)
    if heading is not None:
        sections.append(PolicySection(heading, "\n".join(buf).strip()))
    return sections


class PolicySearch:
    """A small BM25 index over the policy document's sections."""

    def __init__(self, markdown: str | None = None) -> None:
        text = markdown if markdown is not None else _POLICY_PATH.read_text(encoding="utf-8")
        self.sections = _parse_sections(text)
        corpus = [_tokenize(f"{s.heading} {s.text}") for s in self.sections]
        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 3) -> list[PolicySection]:
        if not self.sections:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(self.sections)), key=lambda i: scores[i], reverse=True)
        return [self.sections[i] for i in ranked[:top_k]]


_default_search: PolicySearch | None = None


def _get_default_search() -> PolicySearch:
    global _default_search
    if _default_search is None:
        _default_search = PolicySearch()
    return _default_search


def search_policy(query: str, top_k: int = 3) -> list[PolicySection]:
    """Search the live policy document. Tools call this; tests that need a
    fixed, small document should build their own `PolicySearch(markdown=...)`
    instead of relying on this module-level singleton.
    """
    return _get_default_search().search(query, top_k)
