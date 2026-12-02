"""Optional external `NOT-SELF` Search Proxy for AΩD-Net curiosity-triggered lookups.

Strictly opt-in (disabled by default) and strictly outside `SELF`:
- Fires ONLY when `SELF` returns a grounded refusal (`chosen == -1`, `"?"`).
- Never scrapes HTML or bypasses anti-bot/CAPTCHA gates; only supports official
  JSON APIs (`GoogleCseSearchProxy` using the official Google Custom Search JSON
  API with user-supplied `GOOGLE_CSE_API_KEY` + `GOOGLE_CSE_CX`), a user-run local
  or remote JSON search proxy (`HttpJsonSearchProxy`), or deterministic offline
  fixtures (`OfflineFixtureSearchProxy`).
- Every snippet returned across `/net/bus` is tagged strictly under
  `SOURCE_SEARCH_PROXY = 5` so the user can inspect (`probe_source 5`) or remove
  (`remove_source 5`) search-derived routes without touching games, books, or user facts.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional

from aodnet.curriculum import SOURCE_SEARCH_PROXY


@dataclass(frozen=True)
class SearchHit:
    title: str
    snippet: str
    source_url: str = ""


class SearchProxy:
    """Base interface for optional external `NOT-SELF` search providers."""

    name: str = "disabled"

    def search(self, query: str, max_results: int = 3) -> list[SearchHit]:
        return []


class OfflineFixtureSearchProxy(SearchProxy):
    """Deterministic local fixture proxy for offline verification & reproducible demos."""

    name = "offline-fixture-proxy"

    def __init__(self, fixtures: dict[str, list[str]]) -> None:
        self.fixtures = {k.lower(): list(v) for k, v in fixtures.items()}
        self.queries_issued: list[str] = []

    def search(self, query: str, max_results: int = 3) -> list[SearchHit]:
        q = query.strip().lower()
        self.queries_issued.append(q)
        hits: list[SearchHit] = []
        for key, snippets in self.fixtures.items():
            if key in q or any(tok in q for tok in key.split() if len(tok) >= 4):
                for snip in snippets:
                    hits.append(SearchHit(title=key, snippet=snip, source_url=f"fixture://{key}"))
                    if len(hits) >= max_results:
                        return hits
        return hits


class GoogleCseSearchProxy(SearchProxy):
    """Official Google Custom Search JSON API client (`GOOGLE_CSE_API_KEY` + `GOOGLE_CSE_CX`)."""

    name = "google-cse-json-api"

    def __init__(
        self,
        api_key: Optional[str] = None,
        cx: Optional[str] = None,
        timeout_sec: float = 10.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("GOOGLE_CSE_API_KEY", "")
        self.cx = cx or os.environ.get("GOOGLE_CSE_CX", "")
        self.timeout_sec = timeout_sec
        if not self.api_key or not self.cx:
            raise ValueError(
                "GoogleCseSearchProxy requires GOOGLE_CSE_API_KEY and GOOGLE_CSE_CX "
                "(official Google Custom Search JSON API credentials)."
            )
        self.queries_issued: list[str] = []

    def search(self, query: str, max_results: int = 3) -> list[SearchHit]:
        q = query.strip()
        if not q:
            return []
        self.queries_issued.append(q)
        params = urllib.parse.urlencode(
            {
                "key": self.api_key,
                "cx": self.cx,
                "q": q,
                "num": max(1, min(int(max_results), 10)),
            }
        )
        url = f"https://www.googleapis.com/customsearch/v1?{params}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        hits: list[SearchHit] = []
        for item in payload.get("items", [])[:max_results]:
            hits.append(
                SearchHit(
                    title=str(item.get("title", "")),
                    snippet=str(item.get("snippet", "")),
                    source_url=str(item.get("link", "")),
                )
            )
        return hits


class HttpJsonSearchProxy(SearchProxy):
    """User-supplied HTTP JSON search proxy (e.g. local SearXNG or custom Google proxy).

    Expects `GET <base_url>?q=<query>&format=json` returning JSON with either
    `{"results": [{"title": ..., "content"|"snippet": ..., "url": ...}]}` or
    `{"items": [{"title": ..., "snippet": ..., "link": ...}]}`.
    """

    name = "http-json-search-proxy"

    def __init__(self, base_url: str, timeout_sec: float = 10.0) -> None:
        self.base_url = base_url.strip()
        if not (self.base_url.startswith("http://") or self.base_url.startswith("https://")):
            raise ValueError(f"search proxy URL must be http:// or https://, got {base_url!r}")
        self.timeout_sec = timeout_sec
        self.queries_issued: list[str] = []

    def search(self, query: str, max_results: int = 3) -> list[SearchHit]:
        q = query.strip()
        if not q:
            return []
        self.queries_issued.append(q)
        sep = "&" if "?" in self.base_url else "?"
        url = f"{self.base_url}{sep}{urllib.parse.urlencode({'q': q, 'format': 'json'})}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_items = payload.get("results") or payload.get("items") or []
        hits: list[SearchHit] = []
        for item in raw_items[:max_results]:
            snippet = str(item.get("snippet") or item.get("content") or "")
            if not snippet:
                continue
            hits.append(
                SearchHit(
                    title=str(item.get("title", "")),
                    snippet=snippet,
                    source_url=str(item.get("url") or item.get("link") or ""),
                )
            )
        return hits


def ask_with_optional_search(
    engine,
    vocab,
    prompt: str,
    proxy: Optional[SearchProxy] = None,
    max_tokens: int = 16,
    source_id: int = SOURCE_SEARCH_PROXY,
    repeat_ingest: int = 2,
) -> dict[str, object]:
    """Query `SELF` first; ONLY on grounded `?` refusal, optionally consult external `NOT-SELF` search proxy."""
    from aodnet.teacher import grounded_reply, ingest_text_corpus

    first = grounded_reply(engine, vocab, prompt, max_tokens=max_tokens)
    if first["reply"] != "?" or proxy is None:
        return {
            **first,
            "search_triggered": False,
            "search_provider": None,
            "search_hits": 0,
        }

    hits = proxy.search(prompt, max_results=3)
    if not hits:
        return {
            **first,
            "search_triggered": True,
            "search_provider": proxy.name,
            "search_hits": 0,
        }

    passages: list[str] = []
    for h in hits:
        for _ in range(max(1, int(repeat_ingest))):
            passages.append(h.snippet)
    ing = ingest_text_corpus(engine, vocab, passages, source_id=source_id, auto_rest=True)
    second = grounded_reply(engine, vocab, prompt, max_tokens=max_tokens)
    return {
        **second,
        "initial_refusal": first["reply"],
        "search_triggered": True,
        "search_provider": proxy.name,
        "search_hits": len(hits),
        "search_source_id": source_id,
        "search_tokens_ingested": ing["tokens_ingested"],
    }
