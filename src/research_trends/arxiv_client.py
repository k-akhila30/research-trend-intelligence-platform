"""Minimal arXiv API client (export.arxiv.org).

Descriptive metadata returned by the arXiv API is CC0. The API terms ask for
at most one request every three seconds on a single connection; this client
enforces that delay. We store metadata only and link back to abstract pages;
paper PDFs are never redistributed.
"""

from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
USER_AGENT = "research-trend-intelligence-platform/0.1 (portfolio project; metadata only)"


@dataclass
class Paper:
    arxiv_id: str
    title: str
    abstract: str
    published: str  # ISO timestamp of first submission
    updated: str
    primary_category: str
    categories: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)

    @property
    def abstract_url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv_id}"


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_feed(xml_bytes: bytes) -> tuple[int, list[Paper]]:
    """Parse an arXiv Atom feed into (total_results, papers)."""
    root = ET.fromstring(xml_bytes)
    total_el = root.find(f"{OPENSEARCH}totalResults")
    total = int(total_el.text) if total_el is not None and total_el.text else 0
    papers: list[Paper] = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = _clean(entry.findtext(f"{ATOM}id"))
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
        primary_el = entry.find(f"{ARXIV}primary_category")
        primary = primary_el.get("term", "") if primary_el is not None else ""
        categories = [
            c.get("term", "") for c in entry.findall(f"{ATOM}category") if c.get("term")
        ]
        authors = [
            _clean(a.findtext(f"{ATOM}name"))
            for a in entry.findall(f"{ATOM}author")
        ]
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=_clean(entry.findtext(f"{ATOM}title")),
                abstract=_clean(entry.findtext(f"{ATOM}summary")),
                published=_clean(entry.findtext(f"{ATOM}published")),
                updated=_clean(entry.findtext(f"{ATOM}updated")),
                primary_category=primary,
                categories=categories,
                authors=[a for a in authors if a],
            )
        )
    return total, papers


class ArxivClient:
    """Rate-limited client: one request per `min_interval` seconds."""

    def __init__(self, min_interval: float = 3.1, timeout: float = 60.0):
        self.min_interval = min_interval
        self.timeout = timeout
        self._last_request_at = 0.0
        self.request_count = 0

    def query(
        self,
        search_query: str,
        start: int = 0,
        max_results: int = 100,
        sort_by: str = "submittedDate",
        sort_order: str = "ascending",
    ) -> tuple[int, list[Paper]]:
        wait = self.min_interval - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)
        params = urllib.parse.urlencode(
            {
                "search_query": search_query,
                "start": start,
                "max_results": max_results,
                "sortBy": sort_by,
                "sortOrder": sort_order,
            }
        )
        request = urllib.request.Request(
            f"{API_URL}?{params}", headers={"User-Agent": USER_AGENT}
        )
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    payload = resp.read()
                break
            except Exception as exc:  # transient network / 5xx: back off, retry
                last_error = exc
                time.sleep(min(60, 5 * (2**attempt)))
        else:
            raise RuntimeError(f"arXiv query failed after retries: {search_query}") from last_error
        self._last_request_at = time.monotonic()
        self.request_count += 1
        return parse_feed(payload)


def date_range_query(category: str, start_yyyymmdd: str, end_yyyymmdd: str) -> str:
    return (
        f"cat:{category} AND submittedDate:"
        f"[{start_yyyymmdd}0000 TO {end_yyyymmdd}2359]"
    )
