"""Adapters for read-only user-provided source ingestion."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from hashlib import sha1
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import URLError

from .research_source import ResearchSource


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw)
    cleaned = re.sub(r"(?is)<style.*?>.*?</style>", " ", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _title_from_uri(uri: str) -> str:
    parsed = urlparse(uri)
    if parsed.path and parsed.path != "/":
        return parsed.path.rstrip("/").split("/")[-1] or parsed.netloc or uri
    return parsed.netloc or uri


def fetch_from_text(
    uri: str,
    text: str,
    *,
    source_type: str = "manual_text",
    title: str | None = None,
    metadata: dict | None = None,
) -> ResearchSource:
    """Build a :class:`ResearchSource` from already-fetched text."""

    if not uri.strip():
        raise ValueError("uri must be non-empty")
    if not text.strip():
        raise ValueError("text must be non-empty")

    normalized_title = (title or "").strip() or _title_from_uri(uri)
    digest = sha1(text.encode("utf-8")).hexdigest()[:12]
    return ResearchSource(
        id=f"research-{source_type}-{digest}",
        source_type=source_type,
        uri=uri,
        title=normalized_title,
        text=text,
        fetched_at=datetime.now(timezone.utc),
        metadata={
            "source_fetcher": "fetch_from_text",
            **(metadata or {}),
        },
    )


def fetch_url(url: str, *, timeout_seconds: int = 15) -> ResearchSource:
    """Optional live fetch path for web content.

    This function is intentionally conservative:
    - standard-library networking only
    - no crawling
    - no JS execution
    - user-provided URL required
    """

    parsed = urlparse(url)
    if not parsed.scheme.startswith("http"):
        raise ValueError("url must include http:// or https://")

    request = Request(url, headers={"User-Agent": "calibra-research-ingest/0.1"})
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read()
            charset = response.headers.get_content_charset() or "utf-8"
            html = raw.decode(charset, errors="replace")
            text = _strip_html(html)
    except URLError as exc:
        raise RuntimeError(f"failed to fetch URL: {url}") from exc

    if not text.strip():
        raise ValueError("fetched URL returned no readable text")

    return ResearchSource(
        id=f"web-{sha1(text.encode('utf-8')).hexdigest()[:12]}",
        source_type="web_page",
        uri=url,
        title=_title_from_uri(url),
        text=text,
        metadata={
            "source_fetcher": "fetch_url",
            "content_length": len(text),
        },
    )


__all__ = [
    "ResearchSource",
    "fetch_from_text",
    "fetch_url",
]
