"""Built-in scrape tool for local web/source extraction."""

from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, quote_plus, unquote, urlparse
from urllib.request import Request, urlopen

from .safe_tool import ToolCall, ToolResult

_URL_RE = re.compile(r"https?://[^\s)>\"]+")
_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class ScrapedSource:
    title: str
    url: str
    text: str
    source_type: str = "web_page"

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "text": self.text,
            "source_type": self.source_type,
        }


def _plain_html(value: str) -> str:
    return html.unescape(_TAG_RE.sub("", value)).strip()


def _scrapling_fetch(url: str, *, max_chars: int) -> tuple[str, str]:
    from scrapling.fetchers import Fetcher

    page = Fetcher.get(url)
    title = ""
    try:
        title = str(page.css("title::text").get() or "").strip()
    except Exception:
        title = ""

    text = ""
    try:
        text = " ".join(
            str(item).strip() for item in page.css("body ::text").getall() if str(item).strip()
        )
    except Exception:
        text = ""

    if not text:
        try:
            text = _plain_html(page.body.decode("utf-8", errors="replace"))
        except Exception:
            text = str(getattr(page, "text", "") or "")

    return title, " ".join(text.split())[:max_chars]


def _clean_url(href: str) -> str:
    href = html.unescape(href)
    parsed = urlparse(href)
    if parsed.netloc == "duckduckgo.com" and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return unquote(target) if target else href
    if href.startswith("//duckduckgo.com/l/"):
        parsed = urlparse(f"https:{href}")
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return unquote(target) if target else f"https:{href}"
    return href


def _fetch_text(url: str, *, timeout: float = 10.0, max_chars: int = 5000) -> str:
    try:
        _, text = _scrapling_fetch(url, max_chars=max_chars)
        if text:
            return text
    except Exception:
        pass

    request = Request(url, headers={"User-Agent": "Calibra scrape/0.1"})
    with urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get("content-type", "")
        raw = response.read(max_chars * 2)
    text = raw.decode("utf-8", errors="replace")
    if "html" in content_type:
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
        text = _plain_html(text)
    return " ".join(text.split())[:max_chars]


def _title_from_url(url: str) -> str:
    parsed = urlparse(url)
    tail = parsed.path.rstrip("/").split("/")[-1]
    return tail or parsed.netloc or url


def _firecrawl_base_url() -> str:
    return os.environ.get("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev").rstrip("/")


def _firecrawl_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _firecrawl_post(path: str, payload: dict, *, timeout: float = 45.0) -> dict:
    url = f"{_firecrawl_base_url()}{path}"
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=_firecrawl_headers(),
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _source_from_firecrawl_item(item: dict, *, fallback_url: str = "") -> ScrapedSource:
    data = item.get("data") if isinstance(item.get("data"), dict) else item
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    url = str(data.get("url") or metadata.get("url") or metadata.get("sourceURL") or fallback_url)
    title = str(data.get("title") or metadata.get("title") or _title_from_url(url))
    text = str(
        data.get("markdown") or data.get("text") or data.get("html") or data.get("content") or ""
    )
    return ScrapedSource(title=title, url=url, text=" ".join(text.split())[:6000])


def firecrawl_scrape_urls(urls: tuple[str, ...], *, limit: int = 5) -> tuple[ScrapedSource, ...]:
    sources: list[ScrapedSource] = []
    for url in urls[:limit]:
        payload = {"url": url, "formats": ["markdown"], "onlyMainContent": True}
        result = _firecrawl_post("/v2/scrape", payload)
        sources.append(_source_from_firecrawl_item(result, fallback_url=url))
    return tuple(sources)


def firecrawl_search_and_scrape(query: str, *, limit: int = 5) -> tuple[ScrapedSource, ...]:
    urls = tuple(match.group(0).rstrip(".,") for match in _URL_RE.finditer(query))
    if urls:
        return firecrawl_scrape_urls(urls, limit=limit)

    result = _firecrawl_post("/v2/search", {"query": query, "limit": limit})
    raw_items = result.get("data") or result.get("results") or result
    if isinstance(raw_items, dict):
        raw_items = raw_items.get("data") or raw_items.get("results") or []
    if not isinstance(raw_items, list):
        raw_items = []
    return tuple(
        _source_from_firecrawl_item(item) for item in raw_items[:limit] if isinstance(item, dict)
    )


def _configured_provider(raw_provider: str | None = None) -> str:
    provider = (raw_provider or os.environ.get("CALIBRA_SCRAPE_PROVIDER") or "").strip().lower()
    if provider:
        return provider
    if os.environ.get("FIRECRAWL_API_KEY") or os.environ.get("FIRECRAWL_BASE_URL"):
        return "firecrawl"
    return "scrapling"


def scrape_urls(urls: tuple[str, ...], *, limit: int = 5) -> tuple[ScrapedSource, ...]:
    sources: list[ScrapedSource] = []
    for url in urls[:limit]:
        title = _title_from_url(url)
        try:
            scrapling_title, text = _scrapling_fetch(url, max_chars=5000)
            title = scrapling_title or title
        except Exception as exc:
            try:
                text = _fetch_text(url)
            except Exception:
                text = f"Could not fetch {url}: {exc}"
        sources.append(ScrapedSource(title=title, url=url, text=text))
    return tuple(sources)


def search_and_scrape(query: str, *, limit: int = 5) -> tuple[ScrapedSource, ...]:
    urls = tuple(match.group(0).rstrip(".,") for match in _URL_RE.finditer(query))
    if urls:
        return scrape_urls(urls, limit=limit)

    search_url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    request = Request(search_url, headers={"User-Agent": "Calibra scrape/0.1"})
    with urlopen(request, timeout=10.0) as response:
        page = response.read(25000).decode("utf-8", errors="replace")

    candidates: list[tuple[str, str]] = []
    for match in _RESULT_RE.finditer(page):
        title = _plain_html(match.group("title"))
        href = _clean_url(match.group("href"))
        if title and href.startswith("http"):
            candidates.append((title, href))
        if len(candidates) >= limit:
            break

    sources: list[ScrapedSource] = []
    for title, url in candidates:
        try:
            text = _fetch_text(url, timeout=8.0, max_chars=3500)
        except Exception:
            text = title
        sources.append(ScrapedSource(title=title, url=url, text=text))
    return tuple(sources)


class ScrapeTool:
    name = "scrape"
    action_types = ("scrape", "fetch_url")
    risk = "medium"

    def dry_run(self, call: ToolCall) -> ToolResult:
        query = str(call.args.get("query", ""))
        urls = tuple(str(item) for item in call.args.get("urls", ()) if str(item).strip())
        return ToolResult(
            call_id=call.id,
            ok=True,
            summary=f"would scrape {len(urls) or 1} source set for {query!r}",
            data={"dry_run": True, "query": query, "urls": urls},
        )

    def execute(self, call: ToolCall) -> ToolResult:
        query = str(call.args.get("query", ""))
        urls = tuple(str(item) for item in call.args.get("urls", ()) if str(item).strip())
        limit = int(call.args.get("limit", 5))
        provider = _configured_provider(str(call.args.get("provider", "") or ""))
        try:
            if provider == "firecrawl":
                sources = (
                    firecrawl_scrape_urls(urls, limit=limit)
                    if urls
                    else firecrawl_search_and_scrape(query, limit=limit)
                )
            elif provider in {"scrapling", "local", "default"}:
                sources = (
                    scrape_urls(urls, limit=limit)
                    if urls
                    else search_and_scrape(query, limit=limit)
                )
            else:
                return ToolResult(call.id, False, f"unknown scrape provider: {provider}")
        except Exception as exc:
            if provider == "firecrawl" and not call.args.get("provider"):
                try:
                    sources = (
                        scrape_urls(urls, limit=limit)
                        if urls
                        else search_and_scrape(query, limit=limit)
                    )
                    provider = "scrapling"
                except Exception:
                    return ToolResult(
                        call.id, False, f"scrape failed via firecrawl and fallback: {exc}"
                    )
            else:
                return ToolResult(call.id, False, f"scrape failed via {provider}: {exc}")
        return ToolResult(
            call_id=call.id,
            ok=True,
            summary=f"scraped {len(sources)} sources via {provider}",
            data={"provider": provider, "sources": tuple(source.to_dict() for source in sources)},
        )


__all__ = [
    "ScrapeTool",
    "ScrapedSource",
    "firecrawl_scrape_urls",
    "firecrawl_search_and_scrape",
    "scrape_urls",
    "search_and_scrape",
]
