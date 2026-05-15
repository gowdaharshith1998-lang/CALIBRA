"""Detect agent framework + language from a GitHub repository.

Fetches a small set of manifest files from a repo's main or master branch via
GitHub's raw content URLs and runs regex matchers to identify the agent
framework, language, and rough compatibility signals. Never returns confidence
of exactly 1.0 — top is 0.95 because we never have the full picture from
manifest sniffing alone.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence
from urllib.parse import urlparse

import httpx


_GITHUB_URL_RE = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")

_HTTP_TIMEOUT = httpx.Timeout(5.0, connect=5.0)
_OVERALL_TIMEOUT_SECONDS = 30.0
_MAX_TOP_FILES = 10
_MANIFEST_FILES = (
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "Pipfile",
    "README.md",
    "README.rst",
)

_BRANCHES = ("main", "master")


@dataclass(frozen=True)
class EvidenceItem:
    file: str
    match: str


@dataclass(frozen=True)
class DetectionResult:
    framework: str
    agent_type: str
    language: str
    confidence: float
    evidence: tuple[EvidenceItem, ...]
    compatibility: dict[str, str]

    def to_dict(self) -> dict:
        return {
            "framework": self.framework,
            "agent_type": self.agent_type,
            "language": self.language,
            "confidence": self.confidence,
            "evidence": [asdict(item) for item in self.evidence],
            "compatibility": self.compatibility,
        }


@dataclass
class _Match:
    framework: str
    pattern: re.Pattern[str]
    weight: float


_FRAMEWORK_RULES: tuple[_Match, ...] = (
    _Match("LangGraph", re.compile(r"from\s+langgraph|import\s+langgraph|langgraph\s*>="), 0.35),
    _Match("LangGraph", re.compile(r"langgraph"), 0.15),
    _Match("AutoGen", re.compile(r"from\s+autogen|import\s+autogen|pyautogen"), 0.35),
    _Match("AutoGen", re.compile(r"autogen"), 0.15),
    _Match("CrewAI", re.compile(r"from\s+crewai|import\s+crewai|crewai\s*>="), 0.35),
    _Match("CrewAI", re.compile(r"crewai"), 0.15),
    _Match("OpenAI Agents", re.compile(r"from\s+openai\.agents|openai-agents|openai_agents"), 0.35),
    _Match("LlamaIndex", re.compile(r"from\s+llama_index|import\s+llama_index|llama-index"), 0.35),
)


_AGENT_CLASS_RE = re.compile(r"class\s+\w*Agent\b")


def _parse_github_url(url: str) -> tuple[str, str]:
    cleaned = url.strip()
    match = _GITHUB_URL_RE.match(cleaned)
    if match is None:
        raise ValueError(f"Not a GitHub repository URL: {url!r}")
    owner, repo = match.group(1), match.group(2)
    return owner, repo


def _raw_url(owner: str, repo: str, branch: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"


def _api_contents_url(owner: str, repo: str, branch: str) -> str:
    return f"https://api.github.com/repos/{owner}/{repo}/contents?ref={branch}"


_LANGUAGE_EXT_PRIORITY = (
    ("Python", {"py"}),
    ("TypeScript", {"ts", "tsx", "js", "jsx", "mjs"}),
    ("Go", {"go"}),
    ("Rust", {"rs"}),
)


def _detect_language(filenames: Iterable[str]) -> str:
    ext_counts: dict[str, int] = {}
    for name in filenames:
        if "." not in name:
            continue
        ext = name.rsplit(".", 1)[-1].lower()
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    if not ext_counts:
        return "Unknown"
    best_language = "Unknown"
    best_count = 0
    for language, extensions in _LANGUAGE_EXT_PRIORITY:
        total = sum(ext_counts.get(ext, 0) for ext in extensions)
        if total > best_count:
            best_language = language
            best_count = total
    return best_language


def _scan_text(text: str, file_name: str) -> tuple[list[tuple[str, float]], list[EvidenceItem]]:
    framework_hits: list[tuple[str, float]] = []
    evidence: list[EvidenceItem] = []
    seen: set[str] = set()
    for rule in _FRAMEWORK_RULES:
        m = rule.pattern.search(text)
        if m is None:
            continue
        framework_hits.append((rule.framework, rule.weight))
        if rule.framework not in seen:
            evidence.append(EvidenceItem(file=file_name, match=m.group(0)))
            seen.add(rule.framework)
    return framework_hits, evidence


def _aggregate_framework(hits: Sequence[tuple[str, float]]) -> tuple[str, float]:
    if not hits:
        return "Unknown", 0.0
    scores: dict[str, float] = {}
    for framework, weight in hits:
        scores[framework] = scores.get(framework, 0.0) + weight
    framework, score = max(scores.items(), key=lambda item: item[1])
    confidence = min(0.95, score)
    return framework, confidence


def _agent_type(text_bundle: str) -> str:
    classes = _AGENT_CLASS_RE.findall(text_bundle)
    if len(classes) >= 2:
        return "Multi-Agent"
    if len(classes) == 1:
        return "Single-Agent"
    return "Unknown"


def _fetch_text(
    client: httpx.Client, owner: str, repo: str, branch: str, path: str
) -> str | None:
    try:
        response = client.get(_raw_url(owner, repo, branch, path))
    except (httpx.HTTPError, httpx.TimeoutException):
        return None
    if response.status_code != 200:
        return None
    return response.text


def _list_top_level_python(
    client: httpx.Client, owner: str, repo: str, branch: str
) -> list[str]:
    try:
        response = client.get(_api_contents_url(owner, repo, branch))
    except (httpx.HTTPError, httpx.TimeoutException):
        return []
    if response.status_code != 200:
        return []
    try:
        items = response.json()
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    files: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "file":
            continue
        name = item.get("name")
        if isinstance(name, str) and name.endswith(".py"):
            files.append(name)
        if len(files) >= _MAX_TOP_FILES:
            break
    return files


def _all_top_level_filenames(
    client: httpx.Client, owner: str, repo: str, branch: str
) -> list[str]:
    try:
        response = client.get(_api_contents_url(owner, repo, branch))
    except (httpx.HTTPError, httpx.TimeoutException):
        return []
    if response.status_code != 200:
        return []
    try:
        items = response.json()
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    files: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if isinstance(name, str):
            files.append(name)
    return files


def _detect_branch(client: httpx.Client, owner: str, repo: str) -> str | None:
    for branch in _BRANCHES:
        try:
            response = client.head(_raw_url(owner, repo, branch, "README.md"))
        except (httpx.HTTPError, httpx.TimeoutException):
            continue
        if response.status_code == 200:
            return branch
    # Some repos lack README.md; fall back to checking pyproject or contents API.
    for branch in _BRANCHES:
        try:
            response = client.head(_raw_url(owner, repo, branch, "pyproject.toml"))
        except (httpx.HTTPError, httpx.TimeoutException):
            continue
        if response.status_code == 200:
            return branch
    for branch in _BRANCHES:
        try:
            response = client.get(_api_contents_url(owner, repo, branch))
        except (httpx.HTTPError, httpx.TimeoutException):
            continue
        if response.status_code == 200:
            return branch
    return None


class DetectionTimeoutError(Exception):
    """Raised when the overall scan exceeds the timeout budget."""


class RepositoryNotFoundError(Exception):
    """Raised when the repository is private, missing, or returns no fetchable manifest."""


def detect_from_github(
    url: str,
    *,
    client: httpx.Client | None = None,
) -> dict:
    """Scan a GitHub repository and return a detection result dict."""
    owner, repo = _parse_github_url(url)

    close_client = False
    if client is None:
        client = httpx.Client(timeout=_HTTP_TIMEOUT, follow_redirects=True)
        close_client = True

    try:
        import time as _time

        deadline = _time.monotonic() + _OVERALL_TIMEOUT_SECONDS

        branch = _detect_branch(client, owner, repo)
        if branch is None:
            return DetectionResult(
                framework="Unknown",
                agent_type="Unknown",
                language="Unknown",
                confidence=0.0,
                evidence=(
                    EvidenceItem(
                        file="github_api",
                        match="Repository not found or private",
                    ),
                ),
                compatibility=_unknown_compatibility(),
            ).to_dict()

        framework_hits: list[tuple[str, float]] = []
        evidence: list[EvidenceItem] = []
        bundled_text_chunks: list[str] = []
        files_seen: list[str] = []

        for manifest in _MANIFEST_FILES:
            if _time.monotonic() > deadline:
                raise DetectionTimeoutError("scan deadline exceeded")
            text = _fetch_text(client, owner, repo, branch, manifest)
            if text is None:
                continue
            files_seen.append(manifest)
            bundled_text_chunks.append(text)
            hits, ev = _scan_text(text, manifest)
            framework_hits.extend(hits)
            evidence.extend(ev)

        py_files = _list_top_level_python(client, owner, repo, branch)
        for py_file in py_files:
            if _time.monotonic() > deadline:
                raise DetectionTimeoutError("scan deadline exceeded")
            text = _fetch_text(client, owner, repo, branch, py_file)
            if text is None:
                continue
            files_seen.append(py_file)
            bundled_text_chunks.append(text)
            hits, ev = _scan_text(text, py_file)
            framework_hits.extend(hits)
            evidence.extend(ev)

        all_files = _all_top_level_filenames(client, owner, repo, branch)
        language = _detect_language(all_files or files_seen)
        framework, confidence = _aggregate_framework(framework_hits)
        agent_type = _agent_type("\n".join(bundled_text_chunks))

        compatibility = _compatibility_for(framework, language, bundled_text_chunks)
        capped_evidence = tuple(evidence[:5]) if evidence else ()

        return DetectionResult(
            framework=framework,
            agent_type=agent_type,
            language=language,
            confidence=round(confidence, 3),
            evidence=capped_evidence,
            compatibility=compatibility,
        ).to_dict()
    finally:
        if close_client:
            client.close()


def _unknown_compatibility() -> dict[str, str]:
    return {
        "graph_engine": "unknown",
        "python_runtime": "unknown",
        "dependencies": "unknown",
        "system_requirements": "unknown",
    }


def _compatibility_for(framework: str, language: str, chunks: Sequence[str]) -> dict[str, str]:
    bundle = "\n".join(chunks).lower()
    compat = _unknown_compatibility()
    if framework != "Unknown":
        compat["graph_engine"] = "compatible"
    if language == "Python":
        compat["python_runtime"] = "compatible"
    if "requirements" in " ".join(chunks).lower() or "[project.dependencies]" in bundle or "dependencies" in bundle:
        if "torch>=2" in bundle or "tensorflow>=2" in bundle:
            compat["dependencies"] = "unknown"
        else:
            compat["dependencies"] = "compatible"
    if "linux" in bundle or "darwin" in bundle or "windows" in bundle:
        compat["system_requirements"] = "compatible"
    return compat


__all__ = [
    "DetectionResult",
    "DetectionTimeoutError",
    "EvidenceItem",
    "RepositoryNotFoundError",
    "detect_from_github",
]
