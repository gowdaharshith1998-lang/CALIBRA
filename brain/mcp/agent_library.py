"""Agent-library parser + ingestion.

Reads every `.claude/agents/**/*.md` file, parses its YAML frontmatter +
markdown body, and produces a small set of beliefs per agent that
describe what the agent does and when it's used. These are written to
the GLOBAL brain (they are facts about the toolchain, not project-
specific).

Output shape per agent:
    (agent_name, is_a, "agent")
    (agent_name, category, "<category>")
    (agent_name, specialty, "<one-line specialty>")
    (agent_name, used_for, "<use case>")  [potentially multiple]
    (agent_name, related_to, "<other agent>")  [potentially multiple]
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from brain.mcp.tools import CalibraTools

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_LIST_ITEM_RE = re.compile(r"^\s*-\s+(.+?)\s*$")


@dataclass
class AgentInfo:
    """Parsed view of one agent .md file."""

    name: str
    category: str  # subdirectory under .claude/agents/
    description: str  # one-line specialty (from frontmatter `description`)
    capabilities: list[str]
    use_cases: list[str]
    related: list[str]
    source_path: Path


def parse_agent_file(path: Path, agents_root: Path) -> AgentInfo | None:
    """Parse a single agent .md. Returns None on bad/empty file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    if not text.strip():
        return None

    name = path.stem
    try:
        category = path.relative_to(agents_root).parts[0]
    except ValueError:
        category = "uncategorized"

    description = ""
    capabilities: list[str] = []
    use_cases: list[str] = []
    related: list[str] = []

    m = _FRONTMATTER_RE.match(text)
    body = text[m.end() :] if m else text
    if m:
        fm = m.group(1)
        description = _extract_scalar(fm, "description") or ""
        # `name:` overrides path stem if present
        nm = _extract_scalar(fm, "name")
        if nm:
            name = nm
        capabilities = _extract_list(fm, "capabilities")

    # Mine the body for use cases and cross-references.
    use_cases.extend(_mine_use_cases(body))
    # The description itself is a high-quality use-case description.
    if description:
        use_cases.insert(0, description)
    related.extend(_mine_related_agents(body, exclude=name))

    return AgentInfo(
        name=name,
        category=category,
        description=description,
        capabilities=capabilities,
        use_cases=use_cases,
        related=related,
        source_path=path,
    )


def _extract_scalar(fm: str, key: str) -> str | None:
    """Extract a scalar field from YAML-ish frontmatter."""
    pat = re.compile(rf"^{re.escape(key)}\s*:\s*(.+?)\s*$", re.MULTILINE)
    m = pat.search(fm)
    if not m:
        return None
    val = m.group(1).strip()
    # Strip surrounding quotes
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        val = val[1:-1]
    return val


def _extract_list(fm: str, key: str) -> list[str]:
    """Extract a YAML list field. Returns [] if absent."""
    pat = re.compile(
        rf"^{re.escape(key)}\s*:\s*\n((?:\s+-\s+.+\n?)+)",
        re.MULTILINE,
    )
    m = pat.search(fm)
    if not m:
        return []
    items: list[str] = []
    for line in m.group(1).splitlines():
        m2 = _LIST_ITEM_RE.match(line)
        if m2:
            v = m2.group(1)
            if v.startswith("#"):
                continue  # comment-only line
            items.append(v.split("#", 1)[0].strip())
    return [x for x in items if x]


# Heuristics: lines like "Use this agent when ...", or "When to Use" sections.
_USE_HEADERS = re.compile(
    r"^#+\s*(when to use|use\s+(?:this|when)|usage|examples?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_USE_INLINE = re.compile(
    r"\b(?:use\s+(?:this\s+agent\s+)?(?:when|to|for)|specializes?\s+in|expert\s+(?:agent\s+)?(?:in|for)|specialist\s+(?:in|for)|specialized\s+in)\b\s+([^.\n]+?)(?:[.\n]|$)",
    re.IGNORECASE,
)


def _mine_use_cases(body: str) -> list[str]:
    """Extract a few short use-case strings from the body."""
    cases: list[str] = []
    for m in _USE_INLINE.finditer(body):
        s = m.group(1).strip()
        s = re.sub(r"\s+", " ", s)
        if 5 < len(s) < 160:
            cases.append(s)
        if len(cases) >= 5:
            break
    return cases


_AGENT_REF_RE = re.compile(r"`([a-z][a-z0-9_-]+)`|\b([a-z][a-z0-9_-]+)\s+agent\b")


def _mine_related_agents(body: str, exclude: str) -> list[str]:
    """Heuristic: pick out backtick'd identifiers that look like agent names."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _AGENT_REF_RE.finditer(body):
        cand = m.group(1) or m.group(2) or ""
        cand = cand.strip().lower()
        if not cand or cand == exclude or cand in seen:
            continue
        # Filter out obvious non-agents (English words, file extensions).
        if len(cand) < 3 or "_" not in cand and "-" not in cand:
            continue
        seen.add(cand)
        out.append(cand)
        if len(out) >= 8:
            break
    return out


def discover_agent_files(agents_root: Path) -> list[Path]:
    return sorted(agents_root.rglob("*.md"))


def ingest_agent_library(
    tools: CalibraTools,
    agents_root: Path,
) -> dict:
    """Parse every agent file and feed beliefs into the GLOBAL brain.

    Returns {parsed, failed, beliefs_added}. Idempotent: re-running won't
    double-count because we add beliefs by exact name, skipping ones
    already present.

    Optimization: we bypass observe()/route() and add beliefs directly.
    Routing through similarity would force an O(n^2) index rebuild for
    600+ ingestions and provides no value here — agent-derived beliefs
    have unique deterministic names.
    """
    from brain.core.belief import Belief
    from brain.core.categorical_belief import CategoricalBelief

    files = discover_agent_files(agents_root)
    parsed = 0
    failed = 0
    added = 0
    net = tools.store.global_brain

    def _add(name: str, value):
        nonlocal added
        if name in net.network.beliefs:
            # Strengthen existing belief by adding evidence directly.
            b = net.network.beliefs[name]
            if isinstance(b, CategoricalBelief) and isinstance(value, str):
                b.alphas[value] = b.alphas.get(value, 1.0) + 1.0
                b.n_updates = getattr(b, "n_updates", 0) + 1
            return
        if isinstance(value, (int, float)):
            b = Belief(name=name, mu=float(value), tau=2.0)
        else:
            b = CategoricalBelief(name=name, alphas={str(value): 2.0})
        net.add_memory(b)
        added += 1

    for f in files:
        info = parse_agent_file(f, agents_root)
        if info is None:
            failed += 1
            continue
        parsed += 1

        _add(f"{info.name}_is_a", "agent")
        _add(f"{info.name}_category", info.category)
        if info.description:
            _add(f"{info.name}_specialty", info.description[:200])
        for i, uc in enumerate(info.use_cases[:3]):
            key = f"{info.name}_used_for" if i == 0 else f"{info.name}_used_for_{i + 1}"
            _add(key, uc[:200])
        for i, rel in enumerate(info.related[:3]):
            key = f"{info.name}_related_to" if i == 0 else f"{info.name}_related_to_{i + 1}"
            _add(key, rel[:80])
        tools.store.mark_observed(_global_scope())

    # Single retriever invalidation at the end.
    try:
        net._invalidate_retriever()
    except AttributeError:
        pass
    return {"parsed": parsed, "failed": failed, "beliefs_added": added}


def _global_scope():
    from brain.mcp.persistence import Scope

    return Scope.GLOBAL


def recall_agent(
    tools: CalibraTools,
    task_description: str,
    limit: int = 5,
) -> dict:
    """Find the agents most relevant to a task description.

    Recall returns top-K beliefs (any belief from any agent). We aggregate
    by agent name (the prefix before the first `_`), summing similarity.
    """
    raw = tools.recall(task_description, limit=limit * 4, include_global=True)
    by_agent: dict[str, dict] = {}
    for r in raw["results"]:
        if r["scope"] != "global":
            continue
        belief = r["belief"]
        # Belief names look like "<agent>_<predicate>[_n]" — split on first "_"
        # but agent names themselves contain "-" rather than "_", so this is safe.
        agent = belief.split("_", 1)[0]
        slot = by_agent.setdefault(
            agent,
            {
                "agent": agent,
                "score": 0.0,
                "matched_beliefs": [],
                "specialty": None,
                "category": None,
                "related": [],
            },
        )
        slot["score"] += float(r["similarity"])
        slot["matched_beliefs"].append({"belief": belief, "similarity": r["similarity"]})

    # Pull metadata for the top agents from the brain directly.
    g = tools.store.global_brain.network.beliefs
    for agent, slot in by_agent.items():
        slot["specialty"] = _read_categorical_top(g.get(f"{agent}_specialty"))
        slot["category"] = _read_categorical_top(g.get(f"{agent}_category"))
        rel = []
        for k in (f"{agent}_related_to", f"{agent}_related_to_2", f"{agent}_related_to_3"):
            v = _read_categorical_top(g.get(k))
            if v:
                rel.append(v)
        slot["related"] = rel

    ranked = sorted(by_agent.values(), key=lambda x: x["score"], reverse=True)
    return {"ok": True, "task": task_description, "agents": ranked[:limit]}


def _read_categorical_top(belief) -> str | None:
    if belief is None or not hasattr(belief, "alphas"):
        return None
    if not belief.alphas:
        return None
    return max(belief.alphas.items(), key=lambda kv: kv[1])[0]
