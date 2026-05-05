import json
import sys
from pathlib import Path

import pytest

# Some environments run pytest with an import mode that doesn't include repo root.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.kalshi.dataset_loader import DatasetUnavailable, KalshiExample
from benchmarks.kalshi.runner import run_arm


class FakeClaude:
    def __init__(self, out: str = "0.73") -> None:
        self.out = out
        self.prompts: list[str] = []

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.out


class FakeClaudeConcurrent:
    def __init__(self, out: str = "0.5") -> None:
        self.out = out
        self.active = 0
        self.max_active = 0

    async def ask_async(self, prompt: str, semaphore) -> str:  # semaphore unused; runner wraps it
        import asyncio

        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        return self.out


def _examples(n: int) -> list[KalshiExample]:
    return [
        KalshiExample(
            id=f"ex_{i}",
            question=f"Q{i}?",
            description="",
            outcome=i % 2,
            category="Test",
            source_repo="2084Collective/kalshibench-v2",
        )
        for i in range(n)
    ]


def test_runner_baseline_arm_outputs_probability():
    claude = FakeClaude(out="0.81")
    recs = run_arm("claude-baseline", _examples(2), claude, concurrency=5)
    assert len(recs) == 2
    assert all(r.arm == "claude-baseline" for r in recs)
    assert recs[0].probability_yes == pytest.approx(0.81)
    assert all(r.used_recall_context is False for r in recs)


def test_runner_calibra_arm_uses_recall_context():
    claude = FakeClaude(out="0.33")

    class FakeCalibra:
        def __init__(self) -> None:
            self.observed: list[str] = []

        def observe_turn(self, text: str) -> None:
            self.observed.append(text)

        def recall_context(self, query: str, limit: int = 5) -> str:
            return "- belief = something (confidence=0.9)"

    def factory(_p: Path):
        return FakeCalibra()

    recs = run_arm(
        "calibra-on-claude",
        _examples(1),
        claude,
        concurrency=5,
        calibra_factory=factory,  # type: ignore[arg-type]
    )
    assert recs[0].used_recall_context is True
    assert "Recalled beliefs" in claude.prompts[0]
    assert "belief = something" in claude.prompts[0]


def test_runner_handles_dataset_load_failure(tmp_path: Path, monkeypatch):
    from benchmarks.kalshi import runner as runner_mod

    def boom(**_kwargs):
        raise DatasetUnavailable("gated")

    monkeypatch.setattr(runner_mod, "load_kalshibench", boom)
    out = tmp_path / "raw.json"
    rc = runner_mod.main(
        [
            "--arm",
            "claude-baseline",
            "--output",
            str(out),
            "--concurrency",
            "5",
        ]
    )
    assert rc == 2
    data = json.loads(out.read_text())
    assert data["n_total"] == 0
    assert "error" in data["meta"]


def test_runner_concurrent_dispatch():
    claude = FakeClaudeConcurrent(out="0.5")
    _ = run_arm("claude-baseline", _examples(40), claude, concurrency=5)
    assert claude.max_active <= 5

