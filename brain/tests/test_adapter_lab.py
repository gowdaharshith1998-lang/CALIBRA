"""Phase 37 adapter lab checks."""

from __future__ import annotations

from datetime import UTC, datetime, timezone

from brain.training.adapter_registry import AdapterRecord, AdapterRegistry
from brain.training.adapter_trainer import train_adapter
from brain.training.eval_gate import evaluate_adaptation
from brain.training.lora_config import LoRAConfig
from brain.training.rollback import rollback


def test_adapter_dry_run_generates_report():
    config = LoRAConfig(
        base_model_id="smollm2",
        adapter_name="phase37",
        r=8,
        alpha=16,
        dropout=0.05,
        target_modules=("qkv",),
        max_steps=64,
        learning_rate=5e-5,
        dataset_path="/tmp/dataset.jsonl",
        output_dir="/tmp/out",
    )
    report = train_adapter(config)

    assert report.dry_run
    assert report.accepted
    assert report.adapter_id.startswith("adapter-")


def test_adapter_registry_records_records():
    registry = AdapterRegistry()
    record = AdapterRecord(
        adapter_id="adapter-abc",
        base_model_id="smollm2",
        dataset_hash="abc123",
        skill_ids=("skill-a",),
        config=LoRAConfig(
            base_model_id="smollm2",
            adapter_name="phase37",
            r=8,
            alpha=16,
            dropout=0.05,
            target_modules=("qkv",),
            max_steps=64,
            learning_rate=5e-5,
            dataset_path="/tmp/dataset.jsonl",
            output_dir="/tmp/out",
        ),
        eval_score_before=0.55,
        eval_score_after=0.62,
        accepted=True,
        created_at=datetime.now(UTC),
    )
    registry.register(record)

    loaded = registry.get("adapter-abc")
    assert loaded is not None
    assert loaded.adapter_id == "adapter-abc"


def test_eval_gate_rejects_and_accepts_regressions():
    bad = evaluate_adaptation(
        before={
            "faithfulness": 0.8,
            "hallucination": 0.2,
            "refusal_unknown": 0.7,
            "skill_task_performance": 0.8,
            "benchmark": 0.5,
        },
        after={
            "faithfulness": 0.7,
            "hallucination": 0.3,
            "refusal_unknown": 0.7,
            "skill_task_performance": 0.7,
            "benchmark": 0.4,
        },
    )
    assert not bad.accepted
    assert "faithfulness decreased" in bad.reasons

    good = evaluate_adaptation(
        before={
            "faithfulness": 0.8,
            "hallucination": 0.5,
            "refusal_unknown": 0.8,
            "skill_task_performance": 0.8,
            "benchmark": 0.5,
        },
        after={
            "faithfulness": 0.85,
            "hallucination": 0.4,
            "refusal_unknown": 0.7,
            "skill_task_performance": 0.82,
            "benchmark": 0.55,
        },
    )
    assert good.accepted


def test_rollback_preserves_candidate_adapter():
    assert rollback("active-a", "candidate-b") == "candidate-b"
