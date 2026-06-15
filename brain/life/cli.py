"""Command-line entrypoint for phase-31 life runtime."""

from __future__ import annotations

import argparse

from .runtime import LifeRuntime


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m brain.life.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="print life status")

    remember_parser = subparsers.add_parser("remember", help="store free-text memory")
    remember_parser.add_argument("text")
    remember_parser.add_argument("--source-type", default="manual_note")

    ask_parser = subparsers.add_parser("ask", help="ask Calibra with context + organ")
    ask_parser.add_argument("query")

    synth_parser = subparsers.add_parser("synth", help="deterministic grounded synthesis")
    synth_parser.add_argument("query")

    auto_parser = subparsers.add_parser("auto", help="run safe auto cycle")
    auto_parser.add_argument("goal")

    subparsers.add_parser("quality", help="run memory quality")

    teach_parser = subparsers.add_parser("teach", help="load built-in lesson")
    teach_parser.add_argument("topic")

    return parser


def run(args: list[str] | None = None) -> int:
    parser = _build_parser()
    parsed = parser.parse_args(args=args)
    runtime = LifeRuntime()

    if parsed.command == "status":
        status = runtime.status()
        print(
            f"nodes={status.node_count} edges={status.edge_count} beliefs={status.belief_count} evidence={status.evidence_count}"
        )
        return 0

    if parsed.command == "remember":
        result = runtime.remember(parsed.text, source_type=parsed.source_type)
        print(result)
        runtime.save()
        return 0

    if parsed.command == "ask":
        response = runtime.ask(parsed.query)
        print(response.answer)
        return 0

    if parsed.command == "synth":
        response = runtime.synth(parsed.query)
        print(response.answer)
        return 0

    if parsed.command == "auto":
        report = runtime.auto(parsed.goal)
        print(report)
        return 0

    if parsed.command == "quality":
        report = runtime.quality()
        print(f"duplicates={len(report.duplicate_groups)} weak_nodes={len(report.weak_node_ids)}")
        return 0

    if parsed.command == "teach":
        report = runtime.teach(parsed.topic)
        print(report)
        runtime.save()
        return 0

    raise SystemExit(1)


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
