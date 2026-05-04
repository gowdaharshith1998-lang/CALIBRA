"""omnix CLI — Phase 7.0 MVP.

Usage:
    omnix recall-and-augment "<prompt>" [--max-beliefs N]
        [--confidence-floor F] [--working-dir PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omnix.sidecar import recall_and_augment


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnix",
        description="OMNIX MVP sidecar — augments prompts with Calibra beliefs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser(
        "recall-and-augment",
        help="Recall beliefs for a prompt and print the augmented prompt.",
    )
    rec.add_argument("prompt", help="The user prompt to augment.")
    rec.add_argument("--max-beliefs", type=int, default=10)
    rec.add_argument("--confidence-floor", type=float, default=0.3)
    rec.add_argument(
        "--working-dir",
        type=Path,
        default=Path.cwd(),
        help="Project root (its .calibra/ is read as the project brain).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "recall-and-augment":
        result = recall_and_augment(
            prompt=args.prompt,
            working_dir=args.working_dir,
            max_beliefs=args.max_beliefs,
            confidence_floor=args.confidence_floor,
        )
        sys.stdout.write(result.augmented_prompt)
        if not result.augmented_prompt.endswith("\n"):
            sys.stdout.write("\n")
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
