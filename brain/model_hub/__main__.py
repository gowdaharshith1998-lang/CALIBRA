"""CLI for model hub operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .model_downloader import ModelHub


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m brain.model_hub")
    parser.add_argument("--cache-root", type=Path, default=None, help="Model cache location")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("catalog", help="Show seeded model catalog")
    sub.add_parser("list", help="List known catalog + installed models")
    sub.add_parser("health", help="Show local model hub health")

    pull = sub.add_parser("pull", help="Register/pull a known model")
    pull.add_argument("model")
    pull.add_argument("--dry-run", action="store_true", default=False)

    add = sub.add_parser("add-gguf", help="Register a local GGUF file")
    add.add_argument("path")
    add.add_argument("--dry-run", action="store_true", default=False)

    activate = sub.add_parser("activate", help="Activate a downloaded model")
    activate.add_argument("model")

    unload = sub.add_parser("unload", help="Deactivate all active models")

    return parser


def _print_payload(payload: object) -> None:
    if isinstance(payload, (dict, list)):
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    hub = ModelHub(cache_root=args.cache_root)

    if args.command == "catalog":
        _print_payload([item.to_dict() for item in hub.catalog()])
        return 0

    if args.command == "list":
        _print_payload([item.to_dict() for item in hub.catalog()])
        return 0

    if args.command == "health":
        _print_payload(hub.health())
        return 0

    if args.command == "pull":
        _print_payload(hub.pull(args.model, dry_run=args.dry_run).to_dict())
        return 0

    if args.command == "add-gguf":
        _print_payload(hub.add_gguf(args.path, dry_run=args.dry_run).to_dict())
        return 0

    if args.command == "activate":
        _print_payload(hub.activate(args.model).to_dict())
        return 0

    if args.command == "unload":
        hub.deactivate()
        _print_payload({"status": "ok", "message": "all models unloaded"})
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
