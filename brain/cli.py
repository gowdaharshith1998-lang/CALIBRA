"""Top-level command-line entrypoint for local Calibra runtime."""

from __future__ import annotations

import argparse
from pathlib import Path

from brain.desktop_runtime import ServiceConfig, serve, status, stop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="calibra")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        dest="global_root",
        metavar="PATH",
        help="Runtime state root directory",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("serve", help="Start local API service")
    run_cmd.add_argument("--root", type=Path, default=None, help="Runtime state root directory")
    run_cmd.add_argument("--host", default="127.0.0.1")
    run_cmd.add_argument("--port", type=int, default=8765)
    run_cmd.add_argument("--model-cache-path", type=Path, default=None)
    run_cmd.add_argument("--public", action="store_true", help="Disable local-only network guard")
    run_cmd.add_argument("--dry-run", action="store_true", help="Write runtime metadata without launching process")

    stop_cmd = sub.add_parser("stop", help="Stop local API service")
    stop_cmd.add_argument("--root", type=Path, default=None, help="Runtime state root directory")
    status_cmd = sub.add_parser("status", help="Check local API service status")
    status_cmd.add_argument("--root", type=Path, default=None, help="Runtime state root directory")

    args = parser.parse_args(argv)
    root = args.root or args.global_root or Path.home() / ".calibra" / "desktop_runtime"
    cfg = ServiceConfig(
        host=getattr(args, "host", "127.0.0.1"),
        preferred_port=getattr(args, "port", 8765),
        runtime_root=root,
        model_cache_path=str(getattr(args, "model_cache_path", None)) if getattr(args, "model_cache_path", None) else None,
        local_only=not getattr(args, "public", False),
        dry_run=getattr(args, "dry_run", False),
    )

    if args.command == "serve":
        print(serve(config=cfg, dry_run=cfg.dry_run))
        return 0
    if args.command == "stop":
        print({"status": "stopped" if stop(config=cfg) else "not_running"})
        return 0
    if args.command == "status":
        print(status(config=cfg))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
