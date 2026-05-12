"""CLI entrypoint for desktop runtime management."""

from __future__ import annotations

import argparse
from pathlib import Path

from .service_config import ServiceConfig
from .supervisor import serve, status, stop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain.desktop_runtime")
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
    run_cmd.add_argument("--host", default="127.0.0.1")
    run_cmd.add_argument("--port", type=int, default=8765)
    run_cmd.add_argument("--model-cache-path", type=Path, default=None)
    run_cmd.add_argument("--root", type=Path, default=None)
    run_cmd.add_argument("--dry-run", action="store_true", default=False)
    run_cmd.add_argument("--public", action="store_true", default=False)

    stop_cmd = sub.add_parser("stop", help="Stop local API service")
    stop_cmd.add_argument("--root", type=Path, default=None)

    status_cmd = sub.add_parser("status", help="Query local API service status")
    status_cmd.add_argument("--root", type=Path, default=None)

    args = parser.parse_args(argv)
    root = args.root or args.global_root or Path.home() / ".calibra" / "desktop_runtime"
    config = ServiceConfig(
        host=args.host if hasattr(args, "host") else "127.0.0.1",
        preferred_port=getattr(args, "port", 8765),
        runtime_root=root,
        model_cache_path=getattr(args, "model_cache_path", None),
        local_only=not getattr(args, "public", False),
        dry_run=getattr(args, "dry_run", False),
    )

    if args.command == "serve":
        report = serve(config=config, dry_run=config.dry_run)
        print(report)
        return 0

    if args.command == "stop":
        stopped = stop(config=config)
        print({"status": "stopped" if stopped else "not_running"})
        return 0

    if args.command == "status":
        print(status(config=config))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
