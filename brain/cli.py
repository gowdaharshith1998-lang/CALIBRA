"""Canonical command-line entry point for the Calibra desktop runtime."""

from __future__ import annotations

import argparse
import webbrowser
from argparse import Namespace
from pathlib import Path
from threading import Timer

import uvicorn

from brain.desktop_runtime.port_manager import pick_port
from brain.desktop_runtime.resource_guard import start_memory_watchdog
from brain.local_api.server import build_app


def parse_args(argv: list[str] | None = None) -> Namespace:
    parser = argparse.ArgumentParser(prog="calibra")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface for the local API")
    parser.add_argument("--port", type=int, default=7000, help="Preferred local API port")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser after startup"
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
    )
    parser.add_argument(
        "--memory-limit-mb",
        type=int,
        default=4096,
        help="Maximum Calibra API RSS before shutdown; 0 disables",
    )
    parser.add_argument(
        "--watchdog-interval-s",
        type=float,
        default=2.0,
        help="Seconds between resource watchdog checks",
    )
    parser.add_argument("--root", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model-cache-path", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--no-heartbeat", action="store_true", help="Disable live memory graph heartbeat"
    )
    parser.add_argument("--chat", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _browser_host(host: str) -> str:
    if host in {"0.0.0.0", "::"}:
        return "localhost"
    return host


def schedule_browser_open(host: str, port: int, *, delay_s: float = 0.8) -> None:
    url = f"http://{_browser_host(host)}:{port}"
    timer = Timer(delay_s, lambda: webbrowser.open(url))
    timer.daemon = True
    timer.start()


def run_server(args: Namespace, port: int) -> int:
    app = build_app(
        root=args.root,
        model_cache_path=args.model_cache_path,
        local_only=True,
        heartbeat_enabled=not getattr(args, "no_heartbeat", False),
    )
    config = uvicorn.Config(app, host=args.host, port=port, log_level=args.log_level)
    server = uvicorn.Server(config)
    watchdog = start_memory_watchdog(
        limit_mb=args.memory_limit_mb,
        interval_s=args.watchdog_interval_s,
        label="calibra-api",
    )
    try:
        server.run()
        return 0
    finally:
        if watchdog is not None:
            watchdog.stop()


def run_chat_loop() -> int:
    from brain.connectors import Calibra

    brain = Calibra.local(
        vault_path="/tmp/calibra_chat_vault",
        use_local_model=True,
    )

    def graph_status() -> str:
        graph = brain.runtime.graph
        nodes = graph.all_nodes()
        edges = graph.all_edges()
        beliefs = [node for node in nodes if getattr(node, "node_type", "") == "belief"]
        evidence = [node for node in nodes if getattr(node, "node_type", "") == "evidence"]
        return (
            f"graph nodes={len(nodes)}, edges={len(edges)}, "
            f"beliefs={len(beliefs)}, evidence={len(evidence)}"
        )

    print("Calibra SmolLM2 chat is ready.")
    print("Commands:")
    print("  /help")
    print("  /status")
    print("  /remember your text")
    print("  /context your question")
    print("  /exit\n")

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\ncalibra> saved. bye")
            brain.save()
            return 0

        if not user:
            continue

        if user in {"/exit", "exit", "quit"}:
            brain.save()
            print("calibra> saved. bye")
            return 0

        if user == "/help":
            print(
                "calibra> I can chat through SmolLM2, remember facts, show graph status, and show context packets."
            )
            print("calibra> Try: /remember Calibra uses SmolLM2 locally with graph memory.")
            print("calibra> Then: what does Calibra use locally?")
            continue

        if user == "/status" or "graph" in user.lower():
            print("calibra>", graph_status())
            continue

        if user.startswith("/remember "):
            text = user.replace("/remember ", "", 1).strip()
            if not text:
                print("calibra> give me text to remember")
                continue
            brain.remember(
                text,
                source_type="manual_chat",
                storage_mode="local_only",
            )
            brain.save()
            print("calibra> remembered")
            print("calibra>", graph_status())
            continue

        if user.startswith("/context "):
            question = user.replace("/context ", "", 1).strip()
            packet = brain.context(question)
            print(packet.to_prompt())
            continue

        if user.lower() in {"hi", "hello", "hey"}:
            print(
                "calibra> hi - I am Calibra running with SmolLM2 and graph memory. Use /remember to teach me facts."
            )
            continue

        response = brain.ask(user)
        answer = getattr(response, "answer", str(response)).strip()

        if answer.startswith("CALIBRA CONTEXT PACKET"):
            print(
                "calibra> I do not have enough stored graph memory to answer that yet. Use /remember to add facts."
            )
        else:
            print("calibra>", answer)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chat:
        return run_chat_loop()

    port = pick_port(args.port, host=args.host)
    if not args.no_browser:
        schedule_browser_open(args.host, port)
    return run_server(args, port)


if __name__ == "__main__":
    raise SystemExit(main())
