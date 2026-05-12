"""Port helper utilities for local API service."""

from __future__ import annotations

import socket


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.close()
        return True
    except OSError:
        return False


def pick_port(preferred: int, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    if preferred < 1 or preferred > 65535:
        raise ValueError("preferred port must be in range 1..65535")
    if is_port_free(preferred, host=host):
        return preferred
    candidate = preferred + 1
    for _ in range(max_tries):
        if candidate > 65535:
            candidate = 1024
        if is_port_free(candidate, host=host):
            return candidate
        candidate += 1
    raise RuntimeError("unable to find an available local port")

