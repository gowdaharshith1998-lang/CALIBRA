"""Desktop runtime service supervisor package."""

from .desktop_report import DesktopRuntimeReport
from .service_config import ServiceConfig
from .supervisor import serve, status, stop

__all__ = [
    "DesktopRuntimeReport",
    "ServiceConfig",
    "serve",
    "status",
    "stop",
]
