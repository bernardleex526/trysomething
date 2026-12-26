"""Tool 2 hardware, USB-CAN, ROS 2, and onboard system preflight checks.

This module intentionally avoids eagerly importing ``rclpy`` or ``python-can``
so that ``robokit`` stays pure-Python and usable with zero ROS 2 environment sourced.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from robokit.core.schema import CheckIssue, RobotProfile


class PreflightResult(BaseModel):
    """Structured result emitted by a Tool 2 preflight plugin."""

    plugin_name: str
    passed: bool
    summary: dict[str, int] = Field(default_factory=dict)
    issues: list[CheckIssue] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class PreflightPlugin(Protocol):
    """Protocol implemented by optional ROS 2 / SocketCAN preflight plugins."""

    name: str

    def is_available(self) -> bool:
        """Return True when runtime dependencies for this plugin are installed."""
        ...

    def run(self, profile: RobotProfile, **kwargs: Any) -> PreflightResult:
        """Execute preflight checks for the given RobotProfile."""
        ...


from robokit.preflight.decoders import (  # noqa: E402
    get_motor_decoder,
    list_decoders,
    register_motor_decoder,
)
from robokit.preflight.mock_data import FAULT_SCENARIOS  # noqa: E402
from robokit.preflight.models import GateVerdict, PreflightReport  # noqa: E402
from robokit.preflight.runner import run_preflight  # noqa: E402
from robokit.preflight.snapshot import create_diagnostic_snapshot  # noqa: E402

__all__ = [
    "FAULT_SCENARIOS",
    "GateVerdict",
    "PreflightPlugin",
    "PreflightReport",
    "PreflightResult",
    "create_diagnostic_snapshot",
    "get_motor_decoder",
    "list_decoders",
    "register_motor_decoder",
    "run_preflight",
]
