"""Pydantic v2 data models and shared rule helpers for Tool 2 preflight checks."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from robokit.core.schema import CheckIssue, RobotProfile, Severity
from robokit.preflight import PreflightResult


BUILTIN_LAYERS = ("can", "ros2", "system")


class GateVerdict(str, Enum):
    """Top-level diagnostic verdict, not motor-enable authorization."""

    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"
    INCOMPLETE = "INCOMPLETE"


class RawCanFrame(BaseModel):
    """Single passively captured CAN frame."""

    bus: str
    arbitration_id: int
    data: bytes
    is_extended_id: bool = False
    timestamp: float = 0.0


class CanInterfaceStatus(BaseModel):
    """Observed status of a Linux SocketCAN network interface."""

    interface: str
    exists: bool
    is_up: bool
    operstate: str = "UNKNOWN"
    can_state: str | None = None
    bitrate: int | None = None
    expected_bitrate: int | None = None
    tx_errors: int = 0
    rx_errors: int = 0
    bus_errors: int = 0
    rx_packets: int = 0
    tx_packets: int = 0
    driver: str | None = None


class DecodedMotorTelemetry(BaseModel):
    """Decoded read-only telemetry summary for one mapped motor."""

    joint: str
    bus: str
    motor_id: int
    feedback_id: int | None = None
    motor_type: str = "generic_qdd"
    decoder: str = "generic_qdd"
    online: bool = False
    frame_count: int = 0
    position_rad: float | None = None
    velocity_rad_s: float | None = None
    torque_nm: float | None = None
    temp_mos_c: float | None = None
    temp_rotor_c: float | None = None
    bus_voltage_v: float | None = None
    error_code: int = 0
    error_label: str = "ok"
    in_safe_init_window: bool | None = None
    safe_init_window: tuple[float, float] | None = None


class TopicHealthStatus(BaseModel):
    """Measured frequency and timing jitter health for one ROS 2 topic."""

    topic: str
    msg_type: str | None = None
    required: bool = True
    present: bool = False
    sample_count: int = 0
    measured_hz: float = 0.0
    min_hz: float = 10.0
    jitter_ms: float | None = None
    max_jitter_ms: float | None = None
    status: Literal["ok", "warn", "block"] = "ok"


class TfChainStatus(BaseModel):
    """Connectivity status for a required TF frame pair."""

    parent: str
    child: str
    connected: bool
    path: list[str] = Field(default_factory=list)


class ImuHealthStatus(BaseModel):
    """Static IMU sanity check summary."""

    topic: str
    sample_count: int = 0
    mean_accel: tuple[float, float, float] | None = None
    gravity_norm: float | None = None
    gravity_error: float | None = None
    gyro_bias_norm: float | None = None
    orientation_ok: bool | None = None


class SystemHealthStatus(BaseModel):
    """Onboard computer load, memory, disk, thermal, and clock sync snapshot."""

    hostname: str
    platform: str
    cpu_count: int
    load_avg_1m: float
    cpu_usage_pct: float | None = None
    mem_total_mb: float
    mem_available_mb: float
    mem_free_pct: float
    disk_free_pct: float
    thermal_zones: dict[str, float] = Field(default_factory=dict)
    max_temp_c: float | None = None
    clock_synced: bool | None = None
    clock_offset_ms: float | None = None
    clock_source: str | None = None


class PreflightReport(BaseModel):
    """Complete aggregated report emitted by ``rk preflight``."""

    robot_name: str
    morphology: str
    timestamp_utc: str
    mode: Literal["live", "mock"]
    fault_scenario: str | None = None
    layers_run: list[str]
    verdict: GateVerdict
    exit_code: int
    summary: dict[str, int]
    can_interfaces: list[CanInterfaceStatus] = Field(default_factory=list)
    motors: list[DecodedMotorTelemetry] = Field(default_factory=list)
    unexpected_can_ids: dict[str, list[int]] = Field(default_factory=dict)
    ros_distro: str | None = None
    topics: list[TopicHealthStatus] = Field(default_factory=list)
    tf_chains: list[TfChainStatus] = Field(default_factory=list)
    imu: ImuHealthStatus | None = None
    system: SystemHealthStatus | None = None
    plugin_results: list[PreflightResult] = Field(default_factory=list)
    issues: list[CheckIssue] = Field(default_factory=list)
    # Compatibility: passed means no blocking diagnostic, not permission to enable.
    passed: bool
    motor_enable_authorized: Literal[False] = False

    @computed_field
    @property
    def coverage(self) -> Literal["none", "partial", "full"]:
        """Coverage of the three built-in layers, not proof of hardware safety."""
        selected = set(self.layers_run)
        if not selected:
            return "none"
        if set(BUILTIN_LAYERS) <= selected:
            return "full"
        return "partial"

    @computed_field
    @property
    def evidence_scope(self) -> Literal["INCOMPLETE", "REHEARSAL", "PARTIAL", "LIVE_DIAGNOSTICS"]:
        if self.coverage == "none":
            return "INCOMPLETE"
        if self.mode == "mock":
            return "REHEARSAL"
        if self.coverage == "partial":
            return "PARTIAL"
        return "LIVE_DIAGNOSTICS"


def apply_rule_override(
    rule_id: str,
    default_severity: Severity,
    profile: RobotProfile | None,
) -> tuple[Severity | None, float | None]:
    """Resolve ``profile.rules[rule_id]`` into ``(effective_severity, threshold)``.

    Returns ``(None, threshold)`` when the rule is configured as ``ignore``.
    """
    if profile is None or rule_id not in profile.rules:
        return default_severity, None
    override = profile.rules[rule_id]
    severity: Severity | None = default_severity
    if override.severity == "ignore":
        severity = None
    elif override.severity == "warn":
        severity = Severity.WARN
    elif override.severity == "error":
        severity = Severity.ERROR
    return severity, override.threshold


def summarize_issues(issues: list[CheckIssue]) -> dict[str, int]:
    """Count issues by severity level."""
    counts = {"error": 0, "warn": 0, "info": 0}
    for issue in issues:
        key = issue.severity.value
        if key in counts:
            counts[key] += 1
    return counts


def make_issue(
    issues: list[CheckIssue],
    *,
    rule_id: str,
    default_severity: Severity,
    category: str,
    message: str,
    profile: RobotProfile | None = None,
    target: str | None = None,
    target_type: Literal[
        "link",
        "joint",
        "motor",
        "bus",
        "model",
        "config",
        "topic",
        "tf",
        "imu",
        "system",
        "device",
    ]
    | None = None,
    suggestion: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Append an issue unless suppressed by ``profile.rules``."""
    severity, _ = apply_rule_override(rule_id, default_severity, profile)
    if severity is None:
        return
    issues.append(
        CheckIssue(
            rule_id=rule_id,
            severity=severity,
            category=category,
            target=target,
            target_type=target_type,
            message=message,
            suggestion=suggestion,
            details=details or {},
        )
    )


__all__ = [
    "CanInterfaceStatus",
    "DecodedMotorTelemetry",
    "GateVerdict",
    "ImuHealthStatus",
    "PreflightReport",
    "RawCanFrame",
    "SystemHealthStatus",
    "TfChainStatus",
    "TopicHealthStatus",
    "apply_rule_override",
    "make_issue",
    "summarize_issues",
]
