"""Orchestrator running Tool 2 preflight layers and computing the diagnostic verdict."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from robokit.core.schema import CheckIssue, RobotProfile
from robokit.parsers.configs import load_can_mapping
from robokit.preflight import PreflightPlugin, PreflightResult
from robokit.preflight.can_bus import CanPreflightPlugin, evaluate_can_layer
from robokit.preflight.mock_data import generate_mock_inputs
from robokit.preflight.models import (
    BUILTIN_LAYERS,
    CanInterfaceStatus,
    DecodedMotorTelemetry,
    GateVerdict,
    ImuHealthStatus,
    PreflightReport,
    SystemHealthStatus,
    TfChainStatus,
    TopicHealthStatus,
    summarize_issues,
)
from robokit.preflight.ros2 import Ros2PreflightPlugin, evaluate_ros2_telemetry
from robokit.preflight.system import SystemPreflightPlugin, evaluate_system_health


def _resolve_profile_can(profile: RobotProfile) -> RobotProfile:
    if (profile.can_buses or profile.motors) or not profile.can_mapping:
        return profile
    can_path = Path(profile.can_mapping)
    if not can_path.exists():
        return profile
    buses, motors = load_can_mapping(can_path)
    return profile.model_copy(update={"can_buses": buses, "motors": motors})


def run_preflight(
    profile: RobotProfile,
    *,
    layers: Sequence[str] = BUILTIN_LAYERS,
    duration_s: float | None = None,
    mock: bool = False,
    fault_scenario: str | None = None,
    strict: bool = False,
    extra_plugins: Sequence[PreflightPlugin] = (),
) -> PreflightReport:
    """Run selected preflight layers and return a gated :class:`PreflightReport`."""
    resolved = _resolve_profile_can(profile)
    selected_layers = list(dict.fromkeys(layer.strip().lower() for layer in layers if layer.strip()))
    invalid = [layer for layer in selected_layers if layer not in BUILTIN_LAYERS]
    if invalid:
        raise ValueError(f"Invalid layer(s): {invalid}. Choose from {BUILTIN_LAYERS}.")
    eff_duration = (
        float(duration_s)
        if duration_s is not None
        else float(resolved.preflight.sample_duration_s)
    )
    use_mock = bool(mock or fault_scenario is not None)
    eff_scenario = (fault_scenario or "healthy") if use_mock else None
    mode: Literal["live", "mock"] = "mock" if use_mock else "live"

    can_interfaces: list[CanInterfaceStatus] = []
    motors: list[DecodedMotorTelemetry] = []
    unexpected_can_ids: dict[str, list[int]] = {}
    ros_distro: str | None = None
    topics: list[TopicHealthStatus] = []
    tf_chains: list[TfChainStatus] = []
    imu: ImuHealthStatus | None = None
    system: SystemHealthStatus | None = None
    plugin_results: list[PreflightResult] = []
    all_issues: list[CheckIssue] = []

    if use_mock:
        mock_ifaces, mock_frames, mock_devices, mock_ros, mock_sys = generate_mock_inputs(
            resolved, scenario=eff_scenario or "healthy"
        )
        if "can" in selected_layers:
            res, can_interfaces, motors, unexpected_can_ids = evaluate_can_layer(
                resolved,
                mock_ifaces,
                mock_frames,
                device_paths_present=mock_devices,
            )
            plugin_results.append(res)
            all_issues.extend(res.issues)
        if "ros2" in selected_layers:
            ros_distro = mock_ros.ros_distro
            res, topics, tf_chains, imu = evaluate_ros2_telemetry(resolved, mock_ros)
            plugin_results.append(res)
            all_issues.extend(res.issues)
        if "system" in selected_layers:
            system = mock_sys
            res = evaluate_system_health(mock_sys, resolved)
            plugin_results.append(res)
            all_issues.extend(res.issues)
    else:
        if "can" in selected_layers:
            res = CanPreflightPlugin().run(resolved, duration_s=eff_duration)
            can_interfaces = list(res.metadata.get("can_interfaces", []))
            motors = list(res.metadata.get("motors", []))
            unexpected_can_ids = dict(res.metadata.get("unexpected_can_ids", {}))
            plugin_results.append(res)
            all_issues.extend(res.issues)
        if "ros2" in selected_layers:
            res = Ros2PreflightPlugin().run(resolved, duration_s=eff_duration)
            ros_distro = res.metadata.get("ros_distro")
            topics = list(res.metadata.get("topics", []))
            tf_chains = list(res.metadata.get("tf_chains", []))
            imu = res.metadata.get("imu")
            plugin_results.append(res)
            all_issues.extend(res.issues)
        if "system" in selected_layers:
            res = SystemPreflightPlugin().run(resolved)
            system = res.metadata.get("system")
            plugin_results.append(res)
            all_issues.extend(res.issues)

    for plugin in extra_plugins:
        if not plugin.is_available():
            continue
        res = plugin.run(resolved, duration_s=eff_duration, mock=use_mock)
        plugin_results.append(res)
        all_issues.extend(res.issues)

    summary = summarize_issues(all_issues)
    if summary["error"] > 0:
        verdict = GateVerdict.BLOCK
        exit_code = 2
    elif not selected_layers:
        verdict = GateVerdict.INCOMPLETE
        exit_code = 3
    elif summary["warn"] > 0:
        verdict = GateVerdict.WARN
        exit_code = 1 if strict else 0
    else:
        verdict = GateVerdict.PASS
        exit_code = 0

    return PreflightReport(
        robot_name=resolved.name,
        morphology=resolved.morphology,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        mode=mode,
        fault_scenario=eff_scenario,
        layers_run=selected_layers,
        verdict=verdict,
        exit_code=exit_code,
        summary=summary,
        can_interfaces=can_interfaces,
        motors=motors,
        unexpected_can_ids=unexpected_can_ids,
        ros_distro=ros_distro,
        topics=topics,
        tf_chains=tf_chains,
        imu=imu,
        system=system,
        plugin_results=plugin_results,
        issues=all_issues,
        passed=(verdict in (GateVerdict.PASS, GateVerdict.WARN)),
    )


__all__ = ["run_preflight"]
