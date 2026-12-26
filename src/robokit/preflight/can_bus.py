"""L1 read-only SocketCAN bus and motor feedback preflight plugin.

Safety guarantee: this module never transmits any CAN frame. It only queries
Linux network interface metadata and passively receives frames.
"""

from __future__ import annotations

import glob
import json
import os
import select
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

from robokit.core.schema import CheckIssue, MotorCanConfig, RobotProfile, Severity
from robokit.preflight import PreflightResult
from robokit.preflight.decoders import decode_motor_frames, get_motor_decoder
from robokit.preflight.models import (
    CanInterfaceStatus,
    DecodedMotorTelemetry,
    RawCanFrame,
    apply_rule_override,
    make_issue,
    summarize_issues,
)

_CAN_EFF_FLAG = 0x80000000
_CAN_RTR_FLAG = 0x40000000
_CAN_ERR_FLAG = 0x20000000
_CAN_SFF_MASK = 0x000007FF
_CAN_EFF_MASK = 0x1FFFFFFF
_CAN_FRAME_FMT = "=IB3x8s"
_CAN_FRAME_SIZE = struct.calcsize(_CAN_FRAME_FMT)


def parse_ip_link_json(
    payload: list[dict[str, Any]],
    interface: str,
    expected_bitrate: int | None = None,
) -> CanInterfaceStatus:
    """Parse output of ``ip -details -json link show dev <interface>``."""
    entry = next((item for item in payload if item.get("ifname") == interface), None)
    if entry is None and len(payload) == 1:
        entry = payload[0]
    if entry is None:
        return CanInterfaceStatus(
            interface=interface,
            exists=False,
            is_up=False,
            operstate="MISSING",
            expected_bitrate=expected_bitrate,
        )

    flags = entry.get("flags") or []
    operstate = str(entry.get("operstate") or "UNKNOWN").upper()
    is_up = ("UP" in flags) or (operstate == "UP")

    linkinfo = entry.get("linkinfo") or {}
    info_data = linkinfo.get("info_data") or {}
    bittiming = info_data.get("bittiming") or {}
    can_state = info_data.get("state")
    bitrate = bittiming.get("bitrate")
    berr = info_data.get("berr_counter") or {}

    stats = (entry.get("stats64") or entry.get("stats") or {})
    rx_stats = stats.get("rx") or {}
    tx_stats = stats.get("tx") or {}

    tx_err = int(berr.get("tx", tx_stats.get("errors", 0)) or 0)
    rx_err = int(berr.get("rx", rx_stats.get("errors", 0)) or 0)
    bus_err = int(
        (info_data.get("bus_error") or 0)
        or (rx_stats.get("errors", 0) or 0) + (tx_stats.get("errors", 0) or 0)
    )

    driver = linkinfo.get("info_kind") or None
    return CanInterfaceStatus(
        interface=interface,
        exists=True,
        is_up=bool(is_up),
        operstate=operstate,
        can_state=str(can_state).upper() if can_state is not None else None,
        bitrate=int(bitrate) if bitrate is not None else None,
        expected_bitrate=expected_bitrate,
        tx_errors=tx_err,
        rx_errors=rx_err,
        bus_errors=bus_err,
        rx_packets=int(rx_stats.get("packets", 0) or 0),
        tx_packets=int(tx_stats.get("packets", 0) or 0),
        driver=str(driver) if driver is not None else None,
    )


def _inspect_via_sysfs(
    interface: str,
    expected_bitrate: int | None = None,
) -> CanInterfaceStatus:
    net_dir = Path("/sys/class/net") / interface
    if not net_dir.exists():
        return CanInterfaceStatus(
            interface=interface,
            exists=False,
            is_up=False,
            operstate="MISSING",
            expected_bitrate=expected_bitrate,
        )

    def _read_text(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def _read_int(path: Path) -> int:
        raw = _read_text(path)
        if not raw:
            return 0
        try:
            return int(raw, 0)
        except ValueError:
            return 0

    operstate = (_read_text(net_dir / "operstate") or "UNKNOWN").upper()
    flags = _read_int(net_dir / "flags")
    is_up = bool(flags & 0x1) or operstate == "UP"
    stats = net_dir / "statistics"
    rx_errors = _read_int(stats / "rx_errors")
    tx_errors = _read_int(stats / "tx_errors")
    return CanInterfaceStatus(
        interface=interface,
        exists=True,
        is_up=is_up,
        operstate=operstate,
        expected_bitrate=expected_bitrate,
        tx_errors=tx_errors,
        rx_errors=rx_errors,
        bus_errors=rx_errors + tx_errors,
        rx_packets=_read_int(stats / "rx_packets"),
        tx_packets=_read_int(stats / "tx_packets"),
    )


def inspect_socketcan_interface(
    interface: str,
    expected_bitrate: int | None = None,
) -> CanInterfaceStatus:
    """Inspect a Linux SocketCAN interface status using ``ip -details -json`` with sysfs fallback."""
    try:
        proc = subprocess.run(
            ["ip", "-details", "-json", "link", "show", "dev", interface],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            if isinstance(payload, list):
                return parse_ip_link_json(payload, interface, expected_bitrate=expected_bitrate)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        pass
    return _inspect_via_sysfs(interface, expected_bitrate=expected_bitrate)


def _sniff_with_python_can(
    interfaces: list[str],
    duration_s: float,
) -> dict[str, list[RawCanFrame]]:
    import can  # Lazy optional dependency import.

    frames: dict[str, list[RawCanFrame]] = {iface: [] for iface in interfaces}
    buses: list[tuple[str, Any]] = []
    try:
        for iface in interfaces:
            try:
                bus = can.Bus(interface="socketcan", channel=iface, receive_own_messages=False)
                buses.append((iface, bus))
            except OSError:
                continue

        deadline = time.monotonic() + max(0.05, duration_s)
        while buses and time.monotonic() < deadline:
            got_any = False
            for iface, bus in buses:
                for _ in range(256):
                    msg = bus.recv(timeout=0.0)
                    if msg is None:
                        break
                    if getattr(msg, "is_error_frame", False):
                        continue
                    got_any = True
                    frames[iface].append(
                        RawCanFrame(
                            bus=iface,
                            arbitration_id=int(msg.arbitration_id),
                            data=bytes(msg.data),
                            is_extended_id=bool(msg.is_extended_id),
                            timestamp=float(getattr(msg, "timestamp", time.time())),
                        )
                    )
            if not got_any:
                remaining = deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(min(0.005, remaining))
    finally:
        for _, bus in buses:
            try:
                bus.shutdown()
            except Exception:
                pass
    return frames


def _sniff_with_stdlib_socketcan(
    interfaces: list[str],
    duration_s: float,
) -> dict[str, list[RawCanFrame]]:
    frames: dict[str, list[RawCanFrame]] = {iface: [] for iface in interfaces}
    if not hasattr(socket, "AF_CAN") or not hasattr(socket, "CAN_RAW"):
        return frames

    sockets: dict[socket.socket, str] = {}
    try:
        for iface in interfaces:
            sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            try:
                sock.bind((iface,))
                sock.setblocking(False)
                sockets[sock] = iface
            except OSError:
                sock.close()

        deadline = time.monotonic() + max(0.05, duration_s)
        while sockets and time.monotonic() < deadline:
            timeout = max(0.01, min(0.05, deadline - time.monotonic()))
            readable, _, _ = select.select(list(sockets.keys()), [], [], timeout)
            now = time.time()
            for sock in readable:
                iface = sockets[sock]
                try:
                    raw = sock.recv(_CAN_FRAME_SIZE)
                except OSError:
                    continue
                if len(raw) < _CAN_FRAME_SIZE:
                    continue
                can_id, dlc, data = struct.unpack(_CAN_FRAME_FMT, raw)
                if can_id & (_CAN_ERR_FLAG | _CAN_RTR_FLAG):
                    continue
                is_ext = bool(can_id & _CAN_EFF_FLAG)
                arb_id = can_id & (_CAN_EFF_MASK if is_ext else _CAN_SFF_MASK)
                frames[iface].append(
                    RawCanFrame(
                        bus=iface,
                        arbitration_id=arb_id,
                        data=data[: min(8, dlc)],
                        is_extended_id=is_ext,
                        timestamp=now,
                    )
                )
    finally:
        for sock in sockets:
            sock.close()
    return frames


def sniff_socketcan_frames(
    interfaces: list[str],
    duration_s: float,
) -> dict[str, list[RawCanFrame]]:
    """Passively sniff SocketCAN frames across ``interfaces`` without transmitting anything."""
    if not interfaces:
        return {}
    try:
        import can  # noqa: F401
    except ImportError:
        return _sniff_with_stdlib_socketcan(interfaces, duration_s)
    return _sniff_with_python_can(interfaces, duration_s)


def evaluate_can_layer(
    profile: RobotProfile,
    interface_statuses: list[CanInterfaceStatus],
    frames_by_bus: dict[str, list[RawCanFrame]],
    device_paths_present: dict[str, bool] | None = None,
) -> tuple[
    PreflightResult,
    list[CanInterfaceStatus],
    list[DecodedMotorTelemetry],
    dict[str, list[int]],
]:
    """Evaluate L1 SocketCAN interfaces, required devices, and decoded motor telemetry."""
    issues: list[CheckIssue] = []
    pf = profile.preflight

    _, err_ctr_threshold = apply_rule_override(
        "CAN_ERROR_COUNTERS_HIGH", Severity.WARN, profile
    )
    max_err_count = int(err_ctr_threshold if err_ctr_threshold is not None else 10)

    # Required device paths (e.g. /dev/ttyACM0, /dev/ttyACM*, /dev/imu)
    for dev in pf.required_devices:
        if device_paths_present is not None and dev in device_paths_present:
            present = device_paths_present[dev]
        elif any(ch in dev for ch in "*?["):
            present = bool(glob.glob(dev))
        else:
            present = os.path.exists(dev)
        if not present:
            make_issue(
                issues,
                rule_id="DEVICE_MISSING",
                default_severity=Severity.ERROR,
                category="can",
                target=dev,
                target_type="device",
                profile=profile,
                message=f"Required hardware device path '{dev}' does not exist.",
                suggestion="Check USB cable seating, udev rules, and device permissions.",
            )

    # Interface health checks
    status_by_iface = {st.interface: st for st in interface_statuses}
    for status in interface_statuses:
        if not status.exists:
            make_issue(
                issues,
                rule_id="CAN_INTERFACE_MISSING",
                default_severity=Severity.ERROR,
                category="can",
                target=status.interface,
                target_type="bus",
                profile=profile,
                message=f"CAN interface '{status.interface}' is not present.",
                suggestion="Verify USB-CAN adapter enumeration (`ip link show`) and gs_usb/kernel driver.",
            )
            continue

        if not status.is_up:
            make_issue(
                issues,
                rule_id="CAN_INTERFACE_DOWN",
                default_severity=Severity.ERROR,
                category="can",
                target=status.interface,
                target_type="bus",
                profile=profile,
                message=f"CAN interface '{status.interface}' is DOWN (operstate={status.operstate}).",
                suggestion=(
                    f"Bring interface up: sudo ip link set {status.interface} up type can "
                    f"bitrate {status.expected_bitrate or 1000000}"
                ),
            )

        if (
            status.expected_bitrate is not None
            and status.bitrate is not None
            and status.bitrate != status.expected_bitrate
        ):
            make_issue(
                issues,
                rule_id="CAN_BITRATE_MISMATCH",
                default_severity=Severity.ERROR,
                category="can",
                target=status.interface,
                target_type="bus",
                profile=profile,
                message=(
                    f"CAN interface '{status.interface}' bitrate is {status.bitrate} bps "
                    f"(expected {status.expected_bitrate} bps)."
                ),
                suggestion=f"Reconfigure '{status.interface}' bitrate to {status.expected_bitrate}.",
                details={
                    "actual_bitrate": status.bitrate,
                    "expected_bitrate": status.expected_bitrate,
                },
            )

        if status.can_state == "BUS-OFF":
            make_issue(
                issues,
                rule_id="CAN_BUS_OFF",
                default_severity=Severity.ERROR,
                category="can",
                target=status.interface,
                target_type="bus",
                profile=profile,
                message=f"CAN interface '{status.interface}' is in BUS-OFF state.",
                suggestion="Check 120-ohm termination resistors, wiring shorts, and bitrate mismatch.",
            )
        elif status.can_state in ("ERROR-PASSIVE", "ERROR-WARNING"):
            make_issue(
                issues,
                rule_id="CAN_ERROR_STATE",
                default_severity=Severity.WARN,
                category="can",
                target=status.interface,
                target_type="bus",
                profile=profile,
                message=f"CAN interface '{status.interface}' is in {status.can_state} state.",
                suggestion="Inspect CAN wiring integrity, grounding, and termination resistance.",
            )

        peak_err = max(status.tx_errors, status.rx_errors, status.bus_errors)
        if peak_err > max_err_count:
            make_issue(
                issues,
                rule_id="CAN_ERROR_COUNTERS_HIGH",
                default_severity=Severity.WARN,
                category="can",
                target=status.interface,
                target_type="bus",
                profile=profile,
                message=(
                    f"CAN interface '{status.interface}' error counters elevated "
                    f"(tx={status.tx_errors}, rx={status.rx_errors}, bus={status.bus_errors}, "
                    f"threshold={max_err_count})."
                ),
                suggestion="Inspect cable shielding, connector crimps, and bus termination.",
                details={
                    "tx_errors": status.tx_errors,
                    "rx_errors": status.rx_errors,
                    "bus_errors": status.bus_errors,
                },
            )

    # Motor feedback decoding and checks
    decoded_motors: list[DecodedMotorTelemetry] = []
    matched_frame_indices: dict[str, set[int]] = {
        bus: set() for bus in frames_by_bus
    }

    for motor in profile.motors:
        bus_frames = frames_by_bus.get(motor.bus, [])
        decoder = get_motor_decoder(motor.motor_type)
        for idx, frame in enumerate(bus_frames):
            if decoder.matches_frame(motor, frame):
                matched_frame_indices.setdefault(motor.bus, set()).add(idx)

        telemetry = decode_motor_frames(motor, bus_frames)
        in_window: bool | None = None
        if motor.safe_init_window is not None and telemetry.position_rad is not None:
            low, high = motor.safe_init_window
            in_window = low <= telemetry.position_rad <= high
            telemetry = telemetry.model_copy(update={"in_safe_init_window": in_window})
        decoded_motors.append(telemetry)

        if not telemetry.online:
            iface_st = status_by_iface.get(motor.bus)
            reason = (
                "bus missing/down"
                if iface_st is not None and (not iface_st.exists or not iface_st.is_up)
                else "no matching feedback frames received"
            )
            make_issue(
                issues,
                rule_id="MOTOR_OFFLINE",
                default_severity=Severity.ERROR,
                category="can",
                target=motor.joint,
                target_type="motor",
                profile=profile,
                message=(
                    f"Motor '{motor.joint}' on {motor.bus} "
                    f"(id={motor.motor_id}, fb={motor.feedback_id}) is offline ({reason})."
                ),
                suggestion="Verify motor power supply, CAN ID wiring, and termination.",
                details={"bus": motor.bus, "motor_id": motor.motor_id, "feedback_id": motor.feedback_id},
            )
            continue

        if telemetry.error_code != 0:
            make_issue(
                issues,
                rule_id="MOTOR_FAULT_CODE",
                default_severity=Severity.ERROR,
                category="can",
                target=motor.joint,
                target_type="motor",
                profile=profile,
                message=(
                    f"Motor '{motor.joint}' reports hardware fault "
                    f"code={telemetry.error_code:#x} ({telemetry.error_label})."
                ),
                suggestion="Clear fault and inspect power/temperature/wiring before enabling.",
                details={"error_code": telemetry.error_code, "error_label": telemetry.error_label},
            )

        _check_motor_temp(issues, motor, telemetry.temp_mos_c, "MOS", profile)
        _check_motor_temp(issues, motor, telemetry.temp_rotor_c, "rotor", profile)

        if pf.bus_voltage_range is not None and telemetry.bus_voltage_v is not None:
            v_min, v_max = pf.bus_voltage_range
            if not (v_min <= telemetry.bus_voltage_v <= v_max):
                make_issue(
                    issues,
                    rule_id="MOTOR_VOLTAGE_OUT_OF_RANGE",
                    default_severity=Severity.ERROR,
                    category="can",
                    target=motor.joint,
                    target_type="motor",
                    profile=profile,
                    message=(
                        f"Motor '{motor.joint}' bus voltage {telemetry.bus_voltage_v:.2f} V "
                        f"is outside safe range [{v_min:.2f}, {v_max:.2f}] V."
                    ),
                    suggestion="Check battery charge level and power distribution bus.",
                    details={
                        "bus_voltage_v": telemetry.bus_voltage_v,
                        "range": [v_min, v_max],
                    },
                )

        if in_window is False and motor.safe_init_window is not None and telemetry.position_rad is not None:
            low, high = motor.safe_init_window
            make_issue(
                issues,
                rule_id="MOTOR_OUT_OF_SAFE_INIT_WINDOW",
                default_severity=Severity.ERROR,
                category="can",
                target=motor.joint,
                target_type="motor",
                profile=profile,
                message=(
                    f"Motor '{motor.joint}' position {telemetry.position_rad:.4f} rad is outside "
                    f"safe_init_window [{low:.4f}, {high:.4f}] rad."
                ),
                suggestion="Move joint into safe startup pose or check encoder zero calibration.",
                details={
                    "position_rad": telemetry.position_rad,
                    "safe_init_window": [low, high],
                },
            )

    # Unexpected arbitration IDs on configured buses
    unexpected_ids: dict[str, list[int]] = {}
    for bus_name, bus_frames in frames_by_bus.items():
        matched = matched_frame_indices.get(bus_name, set())
        unknown = sorted(
            {
                frame.arbitration_id
                for idx, frame in enumerate(bus_frames)
                if idx not in matched
            }
        )
        if unknown:
            unexpected_ids[bus_name] = unknown
            make_issue(
                issues,
                rule_id="CAN_UNEXPECTED_ID",
                default_severity=Severity.INFO,
                category="can",
                target=bus_name,
                target_type="bus",
                profile=profile,
                message=(
                    f"Observed {len(unknown)} unmapped CAN arbitration ID(s) on '{bus_name}': "
                    f"{[hex(i) for i in unknown[:8]]}{'...' if len(unknown) > 8 else ''}."
                ),
                suggestion="Confirm whether extra nodes share this CAN bus or update can_mapping.yaml.",
                details={"ids": unknown},
            )

    summary = summarize_issues(issues)
    result = PreflightResult(
        plugin_name="can",
        passed=(summary["error"] == 0),
        summary=summary,
        issues=issues,
        metadata={
            "interfaces": len(interface_statuses),
            "motors_online": sum(1 for m in decoded_motors if m.online),
            "motors_total": len(decoded_motors),
        },
    )
    return result, interface_statuses, decoded_motors, unexpected_ids


def _check_motor_temp(
    issues: list[CheckIssue],
    motor: MotorCanConfig,
    temp_c: float | None,
    sensor_label: str,
    profile: RobotProfile,
) -> None:
    if temp_c is None:
        return
    if temp_c >= motor.temp_max_c:
        make_issue(
            issues,
            rule_id="MOTOR_TEMP_OVER_MAX",
            default_severity=Severity.ERROR,
            category="can",
            target=motor.joint,
            target_type="motor",
            profile=profile,
            message=(
                f"Motor '{motor.joint}' {sensor_label} temperature {temp_c:.1f} C "
                f"exceeds max {motor.temp_max_c:.1f} C."
            ),
            suggestion="Let motor cool down and verify cooling/load before enabling.",
            details={"temp_c": temp_c, "limit_c": motor.temp_max_c, "sensor": sensor_label},
        )
    elif temp_c >= motor.temp_warn_c:
        make_issue(
            issues,
            rule_id="MOTOR_TEMP_WARN",
            default_severity=Severity.WARN,
            category="can",
            target=motor.joint,
            target_type="motor",
            profile=profile,
            message=(
                f"Motor '{motor.joint}' {sensor_label} temperature {temp_c:.1f} C "
                f"exceeds warn threshold {motor.temp_warn_c:.1f} C."
            ),
            suggestion="Monitor motor temperature closely during testing.",
            details={"temp_c": temp_c, "limit_c": motor.temp_warn_c, "sensor": sensor_label},
        )


class CanPreflightPlugin:
    """Live L1 SocketCAN preflight plugin (read-only, zero frame transmission)."""

    name = "can"

    def is_available(self) -> bool:
        return hasattr(socket, "AF_CAN")

    def run(self, profile: RobotProfile, **kwargs: Any) -> PreflightResult:
        duration_s = float(kwargs.get("duration_s", profile.preflight.sample_duration_s))
        iface_statuses = [
            inspect_socketcan_interface(bus.interface, expected_bitrate=bus.bitrate)
            for bus in profile.can_buses
        ]
        up_ifaces = [st.interface for st in iface_statuses if st.exists and st.is_up]
        frames_by_bus = sniff_socketcan_frames(up_ifaces, duration_s)
        result, statuses, motors, unexpected = evaluate_can_layer(
            profile, iface_statuses, frames_by_bus
        )
        result.metadata.update(
            {
                "can_interfaces": statuses,
                "motors": motors,
                "unexpected_can_ids": unexpected,
            }
        )
        return result


__all__ = [
    "CanPreflightPlugin",
    "evaluate_can_layer",
    "inspect_socketcan_interface",
    "parse_ip_link_json",
    "sniff_socketcan_frames",
]
