"""Offline mock telemetry and fault-scenario generator for Tool 2 preflight rehearsals."""

from __future__ import annotations

import math

from robokit.core.schema import MotorCanConfig, RobotProfile
from robokit.preflight.decoders import encode_mock_motor_frames
from robokit.preflight.models import CanInterfaceStatus, RawCanFrame, SystemHealthStatus
from robokit.preflight.ros2 import Ros2SampleBundle

FAULT_SCENARIOS: dict[str, str] = {
    "healthy": "All CAN buses, motors, ROS 2 topics, TF chains, IMU, and system checks pass.",
    "warn_only": "Non-blocking warnings: elevated motor temp warning, high topic jitter, and unsynced clock.",
    "motor_offline": "First mapped motor sends no CAN feedback frames (BLOCK).",
    "motor_overtemp": "First mapped motor reports rotor temperature above temp_max_c (BLOCK).",
    "motor_fault": "First mapped motor reports a hardware fault code (BLOCK).",
    "unsafe_init_pose": "First mapped motor sits outside its safe_init_window (BLOCK).",
    "can_bus_off": "First SocketCAN interface enters BUS-OFF state with high error counters (BLOCK).",
    "imu_inverted": "IMU gravity vector points along the opposite axis (BLOCK).",
    "imu_bad_gravity": "IMU gravity magnitude is far from 9.80665 m/s^2 (BLOCK).",
    "topic_low_hz": "First required ROS 2 topic publishes at half of its min_hz threshold (BLOCK).",
    "tf_broken": "First required TF chain is missing a connecting transform edge (BLOCK).",
    "clock_drift": "Onboard system clock offset exceeds max_clock_offset_ms (BLOCK).",
    "thermal_critical": "Onboard CPU/GPU temperature exceeds cpu_temp_max_c (BLOCK).",
    "multi_fault": "Combined hardware, perception, and system faults (offline motor, bus-off, inverted IMU, clock drift).",
}

_GRAVITY_STD = 9.80665
_AXIS_GRAVITY: dict[str, tuple[float, float, float]] = {
    "+x": (_GRAVITY_STD, 0.0, 0.0),
    "-x": (-_GRAVITY_STD, 0.0, 0.0),
    "+y": (0.0, _GRAVITY_STD, 0.0),
    "-y": (0.0, -_GRAVITY_STD, 0.0),
    "+z": (0.0, 0.0, _GRAVITY_STD),
    "-z": (0.0, 0.0, -_GRAVITY_STD),
}


def _safe_joint_pose(motor: MotorCanConfig, profile: RobotProfile) -> float:
    for pose_name in ("stand", "home", "ready", "zero"):
        pose = profile.poses.get(pose_name)
        if pose and motor.joint in pose:
            val = float(pose[motor.joint])
            if motor.safe_init_window is not None:
                lo, hi = motor.safe_init_window
                if lo <= val <= hi:
                    return val
            else:
                return val
    if motor.safe_init_window is not None:
        lo, hi = motor.safe_init_window
        return 0.5 * (lo + hi)
    return 0.0


def _make_timestamps(hz: float, duration_s: float = 1.0, jitter_s: float = 0.0) -> list[float]:
    if hz <= 0:
        return []
    count = max(3, int(round(hz * duration_s)))
    # Ensure odd number of steps (even count) so +offset/-offset pairs cancel in mean_dt.
    if jitter_s > 0 and count % 2 == 0:
        count += 1
    dt = 1.0 / hz
    eff_jitter = min(jitter_s, dt * 0.85) if jitter_s > 0 else 0.0
    out: list[float] = []
    t = 0.0
    for i in range(count):
        if i > 0:
            offset = eff_jitter if (i % 2 == 1) else -eff_jitter
            t += dt + offset
        out.append(t)
    return out


def _build_tf_edges(chains: list[tuple[str, str]]) -> list[tuple[str, str]]:
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for parent, child in chains:
        edge = (parent, child)
        if edge not in seen:
            seen.add(edge)
            edges.append(edge)
    return edges


def generate_mock_inputs(
    profile: RobotProfile,
    scenario: str = "healthy",
) -> tuple[
    list[CanInterfaceStatus],
    dict[str, list[RawCanFrame]],
    dict[str, bool],
    Ros2SampleBundle,
    SystemHealthStatus,
]:
    """Generate realistic binary CAN frames, ROS 2 samples, and system metrics for ``scenario``."""
    if scenario not in FAULT_SCENARIOS:
        valid = ", ".join(sorted(FAULT_SCENARIOS))
        raise ValueError(f"Unknown fault scenario '{scenario}'. Valid scenarios: {valid}")

    pf = profile.preflight
    active_faults = {scenario}
    if scenario == "multi_fault":
        active_faults = {"motor_offline", "can_bus_off", "imu_inverted", "clock_drift"}

    # L1: CAN interfaces
    iface_statuses: list[CanInterfaceStatus] = []
    for idx, bus in enumerate(profile.can_buses):
        is_bus_off = ("can_bus_off" in active_faults) and idx == 0
        iface_statuses.append(
            CanInterfaceStatus(
                interface=bus.interface,
                exists=True,
                is_up=True,
                operstate="UP",
                can_state="BUS-OFF" if is_bus_off else "ERROR-ACTIVE",
                bitrate=bus.bitrate,
                expected_bitrate=bus.bitrate,
                tx_errors=128 if is_bus_off else 0,
                rx_errors=64 if is_bus_off else 0,
                bus_errors=24 if is_bus_off else 0,
                rx_packets=420,
                tx_packets=0,
                driver="gs_usb",
            )
        )

    # L1: Encoded motor CAN frames
    frames_by_bus: dict[str, list[RawCanFrame]] = {
        bus.interface: [] for bus in profile.can_buses
    }
    bus_voltage_nominal = 48.0
    if pf.bus_voltage_range is not None:
        bus_voltage_nominal = 0.5 * (pf.bus_voltage_range[0] + pf.bus_voltage_range[1])

    for idx, motor in enumerate(profile.motors):
        if "motor_offline" in active_faults and idx == 0:
            continue

        joint_pos = _safe_joint_pose(motor, profile)
        temp_mos = 36.0
        temp_rotor = 39.0
        fault = False

        if "warn_only" in active_faults and idx == 0:
            temp_rotor = motor.temp_warn_c + 2.0
        if "motor_overtemp" in active_faults and idx == 0:
            temp_rotor = motor.temp_max_c + 6.0
        if "motor_fault" in active_faults and idx == 0:
            fault = True
        if "unsafe_init_pose" in active_faults and idx == 0:
            if motor.safe_init_window is not None:
                joint_pos = motor.safe_init_window[1] + 0.6
            else:
                joint_pos += 1.5

        frames = encode_mock_motor_frames(
            motor,
            joint_pos,
            vel=0.0,
            torque=0.0,
            temp_mos=temp_mos,
            temp_rotor=temp_rotor,
            bus_voltage=bus_voltage_nominal,
            fault=fault,
            timestamp=1000.0 + idx * 0.001,
        )
        frames_by_bus.setdefault(motor.bus, []).extend(frames)

    device_paths_present = {dev: True for dev in pf.required_devices}

    # L2: ROS 2 bundle
    topic_timestamps: dict[str, list[float]] = {}
    topic_present: dict[str, bool] = {}
    first_required_degraded = False
    for idx, spec in enumerate(pf.expected_topics):
        hz = max(spec.min_hz * 1.15, spec.min_hz + 2.0)
        jitter_s = 0.0
        if (
            "topic_low_hz" in active_faults
            and spec.required
            and not first_required_degraded
        ):
            hz = max(1.0, spec.min_hz * 0.45)
            first_required_degraded = True
        if "warn_only" in active_faults and idx == 0:
            if spec.max_jitter_ms is not None:
                jitter_s = (spec.max_jitter_ms * 2.5) / 1000.0
            else:
                jitter_s = 0.01

        ts = _make_timestamps(hz, duration_s=1.0, jitter_s=jitter_s)
        topic_timestamps[spec.topic] = ts
        topic_present[spec.topic] = True

    tf_edges = _build_tf_edges(pf.required_tf_chains)
    if "tf_broken" in active_faults and tf_edges:
        tf_edges = tf_edges[1:]

    grav_vec = _AXIS_GRAVITY[pf.imu_expected_gravity_axis]
    if "imu_inverted" in active_faults:
        grav_vec = (-grav_vec[0], -grav_vec[1], -grav_vec[2])
    elif "imu_bad_gravity" in active_faults:
        scale = 0.55
        grav_vec = (grav_vec[0] * scale, grav_vec[1] * scale, grav_vec[2] * scale)

    imu_accels: list[tuple[float, float, float]] = []
    imu_gyros: list[tuple[float, float, float]] = []
    if pf.imu_topic:
        for i in range(20):
            wobble = 0.02 * math.sin(i * 0.5)
            imu_accels.append((grav_vec[0] + wobble, grav_vec[1] - wobble, grav_vec[2]))
            imu_gyros.append((0.002, -0.001, 0.001))

    ros_distro = (
        pf.ros_distro_hint
        if pf.ros_distro_hint and pf.ros_distro_hint.lower() != "auto"
        else "jazzy"
    )
    bundle = Ros2SampleBundle(
        ros_distro=ros_distro,
        rclpy_available=True,
        sample_duration_s=1.0,
        topic_timestamps=topic_timestamps,
        topic_present=topic_present,
        tf_edges=tf_edges,
        imu_accels=imu_accels,
        imu_gyros=imu_gyros,
    )

    # L3: System health
    max_temp = 48.0
    if "thermal_critical" in active_faults:
        max_temp = pf.cpu_temp_max_c + 4.0

    clock_synced = True
    clock_offset_ms = 1.2
    if "warn_only" in active_faults:
        clock_synced = False
    if "clock_drift" in active_faults:
        clock_offset_ms = pf.max_clock_offset_ms + 35.0

    system_health = SystemHealthStatus(
        hostname="robokit-mock-board",
        platform="Linux-mock-x86_64",
        cpu_count=8,
        load_avg_1m=1.4,
        cpu_usage_pct=22.5,
        mem_total_mb=16384.0,
        mem_available_mb=11200.0,
        mem_free_pct=68.4,
        disk_free_pct=62.1,
        thermal_zones={"cpu_pkg": max_temp, "gpu_0": max(42.0, max_temp - 5.0)},
        max_temp_c=max_temp,
        clock_synced=clock_synced,
        clock_offset_ms=clock_offset_ms,
        clock_source="mock-chronyc",
    )

    return iface_statuses, frames_by_bus, device_paths_present, bundle, system_health


__all__ = ["FAULT_SCENARIOS", "generate_mock_inputs"]
