"""L2 ROS 2 perception, topic rate/jitter, TF tree, and static IMU preflight plugin.

Lazily imports ``rclpy`` only inside ``collect_ros2_live`` so that ``robokit``
stays usable with zero ROS 2 environment sourced (both Humble and Jazzy).
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from typing import Any

from pydantic import BaseModel, Field

from robokit.core.schema import CheckIssue, RobotProfile, Severity
from robokit.preflight import PreflightResult
from robokit.preflight.models import (
    ImuHealthStatus,
    TfChainStatus,
    TopicHealthStatus,
    apply_rule_override,
    make_issue,
    summarize_issues,
)

_GRAVITY_STD = 9.80665
_AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


class Ros2SampleBundle(BaseModel):
    """Collected ROS 2 topic timestamps, TF edges, and IMU samples."""

    ros_distro: str | None = None
    rclpy_available: bool = False
    sample_duration_s: float | None = None
    topic_timestamps: dict[str, list[float]] = Field(default_factory=dict)
    topic_present: dict[str, bool] = Field(default_factory=dict)
    tf_edges: list[tuple[str, str]] = Field(default_factory=list)
    imu_accels: list[tuple[float, float, float]] = Field(default_factory=list)
    imu_gyros: list[tuple[float, float, float]] = Field(default_factory=list)


def _find_tf_path(
    edges: list[tuple[str, str]],
    start: str,
    goal: str,
) -> list[str]:
    """Find shortest frame path treating TF tree edges bidirectionally."""
    if start == goal:
        return [start]
    adjacency: dict[str, list[str]] = {}
    for parent, child in edges:
        adjacency.setdefault(parent, []).append(child)
        adjacency.setdefault(child, []).append(parent)
    if start not in adjacency or goal not in adjacency:
        return []

    queue: deque[list[str]] = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        for nxt in adjacency.get(node, ()):
            if nxt == goal:
                return [*path, nxt]
            if nxt not in visited:
                visited.add(nxt)
                queue.append([*path, nxt])
    return []


def collect_ros2_live(profile: RobotProfile, duration_s: float) -> Ros2SampleBundle:
    """Subscribe read-only to configured ROS 2 topics, TF, and IMU for ``duration_s``."""
    ros_distro = os.environ.get("ROS_DISTRO") or None
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rosidl_runtime_py.utilities import get_message
    except ImportError:
        return Ros2SampleBundle(ros_distro=ros_distro, rclpy_available=False)

    pf = profile.preflight
    topic_timestamps: dict[str, list[float]] = {
        spec.topic: [] for spec in pf.expected_topics
    }
    topic_present: dict[str, bool] = {spec.topic: False for spec in pf.expected_topics}
    tf_edges_set: set[tuple[str, str]] = set()
    imu_accels: list[tuple[float, float, float]] = []
    imu_gyros: list[tuple[float, float, float]] = []

    did_init = False
    node: Any = None
    elapsed_s = 0.0
    try:
        if not rclpy.ok():
            rclpy.init(args=None)
            did_init = True

        node = Node(f"robokit_preflight_probe_{os.getpid()}")
        sensor_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
        tf_static_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # Allow brief DDS discovery before building type fallback map.
        discovery_end = time.monotonic() + 0.3
        while time.monotonic() < discovery_end:
            rclpy.spin_once(node, timeout_sec=0.05)

        graph_types = {
            name: types for name, types in node.get_topic_names_and_types()
        }
        subscriptions: list[Any] = []

        imu_topic = pf.imu_topic
        subscribed_imu = False

        for spec in pf.expected_topics:
            types = graph_types.get(spec.topic, [])
            if types:
                topic_present[spec.topic] = True
            msg_type_str = spec.msg_type or (types[0] if types else None)
            if not msg_type_str:
                continue
            try:
                msg_cls = get_message(msg_type_str)
            except Exception:
                continue

            is_imu = bool(imu_topic and spec.topic == imu_topic)
            if is_imu:
                subscribed_imu = True

            def _make_cb(topic_name: str, capture_imu: bool) -> Any:
                def _cb(msg: Any) -> None:
                    topic_present[topic_name] = True
                    topic_timestamps[topic_name].append(time.monotonic())
                    if capture_imu:
                        accel = getattr(msg, "linear_acceleration", None)
                        gyro = getattr(msg, "angular_velocity", None)
                        if accel is not None:
                            imu_accels.append(
                                (float(accel.x), float(accel.y), float(accel.z))
                            )
                        if gyro is not None:
                            imu_gyros.append(
                                (float(gyro.x), float(gyro.y), float(gyro.z))
                            )

                return _cb

            subscriptions.append(
                node.create_subscription(
                    msg_cls,
                    spec.topic,
                    _make_cb(spec.topic, is_imu),
                    sensor_qos,
                )
            )

        if imu_topic and not subscribed_imu:
            types = graph_types.get(imu_topic, [])
            msg_type_str = types[0] if types else "sensor_msgs/msg/Imu"
            try:
                imu_cls = get_message(msg_type_str)

                def _imu_cb(msg: Any) -> None:
                    accel = getattr(msg, "linear_acceleration", None)
                    gyro = getattr(msg, "angular_velocity", None)
                    if accel is not None:
                        imu_accels.append((float(accel.x), float(accel.y), float(accel.z)))
                    if gyro is not None:
                        imu_gyros.append((float(gyro.x), float(gyro.y), float(gyro.z)))

                subscriptions.append(
                    node.create_subscription(imu_cls, imu_topic, _imu_cb, sensor_qos)
                )
            except Exception:
                pass

        if pf.required_tf_chains:
            try:
                tf_msg_cls = get_message("tf2_msgs/msg/TFMessage")

                def _tf_cb(msg: Any) -> None:
                    for transform in getattr(msg, "transforms", ()):
                        parent = str(transform.header.frame_id).lstrip("/")
                        child = str(transform.child_frame_id).lstrip("/")
                        if parent and child:
                            tf_edges_set.add((parent, child))

                subscriptions.append(
                    node.create_subscription(tf_msg_cls, "/tf", _tf_cb, sensor_qos)
                )
                subscriptions.append(
                    node.create_subscription(
                        tf_msg_cls, "/tf_static", _tf_cb, tf_static_qos
                    )
                )
            except Exception:
                pass

        spin_start = time.monotonic()
        deadline = spin_start + max(0.1, duration_s)
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        elapsed_s = max(0.0, time.monotonic() - spin_start)

        _ = subscriptions
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if did_init:
            try:
                rclpy.shutdown()
            except Exception:
                pass

    return Ros2SampleBundle(
        ros_distro=ros_distro,
        rclpy_available=True,
        sample_duration_s=elapsed_s,
        topic_timestamps=topic_timestamps,
        topic_present=topic_present,
        tf_edges=sorted(tf_edges_set),
        imu_accels=imu_accels,
        imu_gyros=imu_gyros,
    )


def evaluate_ros2_telemetry(
    profile: RobotProfile,
    bundle: Ros2SampleBundle,
) -> tuple[
    PreflightResult,
    list[TopicHealthStatus],
    list[TfChainStatus],
    ImuHealthStatus | None,
]:
    """Evaluate collected ROS 2 topic rates/jitter, TF connectivity, and static IMU sanity."""
    issues: list[CheckIssue] = []
    pf = profile.preflight

    has_required_ros = (
        any(spec.required for spec in pf.expected_topics)
        or bool(pf.required_tf_chains)
        or bool(pf.imu_topic)
    )

    if not bundle.rclpy_available:
        make_issue(
            issues,
            rule_id="ROS2_UNAVAILABLE",
            default_severity=Severity.ERROR if has_required_ros else Severity.WARN,
            category="ros2",
            target="ros2",
            target_type="system",
            profile=profile,
            message="rclpy is not available in this Python environment; live ROS 2 checks could not run.",
            suggestion="Source ROS 2 (e.g. `source /opt/ros/humble/setup.bash` or `jazzy`) or use --mock / --skip-ros2.",
        )
        summary = summarize_issues(issues)
        return (
            PreflightResult(
                plugin_name="ros2",
                passed=(summary["error"] == 0),
                summary=summary,
                issues=issues,
                metadata={"ros_distro": bundle.ros_distro},
            ),
            [],
            [],
            None,
        )

    if (
        pf.ros_distro_hint
        and pf.ros_distro_hint.lower() != "auto"
        and bundle.ros_distro
        and bundle.ros_distro.lower() != pf.ros_distro_hint.lower()
    ):
        make_issue(
            issues,
            rule_id="ROS_DISTRO_MISMATCH",
            default_severity=Severity.WARN,
            category="ros2",
            target=bundle.ros_distro,
            target_type="config",
            profile=profile,
            message=(
                f"Active ROS_DISTRO is '{bundle.ros_distro}', "
                f"but profile hints '{pf.ros_distro_hint}'."
            ),
            suggestion="Confirm message definitions and QoS compatibility across Humble/Jazzy nodes.",
        )

    # Topics rate & jitter evaluation
    topic_statuses: list[TopicHealthStatus] = []
    for spec in pf.expected_topics:
        ts = sorted(bundle.topic_timestamps.get(spec.topic, []))
        present = bool(bundle.topic_present.get(spec.topic, False) or len(ts) > 0)
        measured_hz = 0.0
        jitter_ms: float | None = None
        if len(ts) >= 2:
            dts = [ts[i + 1] - ts[i] for i in range(len(ts) - 1) if ts[i + 1] > ts[i]]
            if dts:
                mean_dt = sum(dts) / len(dts)
                measured_hz = 1.0 / mean_dt if mean_dt > 0 else 0.0
                if len(dts) >= 2:
                    variance = sum((dt - mean_dt) ** 2 for dt in dts) / len(dts)
                    jitter_ms = math.sqrt(variance) * 1000.0
                else:
                    jitter_ms = 0.0
        if bundle.sample_duration_s is not None and bundle.sample_duration_s > 0:
            window_hz = len(ts) / bundle.sample_duration_s
            if len(ts) >= 2 and measured_hz > 0:
                measured_hz = min(measured_hz, window_hz)
            elif len(ts) == 1:
                measured_hz = window_hz

        status_label: str = "ok"
        if not present or len(ts) == 0:
            default_sev = Severity.ERROR if spec.required else Severity.WARN
            eff_sev, _ = apply_rule_override("ROS_TOPIC_MISSING", default_sev, profile)
            if eff_sev == Severity.ERROR:
                status_label = "block"
            elif eff_sev == Severity.WARN and status_label == "ok":
                status_label = "warn"
            make_issue(
                issues,
                rule_id="ROS_TOPIC_MISSING",
                default_severity=default_sev,
                category="ros2",
                target=spec.topic,
                target_type="topic",
                profile=profile,
                message=f"Expected topic '{spec.topic}' was not received.",
                suggestion="Verify publisher node is running and DDS domain/QoS match.",
                details={"required": spec.required, "msg_type": spec.msg_type},
            )
        else:
            if measured_hz < spec.min_hz:
                default_sev = Severity.ERROR if spec.required else Severity.WARN
                eff_sev, _ = apply_rule_override("ROS_TOPIC_LOW_HZ", default_sev, profile)
                if eff_sev == Severity.ERROR:
                    status_label = "block"
                elif eff_sev == Severity.WARN and status_label == "ok":
                    status_label = "warn"
                make_issue(
                    issues,
                    rule_id="ROS_TOPIC_LOW_HZ",
                    default_severity=default_sev,
                    category="ros2",
                    target=spec.topic,
                    target_type="topic",
                    profile=profile,
                    message=(
                        f"Topic '{spec.topic}' rate {measured_hz:.1f} Hz is below "
                        f"minimum {spec.min_hz:.1f} Hz."
                    ),
                    suggestion="Check CPU load, USB bandwidth, or sensor driver frame drop.",
                    details={"measured_hz": measured_hz, "min_hz": spec.min_hz},
                )

            if (
                spec.max_jitter_ms is not None
                and jitter_ms is not None
                and jitter_ms > spec.max_jitter_ms
            ):
                eff_sev, _ = apply_rule_override(
                    "ROS_TOPIC_HIGH_JITTER", Severity.WARN, profile
                )
                if eff_sev == Severity.ERROR:
                    status_label = "block"
                elif eff_sev == Severity.WARN and status_label == "ok":
                    status_label = "warn"
                make_issue(
                    issues,
                    rule_id="ROS_TOPIC_HIGH_JITTER",
                    default_severity=Severity.WARN,
                    category="ros2",
                    target=spec.topic,
                    target_type="topic",
                    profile=profile,
                    message=(
                        f"Topic '{spec.topic}' jitter {jitter_ms:.2f} ms exceeds "
                        f"max_jitter_ms {spec.max_jitter_ms:.2f} ms."
                    ),
                    suggestion="Check RT scheduling, background CPU spikes, or Wi-Fi/DDS latency.",
                    details={"jitter_ms": jitter_ms, "max_jitter_ms": spec.max_jitter_ms},
                )

        topic_statuses.append(
            TopicHealthStatus(
                topic=spec.topic,
                msg_type=spec.msg_type,
                required=spec.required,
                present=present,
                sample_count=len(ts),
                measured_hz=round(measured_hz, 3),
                min_hz=spec.min_hz,
                jitter_ms=round(jitter_ms, 3) if jitter_ms is not None else None,
                max_jitter_ms=spec.max_jitter_ms,
                status=status_label,  # type: ignore[arg-type]
            )
        )

    # TF chains check
    tf_statuses: list[TfChainStatus] = []
    for parent, child in pf.required_tf_chains:
        path = _find_tf_path(bundle.tf_edges, parent, child)
        connected = bool(path)
        tf_statuses.append(
            TfChainStatus(parent=parent, child=child, connected=connected, path=path)
        )
        if not connected:
            make_issue(
                issues,
                rule_id="ROS_TF_CHAIN_BROKEN",
                default_severity=Severity.ERROR,
                category="ros2",
                target=f"{parent}->{child}",
                target_type="tf",
                profile=profile,
                message=f"Required TF chain '{parent} -> {child}' is disconnected.",
                suggestion="Verify robot_state_publisher, odometry node, and static TF broadcasters.",
                details={"parent": parent, "child": child},
            )

    # Static IMU check
    imu_status: ImuHealthStatus | None = None
    if pf.imu_topic:
        accels = bundle.imu_accels
        gyros = bundle.imu_gyros
        if not accels:
            imu_status = ImuHealthStatus(topic=pf.imu_topic, sample_count=0)
            make_issue(
                issues,
                rule_id="IMU_MISSING",
                default_severity=Severity.ERROR,
                category="ros2",
                target=pf.imu_topic,
                target_type="imu",
                profile=profile,
                message=f"No IMU samples received on '{pf.imu_topic}'.",
                suggestion="Check IMU USB/UART connection, driver node, and QoS settings.",
            )
        else:
            ax = sum(a[0] for a in accels) / len(accels)
            ay = sum(a[1] for a in accels) / len(accels)
            az = sum(a[2] for a in accels) / len(accels)
            norm = math.sqrt(ax * ax + ay * ay + az * az)
            grav_err = abs(norm - _GRAVITY_STD)

            _, grav_tol_override = apply_rule_override(
                "IMU_GRAVITY_MISMATCH", Severity.ERROR, profile
            )
            grav_tol = (
                grav_tol_override if grav_tol_override is not None else pf.imu_gravity_tol
            )

            expected_vec = _AXIS_VECTORS[pf.imu_expected_gravity_axis]
            proj = ax * expected_vec[0] + ay * expected_vec[1] + az * expected_vec[2]
            orientation_ok = proj >= 0.7 * _GRAVITY_STD

            gyro_bias_norm: float | None = None
            if gyros:
                gx = sum(g[0] for g in gyros) / len(gyros)
                gy = sum(g[1] for g in gyros) / len(gyros)
                gz = sum(g[2] for g in gyros) / len(gyros)
                gyro_bias_norm = math.sqrt(gx * gx + gy * gy + gz * gz)

            imu_status = ImuHealthStatus(
                topic=pf.imu_topic,
                sample_count=len(accels),
                mean_accel=(round(ax, 4), round(ay, 4), round(az, 4)),
                gravity_norm=round(norm, 4),
                gravity_error=round(grav_err, 4),
                gyro_bias_norm=round(gyro_bias_norm, 5) if gyro_bias_norm is not None else None,
                orientation_ok=orientation_ok,
            )

            if grav_err > grav_tol:
                make_issue(
                    issues,
                    rule_id="IMU_GRAVITY_MISMATCH",
                    default_severity=Severity.ERROR,
                    category="ros2",
                    target=pf.imu_topic,
                    target_type="imu",
                    profile=profile,
                    message=(
                        f"IMU gravity norm {norm:.3f} m/s^2 differs from "
                        f"{_GRAVITY_STD:.3f} m/s^2 by {grav_err:.3f} (tol={grav_tol:.3f})."
                    ),
                    suggestion="Keep robot stationary on level ground; check accelerometer units/scale.",
                    details={"gravity_norm": norm, "gravity_error": grav_err, "tol": grav_tol},
                )

            if not orientation_ok:
                make_issue(
                    issues,
                    rule_id="IMU_ORIENTATION_SUSPECT",
                    default_severity=Severity.ERROR,
                    category="ros2",
                    target=pf.imu_topic,
                    target_type="imu",
                    profile=profile,
                    message=(
                        f"IMU gravity vector ({ax:.2f}, {ay:.2f}, {az:.2f}) does not align with "
                        f"expected axis '{pf.imu_expected_gravity_axis}' (proj={proj:.2f} m/s^2)."
                    ),
                    suggestion="Verify IMU mounting orientation and extrinsic TF rotation.",
                    details={
                        "mean_accel": [ax, ay, az],
                        "expected_axis": pf.imu_expected_gravity_axis,
                        "projection": proj,
                    },
                )

            _, bias_tol_override = apply_rule_override(
                "IMU_GYRO_BIAS_HIGH", Severity.WARN, profile
            )
            bias_tol = (
                bias_tol_override if bias_tol_override is not None else pf.imu_max_gyro_bias
            )
            if gyro_bias_norm is not None and gyro_bias_norm > bias_tol:
                make_issue(
                    issues,
                    rule_id="IMU_GYRO_BIAS_HIGH",
                    default_severity=Severity.WARN,
                    category="ros2",
                    target=pf.imu_topic,
                    target_type="imu",
                    profile=profile,
                    message=(
                        f"IMU gyro bias norm {gyro_bias_norm:.4f} rad/s exceeds "
                        f"threshold {bias_tol:.4f} rad/s."
                    ),
                    suggestion="Hold robot still and recalibrate IMU gyroscope bias.",
                    details={"gyro_bias_norm": gyro_bias_norm, "threshold": bias_tol},
                )

    summary = summarize_issues(issues)
    result = PreflightResult(
        plugin_name="ros2",
        passed=(summary["error"] == 0),
        summary=summary,
        issues=issues,
        metadata={
            "ros_distro": bundle.ros_distro,
            "topics_checked": len(topic_statuses),
            "tf_chains_checked": len(tf_statuses),
        },
    )
    return result, topic_statuses, tf_statuses, imu_status


class Ros2PreflightPlugin:
    """Live L2 ROS 2 preflight plugin compatible with Humble and Jazzy."""

    name = "ros2"

    def is_available(self) -> bool:
        try:
            import rclpy  # noqa: F401

            return True
        except ImportError:
            return False

    def run(self, profile: RobotProfile, **kwargs: Any) -> PreflightResult:
        duration_s = float(kwargs.get("duration_s", profile.preflight.sample_duration_s))
        bundle = collect_ros2_live(profile, duration_s)
        result, topics, tf_chains, imu = evaluate_ros2_telemetry(profile, bundle)
        result.metadata.update(
            {
                "ros_distro": bundle.ros_distro,
                "topics": topics,
                "tf_chains": tf_chains,
                "imu": imu,
            }
        )
        return result


__all__ = [
    "Ros2PreflightPlugin",
    "Ros2SampleBundle",
    "collect_ros2_live",
    "evaluate_ros2_telemetry",
]
