"""Tests for Tool 2 L1 CAN, L2 ROS 2, L3 system evaluators, rule overrides, and lazy imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from robokit.core.schema import (
    CanBusConfig,
    MotorCanConfig,
    PreflightConfig,
    PreflightTopicSpec,
    RobotProfile,
    RuleOverride,
    Severity,
)
from robokit.parsers.configs import load_can_mapping
from robokit.preflight.can_bus import evaluate_can_layer, parse_ip_link_json
from robokit.preflight.decoders import encode_damiao_feedback, encode_odrive_feedback
from robokit.preflight.models import CanInterfaceStatus, RawCanFrame, SystemHealthStatus
from robokit.preflight.ros2 import Ros2SampleBundle, evaluate_ros2_telemetry
from robokit.preflight.system import collect_system_health, evaluate_system_health

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_PROFILE = REPO_ROOT / "examples" / "wheel_legged_dog" / "robot_profile.yaml"


def test_lazy_imports_no_rclpy_or_python_can() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, robokit, robokit.cli, robokit.preflight; "
                "assert 'rclpy' not in sys.modules; "
                "assert 'can' not in sys.modules; "
                "print('LAZY_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_OK" in proc.stdout


def test_load_can_mapping_follows_profile_reference() -> None:
    buses, motors = load_can_mapping(DOG_PROFILE)
    assert len(buses) == 2
    assert len(motors) == 16
    assert {b.interface for b in buses} == {"can0", "can1"}


def test_parse_ip_link_json_and_all_l1_can_rules() -> None:
    sample_json = [
        {
            "ifname": "can0",
            "flags": ["UP", "LOWER_UP"],
            "operstate": "UP",
            "linkinfo": {
                "info_kind": "can",
                "info_data": {
                    "state": "ERROR-ACTIVE",
                    "bittiming": {"bitrate": 1000000},
                    "berr_counter": {"tx": 0, "rx": 0},
                },
            },
            "stats64": {
                "rx": {"packets": 100, "errors": 0},
                "tx": {"packets": 0, "errors": 0},
            },
        }
    ]
    parsed = parse_ip_link_json(sample_json, "can0", expected_bitrate=1000000)
    assert parsed.exists is True
    assert parsed.is_up is True
    assert parsed.can_state == "ERROR-ACTIVE"
    assert parsed.bitrate == 1000000
    assert parsed.driver == "can"

    missing = parse_ip_link_json([], "can9", expected_bitrate=1000000)
    assert missing.exists is False

    profile = RobotProfile(
        name="l1_test",
        can_buses=[
            CanBusConfig(interface="can0", bitrate=1000000),
            CanBusConfig(interface="can1", bitrate=1000000),
            CanBusConfig(interface="can2", bitrate=1000000),
            CanBusConfig(interface="can3", bitrate=1000000),
        ],
        motors=[
            MotorCanConfig(
                joint="j_ok_fault",
                bus="can0",
                motor_id=1,
                feedback_id=17,
                motor_type="dm_j8009",
                temp_warn_c=60.0,
                temp_max_c=80.0,
                safe_init_window=[-0.5, 0.5],
            ),
            MotorCanConfig(
                joint="j_offline",
                bus="can0",
                motor_id=2,
                feedback_id=18,
                motor_type="dm_j8009",
            ),
            MotorCanConfig(
                joint="j_odrive",
                bus="can0",
                motor_id=3,
                motor_type="odrive",
                temp_warn_c=55.0,
                temp_max_c=75.0,
            ),
        ],
        preflight=PreflightConfig(
            required_devices=["/dev/fake_imu"],
            bus_voltage_range=(44.0, 54.0),
        ),
    )

    ifaces = [
        CanInterfaceStatus(
            interface="can0",
            exists=True,
            is_up=True,
            operstate="UP",
            can_state="BUS-OFF",
            bitrate=500000,
            expected_bitrate=1000000,
            tx_errors=15,
            rx_errors=2,
            bus_errors=12,
        ),
        CanInterfaceStatus(
            interface="can1", exists=True, is_up=False, operstate="DOWN", can_state="STOPPED"
        ),
        CanInterfaceStatus(
            interface="can2", exists=False, is_up=False, operstate="MISSING"
        ),
        CanInterfaceStatus(
            interface="can3",
            exists=True,
            is_up=True,
            operstate="UP",
            can_state="ERROR-PASSIVE",
            bitrate=1000000,
            expected_bitrate=1000000,
        ),
    ]

    frames = {
        "can0": [
            encode_damiao_feedback(
                profile.motors[0],
                joint_pos=1.2,
                temp_mos=65.0,
                temp_rotor=85.0,
                state_code=0xA,
            ),
            *encode_odrive_feedback(
                profile.motors[2],
                joint_pos=0.0,
                bus_voltage=38.0,
            ),
            RawCanFrame(bus="can0", arbitration_id=0x777, data=b"\x00\x01"),
        ]
    }

    res, _, motors, unexpected = evaluate_can_layer(
        profile, ifaces, frames, device_paths_present={"/dev/fake_imu": False}
    )
    rule_ids = {i.rule_id for i in res.issues}
    expected_rules = {
        "DEVICE_MISSING",
        "CAN_INTERFACE_MISSING",
        "CAN_INTERFACE_DOWN",
        "CAN_BITRATE_MISMATCH",
        "CAN_BUS_OFF",
        "CAN_ERROR_STATE",
        "CAN_ERROR_COUNTERS_HIGH",
        "MOTOR_OFFLINE",
        "MOTOR_FAULT_CODE",
        "MOTOR_TEMP_WARN",
        "MOTOR_TEMP_OVER_MAX",
        "MOTOR_VOLTAGE_OUT_OF_RANGE",
        "MOTOR_OUT_OF_SAFE_INIT_WINDOW",
        "CAN_UNEXPECTED_ID",
    }
    assert expected_rules.issubset(rule_ids), f"Missing: {expected_rules - rule_ids}"
    assert res.passed is False
    assert motors[0].in_safe_init_window is False
    assert 0x777 in unexpected["can0"]


def test_l2_ros2_evaluation_rules_and_bidirectional_tf() -> None:
    profile = RobotProfile(
        name="l2_test",
        preflight=PreflightConfig(
            ros_distro_hint="humble",
            expected_topics=[
                PreflightTopicSpec(topic="/joint_states", min_hz=100.0, max_jitter_ms=2.0, required=True),
                PreflightTopicSpec(topic="/scan", min_hz=10.0, max_jitter_ms=5.0, required=False),
                PreflightTopicSpec(topic="/slow_req", min_hz=50.0, max_jitter_ms=1.0, required=True),
            ],
            required_tf_chains=[("odom", "lidar_link"), ("odom", "missing_link")],
            imu_topic="/imu/data",
            imu_gravity_tol=0.5,
            imu_expected_gravity_axis="+z",
            imu_max_gyro_bias=0.05,
        ),
    )

    # rclpy unavailable -> ROS2_UNAVAILABLE error
    res_unavail, _, _, _ = evaluate_ros2_telemetry(
        profile, Ros2SampleBundle(ros_distro="jazzy", rclpy_available=False)
    )
    assert any(i.rule_id == "ROS2_UNAVAILABLE" for i in res_unavail.issues)
    assert res_unavail.passed is False

    # Construct timestamps for /slow_req at 20 Hz with jitter
    slow_ts = []
    t = 0.0
    for i in range(10):
        t += 0.05 + (0.008 if i % 2 else -0.008)
        slow_ts.append(t)

    bundle = Ros2SampleBundle(
        ros_distro="jazzy",
        rclpy_available=True,
        topic_timestamps={"/slow_req": slow_ts},
        topic_present={"/slow_req": True},
        tf_edges=[("base_link", "odom"), ("base_link", "lidar_link")],
        imu_accels=[(0.0, 0.0, -5.0)] * 5,
        imu_gyros=[(0.1, 0.0, 0.0)] * 5,
    )
    res, topics, tf_chains, imu = evaluate_ros2_telemetry(profile, bundle)
    rule_ids = {i.rule_id for i in res.issues}
    assert {
        "ROS_DISTRO_MISMATCH",
        "ROS_TOPIC_MISSING",
        "ROS_TOPIC_LOW_HZ",
        "ROS_TOPIC_HIGH_JITTER",
        "ROS_TF_CHAIN_BROKEN",
        "IMU_GRAVITY_MISMATCH",
        "IMU_ORIENTATION_SUSPECT",
        "IMU_GYRO_BIAS_HIGH",
    }.issubset(rule_ids)
    assert tf_chains[0].connected is True
    assert tf_chains[0].path == ["odom", "base_link", "lidar_link"]
    assert tf_chains[1].connected is False
    assert imu is not None and imu.orientation_ok is False
    assert any(t.status == "block" for t in topics if t.topic == "/joint_states")
    assert any(t.status == "warn" for t in topics if t.topic == "/scan")


def test_l3_system_rules_overrides_and_live_smoke() -> None:
    profile = RobotProfile(
        name="l3_test",
        preflight=PreflightConfig(
            cpu_temp_warn_c=70.0,
            cpu_temp_max_c=85.0,
            min_free_mem_pct=15.0,
            min_free_disk_pct=15.0,
            max_load_per_core=1.0,
            max_clock_offset_ms=20.0,
        ),
    )
    bad = SystemHealthStatus(
        hostname="board",
        platform="linux",
        cpu_count=4,
        load_avg_1m=8.0,
        mem_total_mb=8000.0,
        mem_available_mb=400.0,
        mem_free_pct=5.0,
        disk_free_pct=5.0,
        thermal_zones={"cpu": 92.0},
        max_temp_c=92.0,
        clock_synced=False,
        clock_offset_ms=45.0,
        clock_source="chronyc",
    )
    res = evaluate_system_health(bad, profile)
    assert {
        "SYSTEM_TEMP_CRITICAL",
        "SYSTEM_MEM_LOW",
        "SYSTEM_DISK_LOW",
        "SYSTEM_LOAD_HIGH",
        "CLOCK_UNSYNCED",
        "CLOCK_OFFSET_HIGH",
    }.issubset({i.rule_id for i in res.issues})

    # Rule overrides: ignore temp crit, promote mem warn -> error, relax clock offset threshold
    profile_ovr = profile.model_copy(
        update={
            "rules": {
                "SYSTEM_TEMP_CRITICAL": RuleOverride(severity="ignore"),
                "SYSTEM_MEM_LOW": RuleOverride(severity="error"),
                "CLOCK_OFFSET_HIGH": RuleOverride(threshold=100.0),
            }
        }
    )
    res_ovr = evaluate_system_health(bad, profile_ovr)
    by_rule = {i.rule_id: i for i in res_ovr.issues}
    assert "SYSTEM_TEMP_CRITICAL" not in by_rule
    assert by_rule["SYSTEM_MEM_LOW"].severity == Severity.ERROR
    assert "CLOCK_OFFSET_HIGH" not in by_rule

    # Live host smoke probe must succeed without psutil
    live = collect_system_health()
    assert live.cpu_count >= 1
    assert 0.0 <= live.disk_free_pct <= 100.0


def test_required_devices_glob_python_can_drain_ros2_stall_and_timedatectl(
    tmp_path: Path, monkeypatch: object
) -> None:
    import types
    from robokit.preflight.can_bus import _sniff_with_python_can
    from robokit.preflight.system import parse_timedatectl_offset_ms

    # Glob device matching
    dev_file = tmp_path / "ttyACM0"
    dev_file.write_text("ok", encoding="utf-8")
    prof_glob = RobotProfile(
        name="glob_test",
        preflight=PreflightConfig(
            required_devices=[str(tmp_path / "ttyACM*"), str(tmp_path / "video*")]
        ),
    )
    res_glob, _, _, _ = evaluate_can_layer(prof_glob, [], {})
    missing = [i.target for i in res_glob.issues if i.rule_id == "DEVICE_MISSING"]
    assert missing == [str(tmp_path / "video*")]

    # python-can non-blocking drain across active + silent buses
    class FakeMsg:
        def __init__(self, arb_id: int, data: bytes) -> None:
            self.arbitration_id = arb_id
            self.data = data
            self.is_extended_id = False
            self.is_error_frame = False
            self.timestamp = 1.0

    queues: dict[str, list[FakeMsg]] = {
        "can0": [FakeMsg(0x11, b"\x00" * 8) for _ in range(5)],
        "can1": [],
    }
    timeouts_seen: list[float | None] = []

    class FakeBus:
        def __init__(self, interface: str, channel: str, receive_own_messages: bool) -> None:
            self.channel = channel

        def recv(self, timeout: float | None = None) -> FakeMsg | None:
            timeouts_seen.append(timeout)
            q = queues[self.channel]
            return q.pop(0) if q else None

        def shutdown(self) -> None:
            return None

    fake_can = types.SimpleNamespace(Bus=FakeBus)
    monkeypatch.setitem(sys.modules, "can", fake_can)  # type: ignore[attr-defined]
    sniffed = _sniff_with_python_can(["can0", "can1"], duration_s=0.06)
    assert len(sniffed["can0"]) == 5
    assert sniffed["can1"] == []
    assert all(t == 0.0 for t in timeouts_seen)

    # ROS 2 burst-then-stall detection via sample_duration_s
    prof_stall = RobotProfile(
        name="stall_test",
        preflight=PreflightConfig(
            expected_topics=[PreflightTopicSpec(topic="/imu/data", min_hz=50.0, required=True)]
        ),
    )
    bundle_stall = Ros2SampleBundle(
        ros_distro="jazzy",
        rclpy_available=True,
        sample_duration_s=1.5,
        topic_timestamps={"/imu/data": [0.001, 0.006]},
        topic_present={"/imu/data": True},
    )
    res_stall, topics_stall, _, _ = evaluate_ros2_telemetry(prof_stall, bundle_stall)
    assert any(i.rule_id == "ROS_TOPIC_LOW_HZ" for i in res_stall.issues)
    assert topics_stall[0].measured_hz < 5.0

    # timedatectl Unicode microsecond/ms/s offset parsing
    assert parse_timedatectl_offset_ms("      Offset: -123.4µs\n") == -0.123
    assert parse_timedatectl_offset_ms("      Offset: -250μs\n") == -0.25
    assert parse_timedatectl_offset_ms("      Offset: +420us\n") == 0.42
    assert parse_timedatectl_offset_ms("      Offset: -5.5ms\n") == -5.5
    assert parse_timedatectl_offset_ms("      Offset: +0.02s\n") == 20.0
    assert parse_timedatectl_offset_ms("no offset here") is None

