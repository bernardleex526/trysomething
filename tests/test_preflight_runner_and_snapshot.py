"""End-to-end tests for Tool 2 preflight runner, all 14 mock scenarios, custom plugins, and snapshots."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from robokit.core.profile import load_profile
from robokit.core.schema import CheckIssue, RobotProfile, Severity
from robokit.preflight import (
    FAULT_SCENARIOS,
    GateVerdict,
    PreflightResult,
    create_diagnostic_snapshot,
    run_preflight,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_PROFILE = REPO_ROOT / "examples" / "wheel_legged_dog" / "robot_profile.yaml"
ARM_PROFILE = REPO_ROOT / "examples" / "arm_6dof" / "robot_profile.yaml"

_SCENARIO_EXPECTED: dict[str, tuple[GateVerdict, int, set[str]]] = {
    "healthy": (GateVerdict.PASS, 0, set()),
    "warn_only": (GateVerdict.WARN, 0, {"MOTOR_TEMP_WARN", "ROS_TOPIC_HIGH_JITTER", "CLOCK_UNSYNCED"}),
    "motor_offline": (GateVerdict.BLOCK, 2, {"MOTOR_OFFLINE"}),
    "motor_overtemp": (GateVerdict.BLOCK, 2, {"MOTOR_TEMP_OVER_MAX"}),
    "motor_fault": (GateVerdict.BLOCK, 2, {"MOTOR_FAULT_CODE"}),
    "unsafe_init_pose": (GateVerdict.BLOCK, 2, {"MOTOR_OUT_OF_SAFE_INIT_WINDOW"}),
    "can_bus_off": (GateVerdict.BLOCK, 2, {"CAN_BUS_OFF", "CAN_ERROR_COUNTERS_HIGH"}),
    "imu_inverted": (GateVerdict.BLOCK, 2, {"IMU_ORIENTATION_SUSPECT"}),
    "imu_bad_gravity": (GateVerdict.BLOCK, 2, {"IMU_GRAVITY_MISMATCH", "IMU_ORIENTATION_SUSPECT"}),
    "topic_low_hz": (GateVerdict.BLOCK, 2, {"ROS_TOPIC_LOW_HZ"}),
    "tf_broken": (GateVerdict.BLOCK, 2, {"ROS_TF_CHAIN_BROKEN"}),
    "clock_drift": (GateVerdict.BLOCK, 2, {"CLOCK_OFFSET_HIGH"}),
    "thermal_critical": (GateVerdict.BLOCK, 2, {"SYSTEM_TEMP_CRITICAL"}),
    "multi_fault": (
        GateVerdict.BLOCK,
        2,
        {"MOTOR_OFFLINE", "CAN_BUS_OFF", "IMU_ORIENTATION_SUSPECT", "CLOCK_OFFSET_HIGH"},
    ),
}


@pytest.mark.parametrize("scenario", sorted(FAULT_SCENARIOS.keys()))
def test_all_14_mock_scenarios_wheel_legged_dog(scenario: str) -> None:
    profile = load_profile(DOG_PROFILE)
    report = run_preflight(profile, mock=True, fault_scenario=scenario)
    expected_verdict, expected_exit, expected_rules = _SCENARIO_EXPECTED[scenario]
    assert report.verdict == expected_verdict
    assert report.exit_code == expected_exit
    assert report.passed is (expected_verdict != GateVerdict.BLOCK)
    assert report.evidence_scope == "REHEARSAL"
    assert report.coverage == "full"
    assert report.motor_enable_authorized is False
    actual_rules = {i.rule_id for i in report.issues}
    assert expected_rules.issubset(actual_rules), f"{scenario}: missing {expected_rules - actual_rules}"


def test_arm_6dof_healthy_and_custom_plugin() -> None:
    profile = load_profile(ARM_PROFILE)

    class DummyPlugin:
        name = "dummy_check"

        def is_available(self) -> bool:
            return True

        def run(self, profile: RobotProfile, **kwargs: object) -> PreflightResult:
            return PreflightResult(
                plugin_name=self.name,
                passed=True,
                summary={"error": 0, "warn": 1, "info": 0},
                issues=[
                    CheckIssue(
                        rule_id="CUSTOM_WARN",
                        severity=Severity.WARN,
                        category="custom",
                        target=profile.name,
                        message="Custom plugin warning.",
                    )
                ],
            )

    report = run_preflight(
        profile,
        mock=True,
        strict=True,
        extra_plugins=[DummyPlugin()],
    )
    assert report.verdict == GateVerdict.WARN
    assert report.exit_code == 1
    assert any(i.rule_id == "CUSTOM_WARN" for i in report.issues)
    assert any(p.plugin_name == "dummy_check" for p in report.plugin_results)


def test_diagnostic_snapshot_tar_and_directory(tmp_path: Path) -> None:
    profile = load_profile(DOG_PROFILE)
    report = run_preflight(profile, mock=True, fault_scenario="multi_fault")

    tar_path = tmp_path / "diag_bundle.tar.gz"
    out_tar = create_diagnostic_snapshot(report, tar_path, profile_path=DOG_PROFILE)
    assert out_tar.is_file()
    with tarfile.open(out_tar, "r:gz") as tar:
        names = set(tar.getnames())
    assert {
        "manifest.json",
        "preflight_report.json",
        "profile/robot_profile.yaml",
        "profile/can_mapping.yaml",
        "diagnostics/can_interfaces.json",
        "diagnostics/motors.json",
        "diagnostics/ros2_summary.json",
        "diagnostics/system_health.json",
        "diagnostics/git_info.json",
        "diagnostics/git_diff.patch",
    }.issubset(names)

    dir_path = tmp_path / "diag_dir"
    out_dir = create_diagnostic_snapshot(report, dir_path, profile_path=DOG_PROFILE)
    assert out_dir.is_dir()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "BLOCK"
    assert manifest["exit_code"] == 2
    assert (out_dir / "profile" / "can_mapping.yaml").is_file()

    # Overwriting a valid prior robokit snapshot directory succeeds
    out_dir2 = create_diagnostic_snapshot(report, dir_path, profile_path=DOG_PROFILE)
    assert out_dir2 == out_dir

    # Non-empty unrelated directory MUST NOT be deleted
    user_dir = tmp_path / "important_dir"
    user_dir.mkdir()
    keep_file = user_dir / "keep.txt"
    keep_file.write_text("do not delete", encoding="utf-8")
    with pytest.raises(FileExistsError):
        create_diagnostic_snapshot(report, user_dir, profile_path=DOG_PROFILE)
    assert keep_file.read_text(encoding="utf-8") == "do not delete"

    # Existing regular file path MUST raise FileExistsError
    existing_file = tmp_path / "not_a_dir"
    existing_file.write_text("hello", encoding="utf-8")
    with pytest.raises(FileExistsError):
        create_diagnostic_snapshot(report, existing_file, profile_path=DOG_PROFILE)
    assert existing_file.read_text(encoding="utf-8") == "hello"



def test_unknown_layer_is_rejected_before_probing() -> None:
    profile = load_profile(DOG_PROFILE)
    with pytest.raises(ValueError, match="Invalid layer"):
        run_preflight(profile, layers=("typo",))


@pytest.mark.parametrize(
    ("layers", "scope", "coverage"),
    [
        ((), "INCOMPLETE", "none"),
        (("can",), "PARTIAL", "partial"),
        (("can", "ros2", "system"), "LIVE_DIAGNOSTICS", "full"),
    ],
)
def test_live_report_scope_with_offline_plugin_stubs(
    monkeypatch: pytest.MonkeyPatch,
    layers: tuple[str, ...],
    scope: str,
    coverage: str,
) -> None:
    from click.testing import CliRunner

    from robokit.cli import main
    from robokit.preflight.can_bus import CanPreflightPlugin
    from robokit.preflight.ros2 import Ros2PreflightPlugin
    from robokit.preflight.system import SystemPreflightPlugin

    # Stub the public plugin boundary; no CAN, ROS, or system probes run.
    def fake_run(self: object, profile: RobotProfile, **kwargs: object) -> PreflightResult:
        return PreflightResult(
            plugin_name="offline_test_stub", passed=True,
            summary={"error": 0, "warn": 0, "info": 0}, issues=[],
        )

    for plugin in (CanPreflightPlugin, Ros2PreflightPlugin, SystemPreflightPlugin):
        monkeypatch.setattr(plugin, "run", fake_run)

    profile = load_profile(DOG_PROFILE)
    report = run_preflight(profile, layers=layers)
    assert report.evidence_scope == scope
    assert report.coverage == coverage
    assert report.motor_enable_authorized is False
    assert report.mode == "live"
    assert report.exit_code == (0 if layers else 3)
    result = CliRunner().invoke(
        main, ["preflight", "--profile", str(DOG_PROFILE), "--layers", ",".join(layers)]
    )
    assert result.exit_code == report.exit_code
    assert scope in result.output
    assert "SAFE TO ENABLE" not in result.output
    assert "NO MOTOR ENABLE AUTHORIZATION" in result.output
    if layers:
        assert "SELECTED DIAGNOSTICS PASSED" in result.output
