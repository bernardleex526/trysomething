"""Tests for the rk CLI commands."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from robokit.core.profile import load_profile

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_DIR = REPO_ROOT / "examples" / "wheel_legged_dog"
DOG_PROFILE = DOG_DIR / "robot_profile.yaml"
DOG_URDF = DOG_DIR / "urdf" / "wheel_legged_dog.urdf"
ARM_PROFILE = REPO_ROOT / "examples" / "arm_6dof" / "robot_profile.yaml"


def _run_rk(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["rk", *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(REPO_ROOT),
    )


def test_rk_urdf_check_pass_json_fail_and_strict(tmp_path: Path) -> None:
    # Clean pass
    res_ok = _run_rk("urdf", "check", str(DOG_PROFILE))
    assert res_ok.returncode == 0, res_ok.stderr

    # Pure JSON output
    res_json = _run_rk("urdf", "check", str(DOG_PROFILE), "--json")
    assert res_json.returncode == 0, res_json.stderr
    data = json.loads(res_json.stdout)
    assert data["passed"] is True
    assert data["summary"]["error"] == 0

    # Broken URDF -> exit 1
    broken = tmp_path / "broken.urdf"
    broken.write_text(
        """
        <robot name="broken">
          <link name="base_link">
            <inertial>
              <mass value="-1.0"/>
              <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
            </inertial>
          </link>
        </robot>
        """,
        encoding="utf-8",
    )
    res_fail = _run_rk("urdf", "check", str(broken))
    assert res_fail.returncode == 1

    # Warning-only URDF -> exit 0 without --strict, exit 1 with --strict
    warn_only = tmp_path / "warn.urdf"
    warn_only.write_text(
        """
        <robot name="warn_bot">
          <link name="base_link">
            <inertial>
              <mass value="1.0"/>
              <inertia ixx="0.05" iyy="0.05" izz="0.05" ixy="0" ixz="0" iyz="0"/>
            </inertial>
            <visual><geometry><box size="0.2 0.2 0.2"/></geometry></visual>
          </link>
        </robot>
        """,
        encoding="utf-8",
    )
    assert _run_rk("urdf", "check", str(warn_only)).returncode == 0
    assert _run_rk("urdf", "check", str(warn_only), "--strict").returncode == 1


def test_rk_sim2real_audit_and_export(tmp_path: Path) -> None:
    # Valid profiles
    assert _run_rk("sim2real", "audit", "--profile", str(DOG_PROFILE)).returncode == 0
    assert _run_rk("sim2real", "audit", "--profile", str(ARM_PROFILE)).returncode == 0

    # Pure JSON output
    res_json = _run_rk("sim2real", "audit", "--profile", str(DOG_PROFILE), "--json")
    assert res_json.returncode == 0
    parsed = json.loads(res_json.stdout)
    assert parsed["passed"] is True
    assert parsed["summary"]["error"] == 0

    # Reordered RL policy -> warning (exit 0 normal, exit 1 strict)
    reordered = DOG_DIR / "configs" / "rl_policy_reordered.yaml"
    res_reord = _run_rk("sim2real", "audit", "--profile", str(DOG_PROFILE), "--rl", str(reordered), "--json")
    assert res_reord.returncode == 0
    assert "urdf_to_rl" in json.loads(res_reord.stdout)["index_maps"]
    assert _run_rk("sim2real", "audit", "--profile", str(DOG_PROFILE), "--rl", str(reordered), "--strict").returncode == 1

    # Faulty RL config -> exit 1
    bad_rl = tmp_path / "bad_rl.yaml"
    bad_rl.write_text("joint_order: [FL_hip_joint]\nkp: {FL_hip_joint: -10.0}\n", encoding="utf-8")
    assert _run_rk("sim2real", "audit", "--profile", str(DOG_PROFILE), "--rl", str(bad_rl)).returncode == 1

    # All 5 export formats with -o
    for fmt, ext in (("cpp", "hpp"), ("python", "py"), ("isaac", "py"), ("mujoco", "xml"), ("yaml", "yaml")):
        out = tmp_path / f"export.{ext}"
        res_exp = _run_rk("sim2real", "export", "--profile", str(DOG_PROFILE), "--format", fmt, "-o", str(out))
        assert res_exp.returncode == 0, res_exp.stderr
        assert out.is_file() and len(out.read_text(encoding="utf-8")) > 20


def test_rk_profile_init_and_preflight(tmp_path: Path) -> None:
    out_profile = tmp_path / "init_profile.yaml"
    res_init = _run_rk("profile", "init", str(DOG_URDF), "-o", str(out_profile))
    assert res_init.returncode == 0, res_init.stderr
    assert out_profile.is_file()
    loaded = load_profile(out_profile)
    assert loaded.morphology == "wheel_legged"
    assert len(loaded.wheel_joints) == 4

    res_pf = _run_rk("preflight", "--plan", "--profile", str(DOG_PROFILE))
    assert res_pf.returncode == 0, res_pf.stderr
    assert "can0" in res_pf.stdout
    assert "can1" in res_pf.stdout
    assert "Preflight" in res_pf.stdout


def test_rk_preflight_cli_mock_scenarios_and_snapshot(tmp_path: Path) -> None:
    res_list = _run_rk("preflight", "--list-scenarios")
    assert res_list.returncode == 0, res_list.stderr
    assert "motor_offline" in res_list.stdout
    assert "multi_fault" in res_list.stdout

    res_ok = _run_rk("preflight", "--mock", "--profile", str(DOG_PROFILE))
    assert res_ok.returncode == 0, res_ok.stderr
    assert "PREFLIGHT PASS" in res_ok.stdout

    res_arm = _run_rk("preflight", "--mock", "--profile", str(ARM_PROFILE))
    assert res_arm.returncode == 0, res_arm.stderr
    assert "PREFLIGHT PASS" in res_arm.stdout

    res_block = _run_rk(
        "preflight", "--mock", "--fault-scenario", "motor_offline", "--profile", str(DOG_PROFILE)
    )
    assert res_block.returncode == 2
    assert "BLOCK" in res_block.stdout

    res_warn = _run_rk(
        "preflight", "--mock", "--fault-scenario", "warn_only", "--profile", str(DOG_PROFILE)
    )
    assert res_warn.returncode == 0
    res_warn_strict = _run_rk(
        "preflight",
        "--mock",
        "--fault-scenario",
        "warn_only",
        "--profile",
        str(DOG_PROFILE),
        "--strict",
    )
    assert res_warn_strict.returncode == 1

    snap_tar = tmp_path / "snap.tar.gz"
    res_json = _run_rk(
        "preflight",
        "--fault-scenario",
        "multi_fault",
        "--profile",
        str(DOG_PROFILE),
        "--json",
        "--snapshot",
        str(snap_tar),
    )
    assert res_json.returncode == 2
    parsed = json.loads(res_json.stdout)
    assert parsed["verdict"] == "BLOCK"
    assert parsed["exit_code"] == 2
    assert parsed["mode"] == "mock"
    assert snap_tar.is_file()
    assert "Saved diagnostic snapshot" in res_json.stderr



def test_rk_preflight_empty_diagnostics_is_incomplete() -> None:
    result = _run_rk(
        "preflight", "--profile", str(DOG_PROFILE),
        "--skip-can", "--skip-ros2", "--skip-system", "--json",
    )
    report = json.loads(result.stdout)
    assert result.returncode == 3
    assert report["verdict"] == "INCOMPLETE"
    assert report["layers_run"] == []
    assert report["passed"] is False


def test_rk_preflight_mock_reports_rehearsal_not_enable_clearance(tmp_path: Path) -> None:
    result = _run_rk("preflight", "--mock", "--profile", str(DOG_PROFILE))
    assert result.returncode == 0
    assert "REHEARSAL" in result.stdout
    assert "SAFE TO ENABLE" not in result.stdout
    assert "NO MOTOR ENABLE AUTHORIZATION" in result.stdout

    snapshot = tmp_path / "rehearsal"
    result = _run_rk(
        "preflight", "--mock", "--profile", str(DOG_PROFILE), "--layers", "can",
        "--json", "--snapshot", str(snapshot),
    )
    assert result.returncode == 0
    report = json.loads(result.stdout)
    manifest = json.loads((snapshot / "manifest.json").read_text())
    for payload in (report, manifest):
        assert payload["mode"] == "mock"
        assert payload["coverage"] == "partial"
        assert payload["evidence_scope"] == "REHEARSAL"
        assert payload["motor_enable_authorized"] is False
        assert payload["layers_run"] == ["can"]


def test_rk_preflight_skip_removes_duplicate_layer_selections() -> None:
    result = _run_rk(
        "preflight", "--mock", "--profile", str(DOG_PROFILE),
        "--layers", "can,can", "--skip-can", "--json",
    )
    report = json.loads(result.stdout)
    assert result.returncode == 3
    assert report["layers_run"] == []
    assert report["evidence_scope"] == "INCOMPLETE"
    assert report["motor_enable_authorized"] is False
