"""Tests for code and configuration exporters (cpp, python, isaac, mujoco, yaml)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from robokit.checks.sim2real import run_sim2real_audit
from robokit.core.profile import load_profile
from robokit.exporters.codegen import (
    export_cpp_header,
    export_isaac_lab_snippet,
    export_mujoco_snippet,
    export_python_snippet,
    export_yaml_pose,
)
from robokit.parsers.configs import load_rl_config
from robokit.parsers.mjcf import load_mjcf
from robokit.parsers.urdf import load_urdf

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_DIR = REPO_ROOT / "examples" / "wheel_legged_dog"
DOG_PROFILE = DOG_DIR / "robot_profile.yaml"


def _load_dog_reordered():
    profile = load_profile(DOG_PROFILE)
    urdf = load_urdf(Path(profile.urdf), pkg_paths=profile.package_paths)
    mjcf = load_mjcf(Path(profile.mjcf))
    rl = load_rl_config(DOG_DIR / "configs" / "rl_policy_reordered.yaml")
    report = run_sim2real_audit(urdf=urdf, mjcf=mjcf, rl_config=rl, profile=profile)
    pose = dict(profile.poses["stand"])
    pose["FL_thigh_joint"] = 0.777777
    return profile, urdf, rl, report, pose


def test_export_cpp_header() -> None:
    profile, urdf, rl, report, pose = _load_dog_reordered()
    code = export_cpp_header(profile.name, report, urdf, pose=pose, rl_config=rl, motors=profile.motors)
    assert "#pragma once" in code
    assert f"kNumJoints = {len(urdf.joint_order)}" in code
    for j in urdf.joint_order:
        assert f'"{j}"' in code
    assert "0.777777f" in code
    expected_map = ", ".join(str(i) for i in report.index_maps["urdf_to_rl"])
    assert expected_map in code
    assert "kMap_urdf_to_rl" in code
    assert "kCanMotorIds" in code


def test_export_python_snippet_executes_and_remaps() -> None:
    profile, urdf, rl, report, pose = _load_dog_reordered()
    code = export_python_snippet(profile.name, report, urdf, pose=pose, rl_config=rl, motors=profile.motors)
    ns: dict = {}
    exec(compile(code, "<export_python>", "exec"), ns)
    assert ns["JOINT_NAMES"] == urdf.joint_order
    assert abs(ns["DEFAULT_JOINT_POS"]["FL_thigh_joint"] - 0.777777) < 1e-6
    assert ns["INDEX_MAPS"]["urdf_to_rl"] == report.index_maps["urdf_to_rl"]
    assert ns["remap"](urdf.joint_order, "urdf_to_rl") == rl.joint_order
    assert len(ns["CAN_MOTORS"]) == len(profile.motors)


def test_export_isaac_lab_snippet() -> None:
    profile, urdf, rl, report, pose = _load_dog_reordered()
    code = export_isaac_lab_snippet(profile.name, report, urdf, pose=pose, rl_config=rl, motors=profile.motors)
    compile(code, "<export_isaac>", "exec")
    assert "ArticulationCfg" in code
    assert "ImplicitActuatorCfg" in code
    assert "0.777777" in code
    for j in urdf.joint_order:
        assert repr(j) in code
    assert repr(report.index_maps["urdf_to_rl"]) in code


def test_export_mujoco_snippet() -> None:
    profile, urdf, rl, report, pose = _load_dog_reordered()
    code = export_mujoco_snippet(profile.name, report, urdf, pose=pose, rl_config=rl, motors=profile.motors)
    root = ET.fromstring(code)
    assert root.tag == "mujoco"
    key = root.find("./keyframe/key")
    assert key is not None
    assert "0.777777" in key.attrib["qpos"]
    assert f"{report.index_maps['urdf_to_rl']}" in code
    acts = root.findall("./actuator/*")
    assert len(acts) == len(urdf.joint_order)
    assert [a.attrib["joint"] for a in acts] == urdf.joint_order


def test_export_yaml_pose() -> None:
    _, _, _, _, pose = _load_dog_reordered()
    out = export_yaml_pose("stand", pose)
    parsed = yaml.safe_load(out)
    assert "stand" in parsed
    assert parsed["stand"]["FL_thigh_joint"] == 0.777777
    assert list(parsed["stand"].keys()) == list(pose.keys())
