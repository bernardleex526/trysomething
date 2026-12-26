"""Tests for URDF, xacro, MJCF, RL config, CAN mapping, URI resolution, and RobotProfile parsers."""

from __future__ import annotations

import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

from robokit.core.math3d import quat_wxyz_to_matrix, rpy_to_matrix
from robokit.core.profile import init_profile_from_model, load_profile, save_profile
from robokit.core.resources import expand_xacro, resolve_uri
from robokit.parsers.configs import load_can_mapping, load_rl_config
from robokit.parsers.mjcf import load_mjcf
from robokit.parsers.urdf import load_urdf, parse_urdf_string

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_DIR = REPO_ROOT / "examples" / "wheel_legged_dog"
DOG_PROFILE = DOG_DIR / "robot_profile.yaml"


def test_urdf_parsing_full_features(tmp_path: Path) -> None:
    mesh_file = tmp_path / "pkg_a" / "meshes" / "body.stl"
    mesh_file.parent.mkdir(parents=True)
    mesh_file.write_bytes(b"solid test\nendsolid test\n")
    (tmp_path / "pkg_a" / "package.xml").write_text(
        "<package format='3'><name>pkg_a</name></package>\n",
        encoding="utf-8",
    )

    urdf_dir = tmp_path / "pkg_a" / "urdf"
    urdf_dir.mkdir(parents=True)
    urdf_path = urdf_dir / "robot.urdf"
    urdf_path.write_text(
        """
        <robot name="demo_bot">
          <material name="slate"><color rgba="0.2 0.3 0.4 1.0"/></material>
          <link name="base_link">
            <inertial>
              <origin xyz="0.01 0 0.02" rpy="0 0 0"/>
              <mass value="2.5"/>
              <inertia ixx="0.05" ixy="0.0" ixz="0.0" iyy="0.06" iyz="0.0" izz="0.07"/>
            </inertial>
            <visual name="base_vis">
              <geometry><mesh filename="package://pkg_a/meshes/body.stl" scale="0.5 0.5 0.5"/></geometry>
              <material name="slate"/>
            </visual>
            <collision name="base_col">
              <geometry><box size="0.4 0.2 0.1"/></geometry>
            </collision>
          </link>
          <link name="arm_link">
            <inertial>
              <mass value="0.5"/>
              <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
            </inertial>
            <visual>
              <geometry><cylinder radius="0.03" length="0.2"/></geometry>
              <material name="inline_red"><color rgba="1 0 0 0.8"/></material>
            </visual>
            <collision>
              <geometry><sphere radius="0.04"/></geometry>
            </collision>
          </link>
          <link name="mimic_link"/>
          <joint name="arm_joint" type="revolute">
            <parent link="base_link"/><child link="arm_link"/>
            <origin xyz="0.1 0 0.05" rpy="0 0.2 0"/>
            <axis xyz="0 1 0"/>
            <limit lower="-1.5" upper="1.5" effort="20.0" velocity="5.0"/>
            <dynamics damping="0.1" friction="0.05"/>
          </joint>
          <joint name="mimic_joint" type="revolute">
            <parent link="arm_link"/><child link="mimic_link"/>
            <axis xyz="0 1 0"/>
            <limit lower="-3.0" upper="3.0" effort="5.0" velocity="5.0"/>
            <mimic joint="arm_joint" multiplier="2.0" offset="-0.1"/>
          </joint>
          <joint name="unused_fixed" type="fixed">
            <parent link="base_link"/><child link="base_link"/>
          </joint>
        </robot>
        """,
        encoding="utf-8",
    )

    model = load_urdf(urdf_path)
    assert model.name == "demo_bot"
    assert model.source_format == "urdf"
    assert model.joint_order == ["arm_joint", "mimic_joint"]
    assert "unused_fixed" in model.all_joint_order

    base = model.links["base_link"]
    assert base.inertial is not None and math.isclose(base.inertial.mass, 2.5)
    assert base.visuals[0].material_name == "slate"
    assert base.visuals[0].material_rgba == (0.2, 0.3, 0.4, 1.0)
    assert base.visuals[0].geometry.resolved_path == str(mesh_file.resolve())
    assert base.visuals[0].geometry.scale == (0.5, 0.5, 0.5)
    assert base.collisions[0].geometry.kind == "box"
    assert base.collisions[0].geometry.size == [0.4, 0.2, 0.1]

    arm = model.links["arm_link"]
    assert arm.visuals[0].material_rgba == (1.0, 0.0, 0.0, 0.8)
    assert arm.visuals[0].geometry.kind == "cylinder"
    assert arm.collisions[0].geometry.kind == "sphere"

    aj = model.joints["arm_joint"]
    assert aj.limit is not None
    assert (aj.limit.lower, aj.limit.upper, aj.limit.effort, aj.limit.velocity) == (-1.5, 1.5, 20.0, 5.0)
    assert aj.dynamics is not None
    assert (aj.dynamics.damping, aj.dynamics.friction) == (0.1, 0.05)

    mj = model.joints["mimic_joint"]
    assert mj.mimic_joint == "arm_joint"
    assert mj.mimic_multiplier == 2.0
    assert mj.mimic_offset == -0.1


def test_package_uri_resolution_cascade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Explicit pkg_paths wins over everything else
    explicit_dir = tmp_path / "explicit_pkg"
    explicit_mesh = explicit_dir / "meshes" / "part.stl"
    explicit_mesh.parent.mkdir(parents=True)
    explicit_mesh.write_text("explicit")

    # 2. AMENT_PREFIX_PATH layout: <prefix>/share/<pkg>/meshes/part.stl
    ament_root = tmp_path / "ament_ws"
    ament_mesh = ament_root / "share" / "my_pkg" / "meshes" / "part.stl"
    ament_mesh.parent.mkdir(parents=True)
    ament_mesh.write_text("ament")

    # 3. Upward package.xml scan
    scan_pkg = tmp_path / "scan_root" / "my_pkg"
    scan_mesh = scan_pkg / "meshes" / "part.stl"
    scan_mesh.parent.mkdir(parents=True)
    scan_mesh.write_text("scan")
    (scan_pkg / "package.xml").write_text("<package><name>my_pkg</name></package>")
    nested_urdf_dir = scan_pkg / "urdf" / "sub"
    nested_urdf_dir.mkdir(parents=True)

    monkeypatch.setenv("AMENT_PREFIX_PATH", str(ament_root))
    monkeypatch.delenv("ROS_PACKAGE_PATH", raising=False)

    # Priority 1: explicit pkg_paths
    res1 = resolve_uri("package://my_pkg/meshes/part.stl", base_dir=nested_urdf_dir, pkg_paths={"my_pkg": str(explicit_dir)})
    assert res1 == explicit_mesh.resolve()

    # Priority 2: AMENT_PREFIX_PATH
    res2 = resolve_uri("package://my_pkg/meshes/part.stl", base_dir=nested_urdf_dir)
    assert res2 == ament_mesh.resolve()

    # Priority 3: upward package.xml scan when AMENT_PREFIX_PATH is cleared
    monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
    res3 = resolve_uri("package://my_pkg/meshes/part.stl", base_dir=nested_urdf_dir)
    assert res3 == scan_mesh.resolve()

    # file:// and missing path
    assert resolve_uri(f"file://{explicit_mesh}") == explicit_mesh.resolve()
    assert resolve_uri("package://nonexistent_pkg/meshes/nope.stl", base_dir=nested_urdf_dir) is None


def test_xacro_behavior(tmp_path: Path) -> None:
    xacro_file = tmp_path / "bot.urdf.xacro"
    xacro_file.write_text(
        """<?xml version="1.0"?>
        <robot name="xbot" xmlns:xacro="http://www.ros.org/wiki/xacro">
          <xacro:property name="mass" value="1.25"/>
          <link name="base_link">
            <inertial>
              <mass value="${mass}"/>
              <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
            </inertial>
          </link>
        </robot>
        """,
        encoding="utf-8",
    )

    try:
        xml = expand_xacro(xacro_file)
    except RuntimeError as exc:
        msg = str(exc).lower()
        assert "xacro" in msg
        assert "install" in msg
    else:
        model = parse_urdf_string(xml, base_dir=tmp_path, source_format="xacro")
        assert model.links["base_link"].inertial is not None
        assert math.isclose(model.links["base_link"].inertial.mass, 1.25)

    # Also verify clear RuntimeError with install hint when neither module nor CLI is available.
    with (
        mock.patch.dict("sys.modules", {"xacro": None}),
        mock.patch("robokit.core.resources.shutil.which", return_value=None),
    ):
        with pytest.raises(RuntimeError, match=r"(?i)install.*xacro|xacro.*install"):
            expand_xacro(xacro_file)


def test_mjcf_angle_default_degree_vs_radian_quat_defaults_actuator_include(tmp_path: Path) -> None:
    inc_file = tmp_path / "defaults.xml"
    inc_file.write_text(
        """
        <mujocoinclude>
          <default>
            <joint damping="0.25" frictionloss="0.05"/>
            <default class="leg">
              <joint range="-90 45" limited="true"/>
              <geom type="capsule" size="0.03 0.15" rgba="0.3 0.6 0.9 1.0"/>
            </default>
          </default>
        </mujocoinclude>
        """,
        encoding="utf-8",
    )

    s = math.sqrt(0.5)
    mjcf_deg = tmp_path / "robot_deg.xml"
    mjcf_deg.write_text(
        f"""
        <mujoco model="deg_bot">
          <include file="defaults.xml"/>
          <worldbody>
            <body name="base_link" pos="0 0 0.5" quat="{s} {s} 0 0">
              <freejoint/>
              <inertial pos="0 0 0" mass="3.0" fullinertia="0.1 0.2 0.3 0.01 0.0 0.0"/>
              <geom type="box" size="0.2 0.1 0.05"/>
              <body name="thigh" pos="0.1 0.2 0" childclass="leg">
                <joint name="hip" type="hinge" axis="0 1 0"/>
                <geom/>
                <body name="wheel" pos="0 0 -0.3">
                  <joint name="wheel_j" type="hinge" axis="0 1 0" limited="false"/>
                  <geom type="cylinder" size="0.08 0.02"/>
                </body>
              </body>
            </body>
          </worldbody>
          <actuator>
            <position name="hip_act" joint="hip" kp="40" kv="1.5" ctrlrange="-1.5 1.5" forcerange="-25 25"/>
            <velocity name="wheel_act" joint="wheel_j" kv="0.8" forcerange="-10 10"/>
          </actuator>
        </mujoco>
        """,
        encoding="utf-8",
    )

    m_deg = load_mjcf(mjcf_deg)
    assert m_deg.name == "deg_bot"
    assert m_deg.source_format == "mjcf"
    assert m_deg.joint_order == ["hip", "wheel_j"]

    # Default angle unit is degrees -> range="-90 45" becomes [-pi/2, pi/4]
    hip = m_deg.joints["hip"]
    assert hip.joint_type == "revolute"
    assert hip.limit is not None
    assert math.isclose(hip.limit.lower or 0.0, -math.pi / 2, abs_tol=1e-9)
    assert math.isclose(hip.limit.upper or 0.0, math.pi / 4, abs_tol=1e-9)
    assert math.isclose(hip.limit.effort or 0.0, 25.0, abs_tol=1e-9)
    assert hip.dynamics is not None
    assert math.isclose(hip.dynamics.damping or 0.0, 0.25, abs_tol=1e-9)
    assert math.isclose(hip.dynamics.friction or 0.0, 0.05, abs_tol=1e-9)

    # Box size in MJCF is half-extents -> full extents in canonical model
    assert m_deg.links["base_link"].visuals[0].geometry.size == [0.4, 0.2, 0.1]
    assert m_deg.links["thigh"].visuals[0].geometry.kind == "capsule"
    assert math.isclose(m_deg.links["thigh"].visuals[0].geometry.length or 0.0, 0.3, abs_tol=1e-9)

    wheel = m_deg.joints["wheel_j"]
    assert wheel.joint_type == "continuous"
    assert m_deg.actuators["hip_act"]["kp"] == 40.0
    assert m_deg.actuators["hip_act"]["kd"] == 1.5
    assert m_deg.actuators["hip_act"]["ctrlrange"] == (-1.5, 1.5)
    assert m_deg.actuators["hip_act"]["forcerange"] == (-25.0, 25.0)
    assert m_deg.actuators["wheel_act"]["kp"] == 0.0
    assert m_deg.actuators["wheel_act"]["kd"] == 0.8

    # Verify wxyz quaternion was decoded scalar-first (90 deg about X)
    mjcf_quat = tmp_path / "quat_bot.xml"
    mjcf_quat.write_text(
        f"""
        <mujoco model="quat_bot">
          <compiler angle="radian"/>
          <worldbody>
            <body name="base_link">
              <body name="child" pos="0 0 0" quat="{s} {s} 0 0">
                <joint name="j1" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
        encoding="utf-8",
    )
    m_rad = load_mjcf(mjcf_quat)
    j1 = m_rad.joints["j1"]
    assert j1.limit is not None
    assert math.isclose(j1.limit.lower or 0.0, -1.2, abs_tol=1e-9)
    assert math.isclose(j1.limit.upper or 0.0, 1.2, abs_tol=1e-9)
    assert np.allclose(
        rpy_to_matrix(j1.origin.rpy),
        quat_wxyz_to_matrix((s, s, 0.0, 0.0)),
        atol=1e-9,
    )


def test_rl_config_adaptive_schemas_and_field_map(tmp_path: Path) -> None:
    # Canonical schema
    canon_path = tmp_path / "canon.yaml"
    canon_path.write_text(
        yaml.safe_dump(
            {
                "joint_order": ["FL_hip", "FR_hip", "FL_wheel"],
                "default_joint_pos": {"FL_hip": 0.1, "FR_hip": -0.1, "FL_wheel": 0.0},
                "kp": {".*_hip": 35.0, "FL_wheel": 0.0},
                "kd": [1.5, 1.5, 0.5],
                "action_scale": 0.25,
                "dt": 0.005,
                "decimation": 4,
            }
        ),
        encoding="utf-8",
    )
    c = load_rl_config(canon_path)
    assert c.joint_order == ["FL_hip", "FR_hip", "FL_wheel"]
    assert c.kp == {"FL_hip": 35.0, "FR_hip": 35.0, "FL_wheel": 0.0}
    assert c.kd == {"FL_hip": 1.5, "FR_hip": 1.5, "FL_wheel": 0.5}
    assert c.action_scale == {"FL_hip": 0.25, "FR_hip": 0.25, "FL_wheel": 0.25}
    assert c.dt == 0.005 and c.decimation == 4

    # Isaac Lab regex dict + exact override
    isaac_path = tmp_path / "isaac.yaml"
    isaac_path.write_text(
        yaml.safe_dump(
            {
                "joint_names": ["FL_hip_joint", "FR_hip_joint", "FL_thigh_joint"],
                "default_joint_pos": {".*_hip_.*": 0.05, "FR_hip_joint": -0.05, ".*_thigh_.*": 0.8},
                "stiffness": {".*_hip_.*": 40.0, ".*_thigh_.*": 45.0},
                "damping": {".*": 2.0},
                "effort_limit": {".*": 30.0},
                "sim": {"dt": 0.002},
                "control": {"decimation": 10},
            }
        ),
        encoding="utf-8",
    )
    il = load_rl_config(isaac_path)
    assert il.default_joint_pos == {"FL_hip_joint": 0.05, "FR_hip_joint": -0.05, "FL_thigh_joint": 0.8}
    assert il.kp == {"FL_hip_joint": 40.0, "FR_hip_joint": 40.0, "FL_thigh_joint": 45.0}
    assert il.kd == {"FL_hip_joint": 2.0, "FR_hip_joint": 2.0, "FL_thigh_joint": 2.0}
    assert il.torque_limits == {"FL_hip_joint": 30.0, "FR_hip_joint": 30.0, "FL_thigh_joint": 30.0}
    assert il.dt == 0.002 and il.decimation == 10

    # legged_gym aliases
    lg_path = tmp_path / "legged_gym.yaml"
    lg_path.write_text(
        yaml.safe_dump(
            {
                "dof_names": ["j1", "j2"],
                "init_state": {"default_joint_angles": {"j1": 0.2, "j2": -0.4}},
                "control": {"stiffness": {"j1": 20, "j2": 25}, "damping": {"j1": 1.0, "j2": 1.2}, "action_scale": 0.5, "decimation": 4},
            }
        ),
        encoding="utf-8",
    )
    lg = load_rl_config(lg_path)
    assert lg.framework_hint == "legged_gym"
    assert lg.default_joint_pos == {"j1": 0.2, "j2": -0.4}
    assert lg.kp == {"j1": 20.0, "j2": 25.0}
    assert lg.kd == {"j1": 1.0, "j2": 1.2}
    assert lg.action_scale == {"j1": 0.5, "j2": 0.5}

    # Custom rl_field_map override
    custom_path = tmp_path / "custom.yaml"
    custom_path.write_text(
        yaml.safe_dump(
            {
                "my_cfg": {"joints": ["a", "b"], "gains_p": [12.0, 15.0]},
            }
        ),
        encoding="utf-8",
    )
    custom = load_rl_config(
        custom_path,
        field_map={"joint_order": "my_cfg.joints", "kp": "my_cfg.gains_p"},
    )
    assert custom.joint_order == ["a", "b"]
    assert custom.kp == {"a": 12.0, "b": 15.0}


def test_can_mapping_standalone_and_embedded(tmp_path: Path) -> None:
    standalone = DOG_DIR / "configs" / "can_mapping.yaml"
    buses_s, motors_s = load_can_mapping(standalone)
    assert len(buses_s) >= 2
    assert len(motors_s) == 16

    # Embedded inline inside a robot_profile.yaml
    embedded_profile = tmp_path / "robot_profile.yaml"
    embedded_profile.write_text(
        yaml.safe_dump(
            {
                "name": "embedded_bot",
                "can_buses": [b.model_dump(mode="json") for b in buses_s],
                "motors": [m.model_dump(mode="json") for m in motors_s],
            }
        ),
        encoding="utf-8",
    )
    buses_e, motors_e = load_can_mapping(embedded_profile)
    assert buses_e == buses_s
    assert motors_e == motors_s

    # Referenced via can_mapping in DOG_PROFILE and loaded via load_profile
    prof = load_profile(DOG_PROFILE)
    assert prof.can_buses == buses_s
    assert prof.motors == motors_s


def test_profile_init_save_load_roundtrip(tmp_path: Path) -> None:
    urdf_path = DOG_DIR / "urdf" / "wheel_legged_dog.urdf"
    model = load_urdf(urdf_path)
    profile = init_profile_from_model(model, urdf_rel_path=str(urdf_path))
    assert profile.morphology == "wheel_legged"
    assert len(profile.wheel_joints) == 4
    assert len(profile.symmetry_pairs) > 0
    assert "zero" in profile.poses

    out = tmp_path / "roundtrip_profile.yaml"
    save_profile(profile, out)
    loaded = load_profile(out)
    assert loaded.name == profile.name
    assert loaded.morphology == profile.morphology
    assert loaded.wheel_joints == profile.wheel_joints
    assert loaded.joint_order == profile.joint_order
    assert loaded.symmetry_pairs == profile.symmetry_pairs
    assert loaded.poses == profile.poses
