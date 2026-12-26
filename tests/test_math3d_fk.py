"""Tests for 3D transforms, inertia analysis, and forward kinematics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from robokit.core.math3d import (
    analyze_inertia,
    axis_angle_to_matrix,
    compute_fk,
    inertia_matrix,
    matrix_to_pose,
    matrix_to_quat_xyzw,
    matrix_to_rpy,
    pose_to_matrix,
    quat_wxyz_to_matrix,
    rpy_to_matrix,
)
from robokit.core.profile import load_profile
from robokit.core.schema import Inertia, Pose, SymmetryPair
from robokit.parsers.urdf import load_urdf, parse_urdf_string

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_PROFILE = REPO_ROOT / "examples" / "wheel_legged_dog" / "robot_profile.yaml"


@pytest.mark.parametrize(
    "rpy",
    [
        (0.0, 0.0, 0.0),
        (0.3, -0.2, 0.7),
        (-1.1, 0.5, 2.2),
        (math.pi / 2, 0.0, -math.pi / 3),
        (0.1, -1.2, -2.5),
    ],
)
def test_rpy_matrix_roundtrip(rpy: tuple[float, float, float]) -> None:
    mat = rpy_to_matrix(rpy)
    assert np.allclose(mat.T @ mat, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(mat)), 1.0, abs_tol=1e-12)
    recovered = matrix_to_rpy(mat)
    assert np.allclose(rpy_to_matrix(recovered), mat, atol=1e-12)
    assert np.allclose(recovered, rpy, atol=1e-9)


def test_urdf_extrinsic_xyz_composition() -> None:
    """Verify URDF extrinsic XYZ equals Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = 0.4, -0.5, 0.9
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])

    expected = rz @ ry @ rx
    actual = rpy_to_matrix((roll, pitch, yaw))
    assert np.allclose(actual, expected, atol=1e-12)

    # Specifically verify yaw != 0 and roll != 0 order differs from Rx @ Ry @ Rz.
    wrong_order = rx @ ry @ rz
    assert not np.allclose(actual, wrong_order, atol=1e-3)


def test_quaternion_and_axis_angle_roundtrips() -> None:
    axes_angles = [
        ((1.0, 0.0, 0.0), 0.7),
        ((0.0, 1.0, 0.0), -1.1),
        ((0.0, 0.0, 1.0), 2.3),
        ((1.0, 2.0, -1.0), 1.45),
        ((0.0, 0.0, 1.0), math.pi),
    ]
    for axis, angle in axes_angles:
        r_aa = axis_angle_to_matrix(axis, angle)
        assert np.allclose(r_aa.T @ r_aa, np.eye(3), atol=1e-12)
        assert math.isclose(float(np.linalg.det(r_aa)), 1.0, abs_tol=1e-12)

        qx, qy, qz, qw = matrix_to_quat_xyzw(r_aa)
        assert math.isclose(qx * qx + qy * qy + qz * qz + qw * qw, 1.0, abs_tol=1e-12)
        r_from_q = quat_wxyz_to_matrix((qw, qx, qy, qz))
        assert np.allclose(r_from_q, r_aa, atol=1e-12)

    # Known 90-deg rotation around X: q_wxyz = (cos(45°), sin(45°), 0, 0)
    s = math.sqrt(0.5)
    rx90 = quat_wxyz_to_matrix((s, s, 0.0, 0.0))
    assert np.allclose(rx90, rpy_to_matrix((math.pi / 2, 0.0, 0.0)), atol=1e-12)
    assert np.allclose(matrix_to_quat_xyzw(rx90), (s, 0.0, 0.0, s), atol=1e-12)

    # Branch coverage for matrix_to_quat_xyzw when trace <= 0 (180-deg rotations)
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        r180 = axis_angle_to_matrix(axis, math.pi)
        qx, qy, qz, qw = matrix_to_quat_xyzw(r180)
        assert np.allclose(quat_wxyz_to_matrix((qw, qx, qy, qz)), r180, atol=1e-12)

    # Zero-norm fallbacks
    assert np.allclose(quat_wxyz_to_matrix((0.0, 0.0, 0.0, 0.0)), np.eye(3))
    assert np.allclose(axis_angle_to_matrix((0.0, 0.0, 0.0), 1.0), np.eye(3))
    assert np.allclose(axis_angle_to_matrix((1.0, 0.0, 0.0), 0.0), np.eye(3))


def test_pose_matrix_roundtrip_and_gimbal_lock() -> None:
    pose = Pose(xyz=(1.2, -0.4, 0.35), rpy=(0.25, -0.35, 1.1))
    t = pose_to_matrix(pose)
    recovered = matrix_to_pose(t)
    assert np.allclose(recovered.xyz, pose.xyz, atol=1e-12)
    assert np.allclose(recovered.rpy, pose.rpy, atol=1e-9)

    # Gimbal lock at pitch = +pi/2
    r_gl = rpy_to_matrix((0.2, math.pi / 2, -0.3))
    rpy_gl = matrix_to_rpy(r_gl)
    assert np.allclose(rpy_to_matrix(rpy_gl), r_gl, atol=1e-9)


def test_analyze_inertia_cases() -> None:
    # Valid physical box inertia
    good = Inertia(ixx=0.2, iyy=0.3, izz=0.4, ixy=0.01, ixz=-0.005, iyz=0.02)
    mat = inertia_matrix(good)
    assert np.allclose(mat, mat.T)
    res_good = analyze_inertia(good)
    assert res_good["is_symmetric"] is True
    assert res_good["is_positive_definite"] is True
    assert res_good["satisfies_triangle_inequality"] is True
    assert len(res_good["eigenvalues"]) == 3
    assert all(ev > 0.0 for ev in res_good["eigenvalues"])

    # Indefinite / zero diagonal
    indef = Inertia(ixx=0.1, iyy=0.1, izz=0.1, ixy=0.5)
    res_indef = analyze_inertia(indef)
    assert res_indef["is_positive_definite"] is False
    assert res_indef["satisfies_triangle_inequality"] is False

    # Negative eigenvalue
    neg = Inertia(ixx=-0.1, iyy=0.2, izz=0.3)
    res_neg = analyze_inertia(neg)
    assert res_neg["is_positive_definite"] is False
    assert min(res_neg["eigenvalues"]) < 0.0

    # Positive definite but violates triangle inequality: I1 + I2 <= I3
    tri = Inertia(ixx=0.1, iyy=0.1, izz=0.25)
    res_tri = analyze_inertia(tri)
    assert res_tri["is_positive_definite"] is True
    assert res_tri["satisfies_triangle_inequality"] is False

    # Exact boundary I1 + I2 == I3 fails strict inequality (use exact binary floats)
    tri_eq = Inertia(ixx=0.25, iyy=0.25, izz=0.5)
    res_tri_eq = analyze_inertia(tri_eq)
    assert res_tri_eq["is_positive_definite"] is True
    assert res_tri_eq["satisfies_triangle_inequality"] is False

    # Non-finite values
    nan_inertia = Inertia(ixx=float("nan"), iyy=0.2, izz=0.3)
    res_nan = analyze_inertia(nan_inertia)
    assert res_nan["is_symmetric"] is False
    assert res_nan["is_positive_definite"] is False
    assert res_nan["satisfies_triangle_inequality"] is False


def test_fk_planar_two_link_arm_and_com_projection() -> None:
    urdf = """
    <robot name="planar_2link">
      <link name="base_link">
        <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
      </link>
      <link name="link1">
        <inertial>
          <origin xyz="0.5 0 0"/>
          <mass value="2.0"/>
          <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
        </inertial>
      </link>
      <link name="link2">
        <inertial>
          <origin xyz="0.25 0 0"/>
          <mass value="1.0"/>
          <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>
        </inertial>
      </link>
      <link name="tool"/>
      <joint name="j1" type="revolute">
        <parent link="base_link"/><child link="link1"/>
        <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="10" velocity="2"/>
      </joint>
      <joint name="j2" type="revolute">
        <parent link="link1"/><child link="link2"/>
        <origin xyz="1.0 0 0"/><axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="10" velocity="2"/>
      </joint>
      <joint name="tool_fixed" type="fixed">
        <parent link="link2"/><child link="tool"/>
        <origin xyz="0.5 0 0"/>
      </joint>
    </robot>
    """
    model = parse_urdf_string(urdf)
    q1 = math.pi / 4
    q2 = -math.pi / 2
    snap = compute_fk(model, {"j1": q1, "j2": q2})

    x_ee = math.cos(q1) * 1.0 + math.cos(q1 + q2) * 0.5
    y_ee = math.sin(q1) * 1.0 + math.sin(q1 + q2) * 0.5
    assert np.allclose(snap.links["tool"].xyz, (x_ee, y_ee, 0.2), atol=1e-12)
    assert math.isclose(snap.links["tool"].rpy[2], q1 + q2, abs_tol=1e-12)
    assert math.isclose(snap.links["tool"].rpy_deg[2], math.degrees(q1 + q2), abs_tol=1e-9)

    # Hand-calculated CoM
    m_total = 1.0 + 2.0 + 1.0
    com1_x, com1_y = 0.5 * math.cos(q1), 0.5 * math.sin(q1)
    com2_x = math.cos(q1) * 1.0 + 0.25 * math.cos(q1 + q2)
    com2_y = math.sin(q1) * 1.0 + 0.25 * math.sin(q1 + q2)
    expected_com = (
        (2.0 * com1_x + 1.0 * com2_x) / m_total,
        (2.0 * com1_y + 1.0 * com2_y) / m_total,
        (1.0 * 0.0 + 2.0 * 0.2 + 1.0 * 0.2) / m_total,
    )
    assert math.isclose(snap.total_mass, m_total, abs_tol=1e-12)
    assert np.allclose(snap.com, expected_com, atol=1e-12)
    assert np.allclose(
        snap.com_ground_projection,
        (expected_com[0], expected_com[1], snap.ground_z),
        atol=1e-12,
    )


def test_fk_prismatic_and_mimic_joint() -> None:
    urdf = """
    <robot name="mimic_prismatic">
      <link name="base_link"/>
      <link name="slider"/>
      <link name="follower"/>
      <joint name="j_slide" type="prismatic">
        <parent link="base_link"/><child link="slider"/>
        <origin xyz="0 0 0"/><axis xyz="0 1 0"/>
        <limit lower="-1" upper="1" effort="5" velocity="1"/>
      </joint>
      <joint name="j_mimic" type="prismatic">
        <parent link="slider"/><child link="follower"/>
        <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" effort="5" velocity="1"/>
        <mimic joint="j_slide" multiplier="2.0" offset="0.1"/>
      </joint>
    </robot>
    """
    model = parse_urdf_string(urdf)
    snap = compute_fk(model, {"j_slide": 0.25})
    assert np.allclose(snap.links["slider"].xyz, (0.0, 0.25, 0.0), atol=1e-12)
    assert np.allclose(snap.links["follower"].xyz, (0.0, 0.25, 0.6), atol=1e-12)
    assert math.isclose(snap.joint_positions["j_mimic"], 0.6, abs_tol=1e-12)


def test_wheel_legged_dog_fk_and_symmetry_delta() -> None:
    profile = load_profile(DOG_PROFILE)
    assert profile.urdf is not None
    model = load_urdf(Path(profile.urdf), pkg_paths=profile.package_paths)

    stand_pose = profile.poses["stand"]
    snap_sym = compute_fk(model, stand_pose, symmetry_pairs=profile.symmetry_pairs)
    assert snap_sym.total_mass > 0.0
    assert snap_sym.ground_z < snap_sym.links["base_link"].xyz[2]
    assert np.allclose(
        snap_sym.com_ground_projection,
        (snap_sym.com[0], snap_sym.com[1], snap_sym.ground_z),
        atol=1e-12,
    )
    assert len(snap_sym.symmetry_deltas) > 0
    for delta in snap_sym.symmetry_deltas:
        assert delta.norm < 1e-6, f"Expected symmetric stand pose for {delta.left}/{delta.right}, got {delta}"

    # Verify one leg kinematics directly from joint origins and rotations.
    fl_hip_j = model.joints["FL_hip_joint"]
    fl_thigh_j = model.joints["FL_thigh_joint"]
    fl_calf_j = model.joints["FL_calf_joint"]
    fl_wheel_j = model.joints["FL_wheel_joint"]
    expected_t = np.eye(4)
    for j in (fl_hip_j, fl_thigh_j, fl_calf_j, fl_wheel_j):
        q = stand_pose.get(j.name, 0.0)
        tm = np.eye(4)
        tm[:3, :3] = axis_angle_to_matrix(j.axis, q)
        expected_t = expected_t @ pose_to_matrix(j.origin) @ tm
    assert np.allclose(snap_sym.links[fl_wheel_j.child].xyz, expected_t[:3, 3], atol=1e-9)

    # Perturb only one leg joint and verify L/R symmetry delta becomes nonzero.
    perturbed = dict(stand_pose)
    perturbed["FL_thigh_joint"] = stand_pose["FL_thigh_joint"] + 0.35
    snap_pert = compute_fk(model, perturbed, symmetry_pairs=profile.symmetry_pairs)
    wheel_deltas = [
        d for d in snap_pert.symmetry_deltas if "FL" in d.left and ("calf" in d.left or "wheel" in d.left)
    ]
    assert wheel_deltas, "Expected FL/FR calf or wheel symmetry pairs"
    assert any(d.norm > 0.01 for d in wheel_deltas)

    # Also test explicit mirror_axis='x' on a synthetic pair.
    sym_model = parse_urdf_string(
        """
        <robot name="xmirror">
          <link name="base_link"/>
          <link name="front"/>
          <link name="back"/>
          <joint name="j1" type="fixed"><parent link="base_link"/><child link="front"/><origin xyz="0.3 0.1 0.0"/></joint>
          <joint name="j2" type="fixed"><parent link="base_link"/><child link="back"/><origin xyz="-0.3 0.1 0.0"/></joint>
        </robot>
        """
    )
    snap_x = compute_fk(sym_model, symmetry_pairs=[SymmetryPair(left="front", right="back", mirror_axis="x")])
    assert snap_x.symmetry_deltas[0].norm < 1e-12
