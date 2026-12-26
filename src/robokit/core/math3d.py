"""3D transforms, inertia tensor analysis, and forward kinematics."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from robokit.core.schema import (
    Inertia,
    JointModel,
    KinematicsSnapshot,
    LinkFkState,
    Pose,
    RobotModel,
    SymmetryDelta,
    SymmetryPair,
)


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Convert URDF extrinsic XYZ / intrinsic ZYX (roll, pitch, yaw) radians to a 3x3 rotation matrix."""
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    """Extract URDF extrinsic XYZ / intrinsic ZYX (roll, pitch, yaw) radians from a 3x3 rotation matrix."""
    mat = np.asarray(R, dtype=np.float64)
    sy = math.sqrt(float(mat[0, 0] * mat[0, 0] + mat[1, 0] * mat[1, 0]))
    if sy >= 1e-9:
        roll = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
        pitch = math.atan2(float(-mat[2, 0]), sy)
        yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    else:
        roll = math.atan2(float(-mat[1, 2]), float(mat[1, 1]))
        pitch = math.atan2(float(-mat[2, 0]), sy)
        yaw = 0.0
    return (roll, pitch, yaw)


def matrix_to_quat_xyzw(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a normalized quaternion (x, y, z, w)."""
    m = np.asarray(R, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = float(m[2, 1] - m[1, 2]) / s
        y = float(m[0, 2] - m[2, 0]) / s
        z = float(m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + float(m[0, 0] - m[1, 1] - m[2, 2]))) * 2.0
        w = float(m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = float(m[0, 1] + m[1, 0]) / s
        z = float(m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + float(m[1, 1] - m[0, 0] - m[2, 2]))) * 2.0
        w = float(m[0, 2] - m[2, 0]) / s
        x = float(m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = float(m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + float(m[2, 2] - m[0, 0] - m[1, 1]))) * 2.0
        w = float(m[1, 0] - m[0, 1]) / s
        x = float(m[0, 2] + m[2, 0]) / s
        y = float(m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / norm, y / norm, z / norm, w / norm)


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Convert a scalar-first quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w /= norm
    x /= norm
    y /= norm
    z /= norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def axis_angle_to_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """Convert a rotation axis and angle (radians) to a 3x3 rotation matrix via Rodrigues' formula."""
    ang = float(angle)
    ax = np.asarray([float(axis[0]), float(axis[1]), float(axis[2])], dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(ang) < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z = ax / norm
    c = math.cos(ang)
    s = math.sin(ang)
    omc = 1.0 - c
    return np.array(
        [
            [c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s],
            [y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s],
            [z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(pose: Pose) -> np.ndarray:
    """Convert a Pose to a 4x4 homogeneous transform matrix."""
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rpy_to_matrix(pose.rpy)
    t[:3, 3] = np.asarray(pose.xyz, dtype=np.float64)
    return t


def matrix_to_pose(T: np.ndarray) -> Pose:
    """Convert a 4x4 homogeneous transform matrix to a Pose."""
    mat = np.asarray(T, dtype=np.float64)
    xyz = (float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]))
    rpy = matrix_to_rpy(mat[:3, :3])
    return Pose(xyz=xyz, rpy=rpy)


def inertia_matrix(inertia: Inertia) -> np.ndarray:
    """Return the symmetric 3x3 inertia matrix for an Inertia object."""
    return np.array(
        [
            [inertia.ixx, inertia.ixy, inertia.ixz],
            [inertia.ixy, inertia.iyy, inertia.iyz],
            [inertia.ixz, inertia.iyz, inertia.izz],
        ],
        dtype=np.float64,
    )


def analyze_inertia(inertia: Inertia) -> dict[str, Any]:
    """Analyze symmetry, positive definiteness, and principal triangle inequality of an inertia tensor."""
    mat = inertia_matrix(inertia)
    finite = bool(np.all(np.isfinite(mat)))
    is_symmetric = bool(finite and np.allclose(mat, mat.T, atol=1e-12))
    if not finite:
        return {
            "eigenvalues": [],
            "is_symmetric": False,
            "is_positive_definite": False,
            "satisfies_triangle_inequality": False,
        }
    eigvals = np.linalg.eigvalsh(mat)
    l0, l1, l2 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
    is_positive_definite = l0 > 0.0
    satisfies_triangle = is_positive_definite and ((l0 + l1) > l2)
    return {
        "eigenvalues": [l0, l1, l2],
        "is_symmetric": is_symmetric,
        "is_positive_definite": is_positive_definite,
        "satisfies_triangle_inequality": satisfies_triangle,
    }


def _joint_motion_matrix(joint: JointModel, q: float) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    if joint.joint_type in ("revolute", "continuous"):
        t[:3, :3] = axis_angle_to_matrix(joint.axis, q)
    elif joint.joint_type == "prismatic":
        ax = np.asarray(joint.axis, dtype=np.float64)
        norm = float(np.linalg.norm(ax))
        if norm >= 1e-12:
            t[:3, 3] = (ax / norm) * q
    return t


def _resolve_joint_positions(
    model: RobotModel, joint_positions: dict[str, float] | None
) -> dict[str, float]:
    resolved: dict[str, float] = {}
    provided = joint_positions or {}
    for jname in model.all_joint_order:
        if jname in provided:
            resolved[jname] = float(provided[jname])
        else:
            resolved[jname] = 0.0
    for jname, val in provided.items():
        if jname not in resolved:
            resolved[jname] = float(val)

    # Bounded iterative propagation handles chained mimic joints while ignoring cycles.
    mimic_joints = [j for j in model.joints.values() if j.mimic_joint and j.mimic_joint in resolved]
    for _ in range(len(mimic_joints)):
        changed = False
        for j in mimic_joints:
            assert j.mimic_joint is not None
            new_val = j.mimic_multiplier * resolved[j.mimic_joint] + j.mimic_offset
            if abs(new_val - resolved.get(j.name, 0.0)) > 1e-15:
                resolved[j.name] = new_val
                changed = True
        if not changed:
            break
    return resolved


def _estimate_geom_min_z(t_link: np.ndarray, geom_origin: Pose, geom_kind: str, size: list[float] | None, radius: float | None, length: float | None) -> float:
    t_geom = t_link @ pose_to_matrix(geom_origin)
    cz = float(t_geom[2, 3])
    rot = t_geom[:3, :3]
    if geom_kind == "sphere" and radius is not None:
        return cz - abs(float(radius))
    if geom_kind == "box" and size is not None and len(size) >= 3:
        hx, hy, hz = abs(float(size[0])) * 0.5, abs(float(size[1])) * 0.5, abs(float(size[2])) * 0.5
        extent = abs(float(rot[2, 0])) * hx + abs(float(rot[2, 1])) * hy + abs(float(rot[2, 2])) * hz
        return cz - extent
    if geom_kind == "cylinder" and radius is not None and length is not None:
        r = abs(float(radius))
        hl = abs(float(length)) * 0.5
        r22 = abs(float(rot[2, 2]))
        extent = r22 * hl + r * math.sqrt(max(0.0, 1.0 - r22 * r22))
        return cz - extent
    if geom_kind == "capsule" and radius is not None:
        r = abs(float(radius))
        hl = abs(float(length)) * 0.5 if length is not None else 0.0
        extent = abs(float(rot[2, 2])) * hl + r
        return cz - extent
    return cz


def compute_fk(
    model: RobotModel,
    joint_positions: dict[str, float] | None = None,
    symmetry_pairs: list[SymmetryPair] | None = None,
) -> KinematicsSnapshot:
    """Compute forward kinematics, center of mass, ground projection, and symmetry deltas."""
    resolved_q = _resolve_joint_positions(model, joint_positions)

    children_by_parent: dict[str, list[JointModel]] = {}
    has_parent: set[str] = set()
    for jname in model.all_joint_order:
        joint = model.joints.get(jname)
        if joint is None:
            continue
        children_by_parent.setdefault(joint.parent, []).append(joint)
        has_parent.add(joint.child)

    transforms: dict[str, np.ndarray] = {}

    def _bfs(start_link: str) -> None:
        if start_link not in model.links or start_link in transforms:
            return
        transforms[start_link] = np.eye(4, dtype=np.float64)
        queue: deque[str] = deque([start_link])
        while queue:
            parent_name = queue.popleft()
            t_parent = transforms[parent_name]
            for joint in children_by_parent.get(parent_name, []):
                if joint.child not in model.links or joint.child in transforms:
                    continue
                t_origin = pose_to_matrix(joint.origin)
                t_motion = _joint_motion_matrix(joint, resolved_q.get(joint.name, 0.0))
                transforms[joint.child] = t_parent @ t_origin @ t_motion
                queue.append(joint.child)

    if model.root_link in model.links:
        _bfs(model.root_link)

    # Safely visit disconnected roots first, then any links trapped in pure cycles.
    for lname in model.links:
        if lname not in transforms and lname not in has_parent:
            _bfs(lname)
    for lname in model.links:
        if lname not in transforms:
            _bfs(lname)

    links_fk: dict[str, LinkFkState] = {}
    total_mass = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    min_geom_z: float | None = None
    min_link_z: float | None = None

    for lname, link in model.links.items():
        t_link = transforms.get(lname, np.eye(4, dtype=np.float64))
        xyz = (float(t_link[0, 3]), float(t_link[1, 3]), float(t_link[2, 3]))
        rpy = matrix_to_rpy(t_link[:3, :3])
        rpy_deg = (math.degrees(rpy[0]), math.degrees(rpy[1]), math.degrees(rpy[2]))
        quat_xyzw = matrix_to_quat_xyzw(t_link[:3, :3])
        links_fk[lname] = LinkFkState(
            link=lname,
            xyz=xyz,
            rpy=rpy,
            rpy_deg=rpy_deg,
            quat_xyzw=quat_xyzw,
            matrix=[[float(v) for v in row] for row in t_link.tolist()],
        )

        if min_link_z is None or xyz[2] < min_link_z:
            min_link_z = xyz[2]

        geoms = link.collisions if link.collisions else link.visuals
        for elem in geoms:
            g = elem.geometry
            gz = _estimate_geom_min_z(t_link, elem.origin, g.kind, g.size, g.radius, g.length)
            if min_geom_z is None or gz < min_geom_z:
                min_geom_z = gz

        if link.inertial is not None and link.inertial.mass > 0.0:
            t_com = t_link @ pose_to_matrix(link.inertial.origin)
            mass = float(link.inertial.mass)
            total_mass += mass
            weighted_com += mass * t_com[:3, 3]

    if total_mass > 0.0:
        com_vec = weighted_com / total_mass
        com = (float(com_vec[0]), float(com_vec[1]), float(com_vec[2]))
    else:
        com = (0.0, 0.0, 0.0)

    if min_geom_z is not None:
        ground_z = float(min_geom_z)
    elif min_link_z is not None:
        ground_z = float(min_link_z)
    else:
        ground_z = 0.0

    com_ground = (com[0], com[1], ground_z)

    axis_index = {"x": 0, "y": 1, "z": 2}
    symmetry_deltas: list[SymmetryDelta] = []
    for pair in symmetry_pairs or []:
        left_link = pair.left if pair.left in links_fk else None
        right_link = pair.right if pair.right in links_fk else None
        if (left_link is None or right_link is None) and pair.left in model.joints and pair.right in model.joints:
            lc = model.joints[pair.left].child
            rc = model.joints[pair.right].child
            if lc in links_fk and rc in links_fk:
                left_link, right_link = lc, rc
        if left_link is None or right_link is None:
            continue
        lx, ly, lz = links_fk[left_link].xyz
        rx, ry, rz = links_fk[right_link].xyz
        mirrored = [rx, ry, rz]
        idx = axis_index.get(pair.mirror_axis, 1)
        mirrored[idx] = -mirrored[idx]
        dx = lx - mirrored[0]
        dy = ly - mirrored[1]
        dz = lz - mirrored[2]
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        symmetry_deltas.append(
            SymmetryDelta(
                left=pair.left,
                right=pair.right,
                mirror_axis=pair.mirror_axis,
                delta_xyz=(dx, dy, dz),
                norm=norm,
            )
        )

    return KinematicsSnapshot(
        joint_positions={k: resolved_q[k] for k in model.joint_order if k in resolved_q},
        links=links_fk,
        total_mass=float(total_mass),
        com=com,
        com_ground_projection=com_ground,
        ground_z=ground_z,
        symmetry_deltas=symmetry_deltas,
    )
