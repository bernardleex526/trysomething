"""MuJoCo MJCF XML parser producing canonical RobotModel instances."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal

import numpy as np

from robokit.core.math3d import (
    axis_angle_to_matrix,
    matrix_to_rpy,
    quat_wxyz_to_matrix,
)
from robokit.core.resources import resolve_uri
from robokit.core.schema import (
    GeometrySpec,
    Inertia,
    Inertial,
    JointDynamics,
    JointLimit,
    JointModel,
    LinkModel,
    Pose,
    RobotModel,
    VisualOrCollision,
)

_ACTUATOR_TAGS = {
    "motor",
    "position",
    "velocity",
    "general",
    "intvelocity",
    "damper",
    "cylinder",
    "muscle",
    "adhesion",
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _parse_floats(raw: str | None) -> list[float]:
    if not raw:
        return []
    return [float(tok) for tok in raw.replace(",", " ").split()]


def _parse_rgba(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    vals = _parse_floats(raw)
    if len(vals) >= 4:
        return (vals[0], vals[1], vals[2], vals[3])
    if len(vals) == 3:
        return (vals[0], vals[1], vals[2], 1.0)
    return None


def _inline_includes(elem: ET.Element, current_dir: Path, visited: set[Path]) -> None:
    idx = 0
    while idx < len(elem):
        child = elem[idx]
        if _strip_ns(child.tag) == "include":
            inc_file = child.attrib.get("file")
            elem.remove(child)
            if not inc_file:
                continue
            inc_path = (current_dir / inc_file).resolve()
            if inc_path in visited or not inc_path.is_file():
                continue
            visited.add(inc_path)
            inc_root = ET.parse(inc_path).getroot()
            _inline_includes(inc_root, inc_path.parent, visited)
            if _strip_ns(inc_root.tag) == _strip_ns(elem.tag) or _strip_ns(inc_root.tag) in (
                "mujoco",
                "mujocoinclude",
            ):
                inserted = list(inc_root)
            else:
                inserted = [inc_root]
            for offset, sub in enumerate(inserted):
                elem.insert(idx + offset, sub)
            idx += len(inserted)
        else:
            _inline_includes(child, current_dir, visited)
            idx += 1


def _euler_to_matrix(angles: list[float], eulerseq: str, to_rad_fn: Any) -> np.ndarray:
    seq = eulerseq if len(eulerseq) == 3 else "xyz"
    mats: list[np.ndarray] = []
    for axis_ch, raw_ang in zip(seq, angles):
        ang = to_rad_fn(raw_ang)
        low = axis_ch.lower()
        if low == "x":
            mats.append(axis_angle_to_matrix((1.0, 0.0, 0.0), ang))
        elif low == "y":
            mats.append(axis_angle_to_matrix((0.0, 1.0, 0.0), ang))
        else:
            mats.append(axis_angle_to_matrix((0.0, 0.0, 1.0), ang))
    if seq[0].isupper():
        # Extrinsic sequence: apply first rotation about fixed frame first.
        return mats[2] @ mats[1] @ mats[0]
    # MuJoCo default lowercase sequence is intrinsic body-fixed rotations.
    return mats[0] @ mats[1] @ mats[2]


def _matrix_from_zaxis(zaxis: list[float]) -> np.ndarray:
    z = np.asarray(zaxis[:3], dtype=np.float64)
    zn = float(np.linalg.norm(z))
    if zn < 1e-12:
        return np.eye(3, dtype=np.float64)
    z = z / zn
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(ref, z)
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _matrix_from_xyaxes(xyaxes: list[float]) -> np.ndarray:
    x = np.asarray(xyaxes[:3], dtype=np.float64)
    y = np.asarray(xyaxes[3:6], dtype=np.float64)
    xn = float(np.linalg.norm(x))
    if xn < 1e-12:
        return np.eye(3, dtype=np.float64)
    x = x / xn
    y = y - np.dot(y, x) * x
    yn = float(np.linalg.norm(y))
    if yn < 1e-12:
        return np.eye(3, dtype=np.float64)
    y = y / yn
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _parse_pose(attrs: dict[str, str], eulerseq: str, to_rad_fn: Any) -> Pose:
    pos_vals = _parse_floats(attrs.get("pos"))
    xyz = (pos_vals[0], pos_vals[1], pos_vals[2]) if len(pos_vals) >= 3 else (0.0, 0.0, 0.0)

    rot = np.eye(3, dtype=np.float64)
    if "quat" in attrs:
        q = _parse_floats(attrs["quat"])
        if len(q) >= 4:
            rot = quat_wxyz_to_matrix(q)
    elif "euler" in attrs:
        ang = _parse_floats(attrs["euler"])
        if len(ang) >= 3:
            rot = _euler_to_matrix(ang, eulerseq, to_rad_fn)
    elif "axisangle" in attrs:
        aa = _parse_floats(attrs["axisangle"])
        if len(aa) >= 4:
            rot = axis_angle_to_matrix(aa[:3], to_rad_fn(aa[3]))
    elif "xyaxes" in attrs:
        xy = _parse_floats(attrs["xyaxes"])
        if len(xy) >= 6:
            rot = _matrix_from_xyaxes(xy)
    elif "zaxis" in attrs:
        za = _parse_floats(attrs["zaxis"])
        if len(za) >= 3:
            rot = _matrix_from_zaxis(za)

    return Pose(xyz=xyz, rpy=matrix_to_rpy(rot))


def _merge_default_tree(
    default_elem: ET.Element,
    parent_rules: dict[str, dict[str, str]],
    registry: dict[str, dict[str, dict[str, str]]],
) -> None:
    cls_name = default_elem.attrib.get("class", "")
    rules: dict[str, dict[str, str]] = {tag: dict(attrs) for tag, attrs in parent_rules.items()}
    for child in default_elem:
        tag = _strip_ns(child.tag)
        if tag == "default":
            continue
        merged = dict(rules.get(tag, {}))
        merged.update(child.attrib)
        rules[tag] = merged
    registry[cls_name] = rules

    for child in default_elem:
        if _strip_ns(child.tag) == "default":
            _merge_default_tree(child, rules, registry)


def _apply_defaults(
    tag: str,
    elem_attrib: dict[str, str],
    active_class: str,
    registry: dict[str, dict[str, dict[str, str]]],
) -> dict[str, str]:
    cls_name = elem_attrib.get("class", active_class)
    base: dict[str, str] = {}
    if cls_name in registry and tag in registry[cls_name]:
        base.update(registry[cls_name][tag])
    elif "" in registry and tag in registry[""]:
        base.update(registry[""][tag])
    base.update(elem_attrib)
    return base


def load_mjcf(path: Path) -> RobotModel:
    """Load a MuJoCo MJCF XML file into a canonical RobotModel."""
    mjcf_path = Path(path).resolve()
    if not mjcf_path.is_file():
        raise FileNotFoundError(f"MJCF file not found: {mjcf_path}")

    root = ET.parse(mjcf_path).getroot()
    _inline_includes(root, mjcf_path.parent, visited={mjcf_path})

    robot_name = root.attrib.get("model", mjcf_path.stem)

    # Compiler settings (MuJoCo defaults angle unit to degree!).
    angle_unit = "degree"
    eulerseq = "xyz"
    meshdir = ""
    assetdir = ""
    for child in root:
        if _strip_ns(child.tag) == "compiler":
            angle_unit = child.attrib.get("angle", angle_unit).lower()
            eulerseq = child.attrib.get("eulerseq", eulerseq)
            meshdir = child.attrib.get("meshdir", meshdir)
            assetdir = child.attrib.get("assetdir", assetdir)

    def _to_rad(value: float) -> float:
        return math.radians(value) if angle_unit == "degree" else float(value)

    # Default class inheritance registry.
    defaults: dict[str, dict[str, dict[str, str]]] = {"": {}}
    for child in root:
        if _strip_ns(child.tag) == "default":
            _merge_default_tree(child, defaults.get("", {}), defaults)

    # Assets (meshes & materials).
    mesh_search_dirs: list[Path] = []
    if meshdir:
        mesh_search_dirs.append((mjcf_path.parent / meshdir).resolve())
    if assetdir:
        mesh_search_dirs.append((mjcf_path.parent / assetdir).resolve())
    mesh_search_dirs.append(mjcf_path.parent)

    asset_meshes: dict[str, tuple[str, str | None, tuple[float, float, float]]] = {}
    asset_materials: dict[str, tuple[float, float, float, float]] = {}
    for child in root:
        if _strip_ns(child.tag) != "asset":
            continue
        for asset in child:
            atag = _strip_ns(asset.tag)
            if atag == "material":
                mname = asset.attrib.get("name")
                rgba = _parse_rgba(asset.attrib.get("rgba"))
                if mname and rgba is not None:
                    asset_materials[mname] = rgba
            elif atag == "mesh":
                filename = asset.attrib.get("file", "")
                mname = asset.attrib.get("name") or Path(filename).stem
                scale_vals = _parse_floats(asset.attrib.get("scale"))
                if len(scale_vals) >= 3:
                    scale = (scale_vals[0], scale_vals[1], scale_vals[2])
                elif len(scale_vals) == 1:
                    scale = (scale_vals[0], scale_vals[0], scale_vals[0])
                else:
                    scale = (1.0, 1.0, 1.0)
                resolved: Path | None = None
                if filename:
                    for search_dir in mesh_search_dirs:
                        resolved = resolve_uri(filename, base_dir=search_dir)
                        if resolved is not None:
                            break
                asset_meshes[mname] = (filename, str(resolved) if resolved else None, scale)

    links: dict[str, LinkModel] = {}
    joints: dict[str, JointModel] = {}
    all_joint_order: list[str] = []
    joint_order: list[str] = []

    def _parse_inertial_elem(elem: ET.Element) -> Inertial:
        pose = _parse_pose(elem.attrib, eulerseq, _to_rad)
        mass = float(elem.attrib.get("mass", 0.0))
        if "fullinertia" in elem.attrib:
            vals = _parse_floats(elem.attrib["fullinertia"])
            if len(vals) >= 6:
                # MuJoCo fullinertia order is: Ixx, Iyy, Izz, Ixy, Ixz, Iyz.
                inertia = Inertia(
                    ixx=vals[0],
                    iyy=vals[1],
                    izz=vals[2],
                    ixy=vals[3],
                    ixz=vals[4],
                    iyz=vals[5],
                )
            else:
                inertia = Inertia()
        elif "diaginertia" in elem.attrib:
            vals = _parse_floats(elem.attrib["diaginertia"])
            if len(vals) >= 3:
                inertia = Inertia(ixx=vals[0], iyy=vals[1], izz=vals[2])
            else:
                inertia = Inertia()
        else:
            inertia = Inertia()
        return Inertial(origin=pose, mass=mass, inertia=inertia)

    def _parse_geom_elem(
        elem: ET.Element,
        active_class: str,
    ) -> tuple[VisualOrCollision | None, bool, bool]:
        attrs = _apply_defaults("geom", elem.attrib, active_class, defaults)
        gtype = attrs.get("type", "sphere").lower()
        name = attrs.get("name")
        mat_name = attrs.get("material")
        rgba = _parse_rgba(attrs.get("rgba"))
        if rgba is None and mat_name and mat_name in asset_materials:
            rgba = asset_materials[mat_name]

        pose = _parse_pose(attrs, eulerseq, _to_rad)
        size_vals = _parse_floats(attrs.get("size"))

        fromto_vals = _parse_floats(attrs.get("fromto"))
        fromto_len: float | None = None
        if len(fromto_vals) >= 6:
            p1 = np.asarray(fromto_vals[:3], dtype=np.float64)
            p2 = np.asarray(fromto_vals[3:6], dtype=np.float64)
            vec = p2 - p1
            fromto_len = float(np.linalg.norm(vec))
            mid = 0.5 * (p1 + p2)
            rot = _matrix_from_zaxis(vec.tolist()) if fromto_len > 1e-12 else np.eye(3)
            pose = Pose(xyz=(float(mid[0]), float(mid[1]), float(mid[2])), rpy=matrix_to_rpy(rot))

        geom: GeometrySpec | None = None
        if gtype == "box":
            if fromto_len is not None and len(size_vals) >= 2:
                geom = GeometrySpec(kind="box", size=[size_vals[0] * 2.0, size_vals[1] * 2.0, fromto_len])
            elif len(size_vals) >= 3:
                # MJCF box sizes are half-extents; URDF/canonical sizes are full extents.
                geom = GeometrySpec(
                    kind="box",
                    size=[size_vals[0] * 2.0, size_vals[1] * 2.0, size_vals[2] * 2.0],
                )
        elif gtype == "sphere":
            radius = size_vals[0] if size_vals else None
            geom = GeometrySpec(kind="sphere", radius=radius)
        elif gtype == "cylinder":
            radius = size_vals[0] if size_vals else None
            if fromto_len is not None:
                length = fromto_len
            elif len(size_vals) >= 2:
                length = size_vals[1] * 2.0
            else:
                length = None
            geom = GeometrySpec(kind="cylinder", radius=radius, length=length)
        elif gtype == "capsule":
            radius = size_vals[0] if size_vals else None
            if fromto_len is not None:
                length = fromto_len
            elif len(size_vals) >= 2:
                length = size_vals[1] * 2.0
            else:
                length = None
            geom = GeometrySpec(kind="capsule", radius=radius, length=length)
        elif gtype == "mesh":
            mesh_key = attrs.get("mesh", "")
            if mesh_key in asset_meshes:
                filename, resolved_path, scale = asset_meshes[mesh_key]
            else:
                filename, resolved_path, scale = mesh_key or None, None, (1.0, 1.0, 1.0)
            geom = GeometrySpec(
                kind="mesh",
                filename=filename,
                resolved_path=resolved_path,
                scale=scale,
            )

        if geom is None:
            return (None, False, False)

        contype = attrs.get("contype")
        conaffinity = attrs.get("conaffinity")
        group = attrs.get("group")
        if contype == "0" and conaffinity == "0":
            is_vis, is_col = True, False
        elif group == "3":
            is_vis, is_col = False, True
        else:
            is_vis, is_col = True, True

        return (
            VisualOrCollision(
                name=name,
                origin=pose,
                geometry=geom,
                material_name=mat_name,
                material_rgba=rgba,
            ),
            is_vis,
            is_col,
        )

    def _visit_body(
        body_elem: ET.Element,
        parent_link: str | None,
        active_class: str,
        anon_counter: list[int],
    ) -> str:
        body_name = body_elem.attrib.get("name")
        if not body_name:
            anon_counter[0] += 1
            body_name = f"body_{anon_counter[0]}"
        child_class = body_elem.attrib.get("childclass", active_class)
        body_pose = _parse_pose(body_elem.attrib, eulerseq, _to_rad)

        inertial: Inertial | None = None
        visuals: list[VisualOrCollision] = []
        collisions: list[VisualOrCollision] = []
        body_joints: list[tuple[str, dict[str, str]]] = []
        child_bodies: list[ET.Element] = []

        for child in body_elem:
            tag = _strip_ns(child.tag)
            if tag == "inertial":
                inertial = _parse_inertial_elem(child)
            elif tag == "geom":
                vc, is_vis, is_col = _parse_geom_elem(child, child_class)
                if vc is not None:
                    if is_vis:
                        visuals.append(vc)
                    if is_col:
                        collisions.append(vc)
            elif tag == "joint":
                attrs = _apply_defaults("joint", child.attrib, child_class, defaults)
                if attrs.get("type", "hinge").lower() == "free":
                    continue
                body_joints.append(("joint", attrs))
            elif tag == "freejoint":
                continue
            elif tag == "body":
                child_bodies.append(child)

        links[body_name] = LinkModel(
            name=body_name,
            inertial=inertial,
            visuals=visuals,
            collisions=collisions,
        )

        if parent_link is not None:
            if not body_joints:
                fj_name = f"{parent_link}_to_{body_name}"
                joints[fj_name] = JointModel(
                    name=fj_name,
                    joint_type="fixed",
                    parent=parent_link,
                    child=body_name,
                    origin=body_pose,
                )
                all_joint_order.append(fj_name)
            else:
                cur_parent = parent_link
                for idx, (_, jattrs) in enumerate(body_joints):
                    jname = jattrs.get("name") or f"{body_name}_joint_{idx}"
                    mj_type = jattrs.get("type", "hinge").lower()
                    limited_raw = jattrs.get("limited")
                    has_range = "range" in jattrs

                    jtype: Literal[
                        "revolute", "continuous", "prismatic", "fixed", "floating", "planar"
                    ]
                    if mj_type == "slide":
                        jtype = "prismatic"
                    elif mj_type == "ball":
                        jtype = "floating"
                    else:
                        if limited_raw == "false":
                            jtype = "continuous"
                        elif limited_raw == "true" or has_range:
                            jtype = "revolute"
                        else:
                            jtype = "continuous"

                    axis_vals = _parse_floats(jattrs.get("axis"))
                    axis = (
                        (axis_vals[0], axis_vals[1], axis_vals[2])
                        if len(axis_vals) >= 3
                        else (0.0, 0.0, 1.0)
                    )

                    limit: JointLimit | None = None
                    if has_range and jtype != "continuous":
                        rng = _parse_floats(jattrs["range"])
                        if len(rng) >= 2:
                            if mj_type == "hinge":
                                lo, hi = _to_rad(rng[0]), _to_rad(rng[1])
                            else:
                                lo, hi = rng[0], rng[1]
                            limit = JointLimit(lower=lo, upper=hi)

                    damping = float(jattrs["damping"]) if "damping" in jattrs else None
                    friction = float(jattrs["frictionloss"]) if "frictionloss" in jattrs else None
                    dynamics = (
                        JointDynamics(damping=damping, friction=friction)
                        if (damping is not None or friction is not None)
                        else None
                    )

                    is_last = idx == len(body_joints) - 1
                    cur_child = body_name if is_last else f"{body_name}_virt_{idx}"
                    if not is_last and cur_child not in links:
                        links[cur_child] = LinkModel(name=cur_child)

                    joints[jname] = JointModel(
                        name=jname,
                        joint_type=jtype,
                        parent=cur_parent,
                        child=cur_child,
                        origin=body_pose if idx == 0 else Pose(),
                        axis=axis,
                        limit=limit,
                        dynamics=dynamics,
                    )
                    all_joint_order.append(jname)
                    if jtype != "fixed":
                        joint_order.append(jname)
                    cur_parent = cur_child

        for sub_body in child_bodies:
            _visit_body(sub_body, body_name, child_class, anon_counter)

        return body_name

    # Traverse worldbody.
    worldbody: ET.Element | None = None
    for child in root:
        if _strip_ns(child.tag) == "worldbody":
            worldbody = child
            break

    root_link = ""
    anon_counter = [0]
    if worldbody is not None:
        top_bodies = [c for c in worldbody if _strip_ns(c.tag) == "body"]
        top_geoms = [c for c in worldbody if _strip_ns(c.tag) == "geom"]
        if len(top_bodies) == 1 and not top_geoms:
            root_link = _visit_body(top_bodies[0], None, "", anon_counter)
        else:
            root_link = "world"
            world_vis: list[VisualOrCollision] = []
            world_col: list[VisualOrCollision] = []
            for g in top_geoms:
                vc, is_vis, is_col = _parse_geom_elem(g, "")
                if vc is not None:
                    if is_vis:
                        world_vis.append(vc)
                    if is_col:
                        world_col.append(vc)
            links["world"] = LinkModel(name="world", visuals=world_vis, collisions=world_col)
            for tb in top_bodies:
                _visit_body(tb, "world", "", anon_counter)

    # Parse actuators.
    actuators: dict[str, dict[str, Any]] = {}
    act_idx = 0
    for child in root:
        if _strip_ns(child.tag) != "actuator":
            continue
        for act in child:
            atag = _strip_ns(act.tag)
            if atag not in _ACTUATOR_TAGS:
                continue
            attrs = _apply_defaults(atag, act.attrib, "", defaults)
            jname = attrs.get("joint")
            aname = attrs.get("name") or jname or f"{atag}_{act_idx}"
            act_idx += 1

            kp: float | None = None
            kv: float | None = None
            kd: float | None = None
            if "kp" in attrs:
                kp = float(attrs["kp"])
            if "kv" in attrs:
                kv = float(attrs["kv"])
                kd = kv
            if atag == "velocity" and kp is None:
                kp = 0.0
            if atag == "general" and kp is None and "gainprm" in attrs:
                gp = _parse_floats(attrs["gainprm"])
                if gp:
                    kp = gp[0]

            ctrlrange_vals = _parse_floats(attrs.get("ctrlrange"))
            ctrlrange = (ctrlrange_vals[0], ctrlrange_vals[1]) if len(ctrlrange_vals) >= 2 else None
            forcerange_vals = _parse_floats(attrs.get("forcerange"))
            forcerange = (forcerange_vals[0], forcerange_vals[1]) if len(forcerange_vals) >= 2 else None
            gear_vals = _parse_floats(attrs.get("gear"))
            gear: float | list[float] | None
            if len(gear_vals) == 1:
                gear = gear_vals[0]
            elif len(gear_vals) > 1:
                gear = gear_vals
            else:
                gear = None

            actuators[aname] = {
                "name": aname,
                "type": atag,
                "joint": jname,
                "kp": kp,
                "kd": kd,
                "kv": kv,
                "ctrlrange": ctrlrange,
                "forcerange": forcerange,
                "gear": gear,
            }

            # Propagate actuator forcerange as joint effort limit when not already set.
            if jname and jname in joints and forcerange is not None:
                effort = max(abs(forcerange[0]), abs(forcerange[1]))
                j = joints[jname]
                if j.limit is None:
                    j.limit = JointLimit(effort=effort)
                elif j.limit.effort is None:
                    j.limit.effort = effort

    return RobotModel(
        name=robot_name,
        source_format="mjcf",
        source_path=str(mjcf_path),
        root_link=root_link,
        links=links,
        joints=joints,
        joint_order=joint_order,
        all_joint_order=all_joint_order,
        actuators=actuators,
    )
