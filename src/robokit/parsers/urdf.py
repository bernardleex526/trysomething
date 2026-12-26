"""URDF and xacro parser producing canonical RobotModel instances."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, cast

from robokit.core.resources import expand_xacro, resolve_uri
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

_VALID_JOINT_TYPES = {"revolute", "continuous", "prismatic", "fixed", "floating", "planar"}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _parse_floats(raw: str | None, expected: int | None = None) -> list[float]:
    if not raw:
        return []
    vals = [float(tok) for tok in raw.replace(",", " ").split()]
    if expected is not None and len(vals) != expected:
        raise ValueError(f"Expected {expected} floats, got {len(vals)} from '{raw}'")
    return vals


def _parse_pose(elem: ET.Element | None) -> Pose:
    if elem is None:
        return Pose()
    xyz_vals = _parse_floats(elem.attrib.get("xyz")) if "xyz" in elem.attrib else []
    rpy_vals = _parse_floats(elem.attrib.get("rpy")) if "rpy" in elem.attrib else []
    xyz = (xyz_vals[0], xyz_vals[1], xyz_vals[2]) if len(xyz_vals) >= 3 else (0.0, 0.0, 0.0)
    rpy = (rpy_vals[0], rpy_vals[1], rpy_vals[2]) if len(rpy_vals) >= 3 else (0.0, 0.0, 0.0)
    return Pose(xyz=xyz, rpy=rpy)


def _find_child(parent: ET.Element, tag: str) -> ET.Element | None:
    for child in parent:
        if _strip_ns(child.tag) == tag:
            return child
    return None


def _parse_rgba(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    vals = _parse_floats(raw)
    if len(vals) >= 4:
        return (vals[0], vals[1], vals[2], vals[3])
    if len(vals) == 3:
        return (vals[0], vals[1], vals[2], 1.0)
    return None


def _parse_geometry(
    geom_elem: ET.Element,
    base_dir: Path | None,
    pkg_paths: dict[str, str] | None,
) -> GeometrySpec | None:
    for child in geom_elem:
        tag = _strip_ns(child.tag)
        if tag == "box":
            size = _parse_floats(child.attrib.get("size", "0 0 0"))
            return GeometrySpec(kind="box", size=size)
        if tag == "cylinder":
            radius = float(child.attrib["radius"]) if "radius" in child.attrib else None
            length = float(child.attrib["length"]) if "length" in child.attrib else None
            return GeometrySpec(kind="cylinder", radius=radius, length=length)
        if tag == "sphere":
            radius = float(child.attrib["radius"]) if "radius" in child.attrib else None
            return GeometrySpec(kind="sphere", radius=radius)
        if tag == "capsule":
            radius = float(child.attrib["radius"]) if "radius" in child.attrib else None
            length = float(child.attrib["length"]) if "length" in child.attrib else None
            return GeometrySpec(kind="capsule", radius=radius, length=length)
        if tag == "mesh":
            filename = child.attrib.get("filename")
            scale_vals = _parse_floats(child.attrib.get("scale")) if "scale" in child.attrib else []
            if len(scale_vals) >= 3:
                scale = (scale_vals[0], scale_vals[1], scale_vals[2])
            elif len(scale_vals) == 1:
                scale = (scale_vals[0], scale_vals[0], scale_vals[0])
            else:
                scale = (1.0, 1.0, 1.0)
            resolved = (
                resolve_uri(filename, base_dir=base_dir, pkg_paths=pkg_paths)
                if filename
                else None
            )
            return GeometrySpec(
                kind="mesh",
                filename=filename,
                resolved_path=str(resolved) if resolved is not None else None,
                scale=scale,
            )
    return None


def _parse_visual_or_collision(
    elem: ET.Element,
    global_materials: dict[str, tuple[float, float, float, float]],
    base_dir: Path | None,
    pkg_paths: dict[str, str] | None,
) -> VisualOrCollision | None:
    geom_elem = _find_child(elem, "geometry")
    if geom_elem is None:
        return None
    geometry = _parse_geometry(geom_elem, base_dir=base_dir, pkg_paths=pkg_paths)
    if geometry is None:
        return None

    origin = _parse_pose(_find_child(elem, "origin"))
    material_name: str | None = None
    material_rgba: tuple[float, float, float, float] | None = None

    mat_elem = _find_child(elem, "material")
    if mat_elem is not None:
        material_name = mat_elem.attrib.get("name")
        color_elem = _find_child(mat_elem, "color")
        if color_elem is not None:
            material_rgba = _parse_rgba(color_elem.attrib.get("rgba"))
        if material_rgba is None and material_name and material_name in global_materials:
            material_rgba = global_materials[material_name]

    return VisualOrCollision(
        name=elem.attrib.get("name"),
        origin=origin,
        geometry=geometry,
        material_name=material_name,
        material_rgba=material_rgba,
    )


def _parse_inertial(elem: ET.Element) -> Inertial:
    origin = _parse_pose(_find_child(elem, "origin"))
    mass_elem = _find_child(elem, "mass")
    mass = float(mass_elem.attrib["value"]) if (mass_elem is not None and "value" in mass_elem.attrib) else 0.0
    inertia_elem = _find_child(elem, "inertia")
    if inertia_elem is not None:
        inertia = Inertia(
            ixx=float(inertia_elem.attrib.get("ixx", 0.0)),
            ixy=float(inertia_elem.attrib.get("ixy", 0.0)),
            ixz=float(inertia_elem.attrib.get("ixz", 0.0)),
            iyy=float(inertia_elem.attrib.get("iyy", 0.0)),
            iyz=float(inertia_elem.attrib.get("iyz", 0.0)),
            izz=float(inertia_elem.attrib.get("izz", 0.0)),
        )
    else:
        inertia = Inertia()
    return Inertial(origin=origin, mass=mass, inertia=inertia)


def parse_urdf_string(
    xml_text: str,
    base_dir: Path | None = None,
    pkg_paths: dict[str, str] | None = None,
    source_path: str | None = None,
    source_format: str = "urdf",
) -> RobotModel:
    """Parse URDF XML text into a canonical RobotModel."""
    root = ET.fromstring(xml_text)
    robot_name = root.attrib.get("name", "robot")
    fmt: Literal["urdf", "xacro", "mjcf"] = (
        cast(Literal["urdf", "xacro", "mjcf"], source_format)
        if source_format in ("urdf", "xacro", "mjcf")
        else "urdf"
    )

    global_materials: dict[str, tuple[float, float, float, float]] = {}
    for child in root:
        if _strip_ns(child.tag) == "material":
            mname = child.attrib.get("name")
            color_elem = _find_child(child, "color")
            if mname and color_elem is not None:
                rgba = _parse_rgba(color_elem.attrib.get("rgba"))
                if rgba is not None:
                    global_materials[mname] = rgba

    links: dict[str, LinkModel] = {}
    joints: dict[str, JointModel] = {}
    all_joint_order: list[str] = []
    joint_order: list[str] = []

    for child in root:
        tag = _strip_ns(child.tag)
        if tag == "link":
            lname = child.attrib.get("name")
            if not lname:
                continue
            inertial_elem = _find_child(child, "inertial")
            inertial = _parse_inertial(inertial_elem) if inertial_elem is not None else None
            visuals: list[VisualOrCollision] = []
            collisions: list[VisualOrCollision] = []
            for sub in child:
                stag = _strip_ns(sub.tag)
                if stag == "visual":
                    vis = _parse_visual_or_collision(sub, global_materials, base_dir, pkg_paths)
                    if vis is not None:
                        visuals.append(vis)
                elif stag == "collision":
                    col = _parse_visual_or_collision(sub, global_materials, base_dir, pkg_paths)
                    if col is not None:
                        collisions.append(col)
            links[lname] = LinkModel(
                name=lname,
                inertial=inertial,
                visuals=visuals,
                collisions=collisions,
            )

        elif tag == "joint":
            jname = child.attrib.get("name")
            jtype_raw = child.attrib.get("type", "fixed").lower()
            if not jname:
                continue
            jtype = (
                cast(
                    Literal["revolute", "continuous", "prismatic", "fixed", "floating", "planar"],
                    jtype_raw,
                )
                if jtype_raw in _VALID_JOINT_TYPES
                else "fixed"
            )
            parent_elem = _find_child(child, "parent")
            child_elem = _find_child(child, "child")
            parent_name = parent_elem.attrib.get("link", "") if parent_elem is not None else ""
            child_name = child_elem.attrib.get("link", "") if child_elem is not None else ""
            origin = _parse_pose(_find_child(child, "origin"))

            axis_elem = _find_child(child, "axis")
            if axis_elem is not None and "xyz" in axis_elem.attrib:
                av = _parse_floats(axis_elem.attrib["xyz"])
                axis = (av[0], av[1], av[2]) if len(av) >= 3 else (1.0, 0.0, 0.0)
            else:
                axis = (1.0, 0.0, 0.0)

            limit_elem = _find_child(child, "limit")
            limit: JointLimit | None = None
            if limit_elem is not None:
                limit = JointLimit(
                    lower=float(limit_elem.attrib["lower"]) if "lower" in limit_elem.attrib else None,
                    upper=float(limit_elem.attrib["upper"]) if "upper" in limit_elem.attrib else None,
                    effort=float(limit_elem.attrib["effort"]) if "effort" in limit_elem.attrib else None,
                    velocity=float(limit_elem.attrib["velocity"]) if "velocity" in limit_elem.attrib else None,
                )

            dyn_elem = _find_child(child, "dynamics")
            dynamics: JointDynamics | None = None
            if dyn_elem is not None:
                dynamics = JointDynamics(
                    damping=float(dyn_elem.attrib["damping"]) if "damping" in dyn_elem.attrib else None,
                    friction=float(dyn_elem.attrib["friction"]) if "friction" in dyn_elem.attrib else None,
                )

            mimic_elem = _find_child(child, "mimic")
            mimic_joint: str | None = None
            mimic_multiplier = 1.0
            mimic_offset = 0.0
            if mimic_elem is not None:
                mimic_joint = mimic_elem.attrib.get("joint")
                if "multiplier" in mimic_elem.attrib:
                    mimic_multiplier = float(mimic_elem.attrib["multiplier"])
                if "offset" in mimic_elem.attrib:
                    mimic_offset = float(mimic_elem.attrib["offset"])

            joints[jname] = JointModel(
                name=jname,
                joint_type=jtype,
                parent=parent_name,
                child=child_name,
                origin=origin,
                axis=axis,
                limit=limit,
                dynamics=dynamics,
                mimic_joint=mimic_joint,
                mimic_multiplier=mimic_multiplier,
                mimic_offset=mimic_offset,
            )
            all_joint_order.append(jname)
            if jtype != "fixed":
                joint_order.append(jname)

    child_links = {j.child for j in joints.values()}
    candidate_roots = [lname for lname in links if lname not in child_links]
    if candidate_roots:
        root_link = candidate_roots[0]
    elif links:
        root_link = next(iter(links))
    else:
        root_link = ""

    return RobotModel(
        name=robot_name,
        source_format=fmt,
        source_path=source_path,
        root_link=root_link,
        links=links,
        joints=joints,
        joint_order=joint_order,
        all_joint_order=all_joint_order,
    )


def load_urdf(
    path: Path,
    pkg_paths: dict[str, str] | None = None,
    xacro_mappings: dict[str, str] | None = None,
) -> RobotModel:
    """Load a URDF or xacro file into a canonical RobotModel."""
    urdf_path = Path(path).resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF/xacro file not found: {urdf_path}")

    lower_name = urdf_path.name.lower()
    if urdf_path.suffix.lower() == ".xacro" or lower_name.endswith(".urdf.xacro"):
        xml_text = expand_xacro(urdf_path, mappings=xacro_mappings, pkg_paths=pkg_paths)
        source_format = "xacro"
    else:
        xml_text = urdf_path.read_text(encoding="utf-8")
        source_format = "urdf"

    return parse_urdf_string(
        xml_text=xml_text,
        base_dir=urdf_path.parent,
        pkg_paths=pkg_paths,
        source_path=str(urdf_path),
        source_format=source_format,
    )
