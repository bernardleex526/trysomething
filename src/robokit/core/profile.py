"""RobotProfile persistence and heuristic auto-inference from a RobotModel."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml

from robokit.core.schema import RobotModel, RobotProfile, SymmetryPair

# Ordered pairs of (left_token_regex, right_template, exact_pair_checker).
# Boundaries prevent matching letters inside words like "thigh", "wheel", or "calf".
_SYMMETRY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(^|(?<=_))FL($|(?=_))"), "FR"),
    (re.compile(r"(^|(?<=_))fl($|(?=_))"), "fr"),
    (re.compile(r"(^|(?<=_))RL($|(?=_))"), "RR"),
    (re.compile(r"(^|(?<=_))rl($|(?=_))"), "rr"),
    (re.compile(r"(^|(?<=_))BL($|(?=_))"), "BR"),
    (re.compile(r"(^|(?<=_))bl($|(?=_))"), "br"),
    (re.compile(r"(^|(?<=_))left($|(?=_))"), "right"),
    (re.compile(r"(^|(?<=_))Left($|(?=_))"), "Right"),
    (re.compile(r"(^|(?<=_))LEFT($|(?=_))"), "RIGHT"),
    (re.compile(r"(?<=_)l($|(?=_))"), "r"),
    (re.compile(r"(?<=_)L($|(?=_))"), "R"),
    (re.compile(r"^l(?=_)"), "r"),
    (re.compile(r"^L(?=_)"), "R"),
]

_SENSOR_KEYWORDS = (
    "imu",
    "lidar",
    "camera",
    "cam",
    "radar",
    "gps",
    "gnss",
    "sonar",
    "sensor",
    "rgbd",
    "tof",
    "livox",
    "velodyne",
    "mid360",
    "d435",
)
_WHEEL_KEYWORDS = ("wheel", "tire", "tyre", "hub", "caster")
_LEG_KEYWORDS = ("hip", "thigh", "calf", "shin", "knee", "ankle", "foot", "toe", "leg", "shank")
_ARM_KEYWORDS = (
    "shoulder",
    "elbow",
    "wrist",
    "forearm",
    "upper_arm",
    "arm",
    "gripper",
    "finger",
    "hand",
    "tool",
    "flange",
    "ee",
)
_BASE_KEYWORDS = ("base", "chassis", "trunk", "torso", "body", "pelvis")

_VALID_MORPHOLOGIES = {
    "wheel_legged",
    "quadruped",
    "wheeled_humanoid",
    "arm",
    "mobile_manipulator",
    "custom",
}


def _resolve_rel(raw_path: str | None, base_dir: Path) -> str | None:
    if not raw_path:
        return raw_path
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def load_profile(path: Path) -> RobotProfile:
    """Load a RobotProfile from YAML or JSON, resolving relative asset paths against the profile dir.

    If ``can_mapping`` points to an existing file and the profile leaves ``can_buses`` or
    ``motors`` empty, the missing list(s) are populated from ``can_mapping``.
    """
    profile_path = Path(path).resolve()
    text = profile_path.read_text(encoding="utf-8")
    if profile_path.suffix.lower() == ".json":
        raw: Any = json.loads(text)
    else:
        raw = yaml.safe_load(text)

    if not isinstance(raw, dict):
        raise ValueError(f"Profile file '{profile_path}' must contain a mapping object")

    data = dict(raw)
    base_dir = profile_path.parent

    for key in ("urdf", "mjcf", "rl_config", "can_mapping"):
        if key in data and isinstance(data[key], str):
            data[key] = _resolve_rel(data[key], base_dir)

    if isinstance(data.get("package_paths"), dict):
        resolved_pkgs: dict[str, str] = {}
        for pkg_name, pkg_dir in data["package_paths"].items():
            if isinstance(pkg_dir, str):
                res = _resolve_rel(pkg_dir, base_dir)
                if res is not None:
                    resolved_pkgs[str(pkg_name)] = res
        data["package_paths"] = resolved_pkgs

    profile = RobotProfile.model_validate(data)

    if profile.can_mapping and (not profile.can_buses or not profile.motors):
        can_path = Path(profile.can_mapping)
        if can_path.is_file():
            from robokit.parsers.configs import load_can_mapping

            buses, motors = load_can_mapping(can_path)
            if not profile.can_buses:
                profile.can_buses = buses
            if not profile.motors:
                profile.motors = motors

    return profile


def save_profile(profile: RobotProfile, path: Path) -> None:
    """Persist a RobotProfile to YAML or JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = profile.model_dump(mode="json", exclude_none=True)
    if out_path.suffix.lower() == ".json":
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        out_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def infer_symmetry_pairs(names: list[str]) -> list[SymmetryPair]:
    """Infer left/right SymmetryPairs across common naming conventions."""
    name_set = set(names)
    seen: set[tuple[str, str]] = set()
    pairs: list[SymmetryPair] = []

    for name in names:
        for pattern, replacement in _SYMMETRY_PATTERNS:
            for match in pattern.finditer(name):
                candidate = name[: match.start()] + replacement + name[match.end() :]
                if candidate != name and candidate in name_set:
                    key = (name, candidate)
                    if key not in seen:
                        seen.add(key)
                        pairs.append(SymmetryPair(left=name, right=candidate, mirror_axis="y"))
                    break
            else:
                continue
            break
    return pairs


def infer_wheel_joints(model: RobotModel) -> list[str]:
    """Infer wheel joint names from movable joints."""
    wheels: list[str] = []
    for jname in model.joint_order:
        joint = model.joints.get(jname)
        if joint is None or joint.joint_type == "fixed":
            continue
        jn = joint.name.lower()
        cn = joint.child.lower()
        if "wheel" in jn or "wheel" in cn:
            wheels.append(jname)
        elif joint.joint_type == "continuous" and ("tire" in jn or "tyre" in jn):
            wheels.append(jname)
    return wheels


def _tokenize_lower(name: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if tok}


def _matches_any(name: str, keywords: tuple[str, ...]) -> bool:
    low = name.lower()
    tokens = _tokenize_lower(low)
    for kw in keywords:
        if kw in tokens:
            return True
        if len(kw) >= 4 and kw in low:
            return True
    return False


def infer_module_groups(model: RobotModel) -> dict[str, list[str]]:
    """Group robot links into semantic modules (sensors, wheels, legs, arms, base, other)."""
    groups: dict[str, list[str]] = {
        "base": [],
        "legs": [],
        "arms": [],
        "wheels": [],
        "sensors": [],
        "other": [],
    }
    for lname in model.links:
        if _matches_any(lname, _SENSOR_KEYWORDS):
            groups["sensors"].append(lname)
        elif _matches_any(lname, _WHEEL_KEYWORDS):
            groups["wheels"].append(lname)
        elif _matches_any(lname, _LEG_KEYWORDS):
            groups["legs"].append(lname)
        elif _matches_any(lname, _ARM_KEYWORDS):
            groups["arms"].append(lname)
        elif lname == model.root_link or _matches_any(lname, _BASE_KEYWORDS):
            groups["base"].append(lname)
        else:
            groups["other"].append(lname)
    return {k: v for k, v in groups.items() if v}


def _infer_morphology(
    model: RobotModel,
    wheel_joints: list[str],
    module_groups: dict[str, list[str]],
) -> Literal["wheel_legged", "quadruped", "wheeled_humanoid", "arm", "mobile_manipulator", "custom"]:
    has_wheels = len(wheel_joints) > 0 or bool(module_groups.get("wheels"))
    has_legs = bool(module_groups.get("legs"))
    has_arms = bool(module_groups.get("arms"))

    if has_wheels and has_legs and has_arms:
        return "wheeled_humanoid"
    if has_wheels and has_legs:
        return "wheel_legged"
    if has_legs:
        return "quadruped"
    if has_wheels and has_arms:
        return "mobile_manipulator"
    if has_arms:
        return "arm"
    if 4 <= len(model.joint_order) <= 7 and not has_wheels:
        revolute_count = sum(
            1 for j in model.joint_order if model.joints[j].joint_type == "revolute"
        )
        if revolute_count == len(model.joint_order):
            return "arm"
    return "custom"


def _infer_end_effectors(model: RobotModel, module_groups: dict[str, list[str]]) -> list[str]:
    parents = {j.parent for j in model.joints.values()}
    sensor_set = set(module_groups.get("sensors", []))
    leaves = [
        lname for lname in model.links if lname not in parents and lname != model.root_link
    ]
    non_sensor_leaves = [lname for lname in leaves if lname not in sensor_set]
    return non_sensor_leaves if non_sensor_leaves else leaves


def init_profile_from_model(
    model: RobotModel,
    morphology: str | None = None,
    urdf_rel_path: str | None = None,
) -> RobotProfile:
    """Create a starter RobotProfile inferred from a parsed RobotModel."""
    wheel_joints = infer_wheel_joints(model)
    module_groups = infer_module_groups(model)

    link_pairs = infer_symmetry_pairs(list(model.links.keys()))
    joint_pairs = infer_symmetry_pairs(list(model.joint_order))
    symmetry_pairs = [*link_pairs, *joint_pairs]

    if morphology is not None and morphology in _VALID_MORPHOLOGIES:
        chosen_morphology = morphology
    else:
        chosen_morphology = _infer_morphology(model, wheel_joints, module_groups)

    end_effectors = _infer_end_effectors(model, module_groups)
    zero_pose = {jname: 0.0 for jname in model.joint_order}

    return RobotProfile(
        name=model.name,
        morphology=chosen_morphology,  # type: ignore[arg-type]
        base_link=model.root_link or None,
        urdf=urdf_rel_path,
        wheel_joints=wheel_joints,
        module_groups=module_groups,
        symmetry_pairs=symmetry_pairs,
        end_effectors=end_effectors,
        poses={"zero": zero_pose},
        joint_order=list(model.joint_order),
    )
