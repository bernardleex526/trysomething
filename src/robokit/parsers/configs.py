"""Parsers for RL deployment configs (canonical, Isaac Lab, legged_gym, mujoco_deploy) and CAN mappings."""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import yaml

from robokit.core.schema import CanBusConfig, MotorCanConfig, RlPolicySpec

_T = TypeVar("_T")

_CANONICAL_ALIASES: dict[str, list[str]] = {
    "joint_order": [
        "joint_order",
        "joint_names",
        "dof_names",
        "action_joint_names",
        "policy.joint_names",
        "policy.joint_order",
        "robot.joint_names",
        "env.joint_names",
    ],
    "default_joint_pos": [
        "default_joint_pos",
        "default_joint_angles",
        "default_dof_pos",
        "init_state.default_joint_angles",
        "init_state.default_joint_pos",
        "robot.default_joint_pos",
    ],
    "kp": [
        "kp",
        "stiffness",
        "p_gains",
        "kps",
        "control.stiffness",
        "control.kp",
        "control.p_gains",
        "actuator.stiffness",
        "actuators.stiffness",
    ],
    "kd": [
        "kd",
        "damping",
        "d_gains",
        "kds",
        "control.damping",
        "control.kd",
        "control.d_gains",
        "actuator.damping",
        "actuators.damping",
    ],
    "action_scale": [
        "action_scale",
        "control.action_scale",
        "policy.action_scale",
        "actions.scale",
    ],
    "torque_limits": [
        "torque_limits",
        "effort_limit",
        "effort_limits",
        "dof_effort_limits",
        "control.torque_limits",
        "control.effort_limit",
    ],
    "velocity_limits": [
        "velocity_limits",
        "velocity_limit",
        "dof_velocity_limits",
        "control.velocity_limits",
    ],
    "joint_limits": [
        "joint_limits",
        "dof_limits",
        "dof_pos_limits",
        "position_limits",
    ],
    "joint_signs": [
        "joint_signs",
        "dof_signs",
        "joint_directions",
        "motor_directions",
    ],
    "dt": [
        "dt",
        "step_dt",
        "sim.dt",
        "control.dt",
        "policy.dt",
    ],
    "decimation": [
        "decimation",
        "control.decimation",
        "policy.decimation",
    ],
}

_REGEX_META = set(".^$+[]{}()|")
_GLOB_META = set("*?")


def _load_mapping(path: Path) -> dict[str, Any]:
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file '{file_path}' must contain a mapping object")
    return data


def _lookup_path(data: dict[str, Any], key_path: str) -> tuple[bool, Any]:
    if key_path in data:
        return (True, data[key_path])
    if "." not in key_path:
        return (False, None)
    cur: Any = data
    for part in key_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return (False, None)
    return (True, cur)


def _extract_field(
    data: dict[str, Any],
    canonical: str,
    field_map: dict[str, str] | None,
) -> Any:
    candidates: list[str] = []
    if field_map and canonical in field_map:
        candidates.append(field_map[canonical])
    candidates.extend(_CANONICAL_ALIASES.get(canonical, [canonical]))
    for cand in candidates:
        found, value = _lookup_path(data, cand)
        if found and value is not None:
            return value
    return None


def _is_pattern_key(key: str) -> bool:
    return any(ch in _REGEX_META or ch in _GLOB_META for ch in key)


def _match_pattern(pattern: str, candidate: str) -> bool:
    # Distinguish regexes (e.g. ".*_hip_.*") from shell globs (e.g. "*_hip_*").
    if any(ch in _REGEX_META for ch in pattern):
        try:
            return re.fullmatch(pattern, candidate) is not None
        except re.error:
            return False
    return fnmatch.fnmatchcase(candidate, pattern)


def _expand_joint_map(
    raw: Any,
    joint_order: list[str],
    cast_fn: Callable[[Any], _T],
) -> dict[str, _T]:
    if raw is None:
        return {}
    if isinstance(raw, (int, float)):
        val = cast_fn(raw)
        return {j: val for j in joint_order}
    if isinstance(raw, (list, tuple)):
        return {j: cast_fn(v) for j, v in zip(joint_order, raw)}
    if isinstance(raw, dict):
        result: dict[str, _T] = {}
        exact_entries: dict[str, Any] = {}
        pattern_entries: list[tuple[str, Any]] = []
        joint_set = set(joint_order)

        for k, v in raw.items():
            ks = str(k)
            if ks not in joint_set and _is_pattern_key(ks):
                pattern_entries.append((ks, v))
            else:
                exact_entries[ks] = v

        # Pass 1: expand regex/wildcard patterns against known joint_order.
        if joint_order:
            for pattern, v in pattern_entries:
                val = cast_fn(v)
                for jname in joint_order:
                    if _match_pattern(pattern, jname):
                        result[jname] = val

        # Pass 2: exact keys always take precedence over pattern matches.
        for ks, v in exact_entries.items():
            result[ks] = cast_fn(v)

        return result
    return {}


def _cast_limit_pair(value: Any) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return (float(value[0]), float(value[1]))
    if isinstance(value, dict) and "lower" in value and "upper" in value:
        return (float(value["lower"]), float(value["upper"]))
    raise ValueError(f"Expected 2-element limit pair, got {value!r}")


def _detect_framework_hint(data: dict[str, Any]) -> str:
    explicit = data.get("framework_hint") or data.get("framework")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if "init_state" in data or "control" in data:
        return "legged_gym"
    if "stiffness" in data or "default_joint_pos" in data:
        return "isaac_lab"
    if "p_gains" in data or "kps" in data or "mujoco" in data:
        return "mujoco_deploy"
    return "canonical"


def load_rl_config(path: Path, field_map: dict[str, str] | None = None) -> RlPolicySpec:
    """Load and normalize an RL policy deployment config (YAML or JSON)."""
    cfg_path = Path(path).resolve()
    data = _load_mapping(cfg_path)

    raw_joint_order = _extract_field(data, "joint_order", field_map)
    joint_order = [str(j) for j in raw_joint_order] if isinstance(raw_joint_order, (list, tuple)) else []

    raw_default_pos = _extract_field(data, "default_joint_pos", field_map)
    if not joint_order and isinstance(raw_default_pos, dict):
        inferred = [str(k) for k in raw_default_pos.keys() if not _is_pattern_key(str(k))]
        if len(inferred) == len(raw_default_pos):
            joint_order = inferred

    raw_dt = _extract_field(data, "dt", field_map)
    raw_decimation = _extract_field(data, "decimation", field_map)

    return RlPolicySpec(
        source_path=str(cfg_path),
        framework_hint=_detect_framework_hint(data),
        joint_order=joint_order,
        default_joint_pos=_expand_joint_map(raw_default_pos, joint_order, float),
        kp=_expand_joint_map(_extract_field(data, "kp", field_map), joint_order, float),
        kd=_expand_joint_map(_extract_field(data, "kd", field_map), joint_order, float),
        action_scale=_expand_joint_map(_extract_field(data, "action_scale", field_map), joint_order, float),
        torque_limits=_expand_joint_map(_extract_field(data, "torque_limits", field_map), joint_order, float),
        velocity_limits=_expand_joint_map(_extract_field(data, "velocity_limits", field_map), joint_order, float),
        joint_limits=_expand_joint_map(
            _extract_field(data, "joint_limits", field_map), joint_order, _cast_limit_pair
        ),
        joint_signs=_expand_joint_map(_extract_field(data, "joint_signs", field_map), joint_order, int),
        dt=float(raw_dt) if raw_dt is not None else None,
        decimation=int(raw_decimation) if raw_decimation is not None else None,
    )


def _load_can_mapping_impl(
    path: Path,
    visited: set[Path],
) -> tuple[list[CanBusConfig], list[MotorCanConfig]]:
    cfg_path = Path(path).resolve()
    if cfg_path in visited:
        raise ValueError(f"Circular can_mapping reference detected: {cfg_path}")
    visited.add(cfg_path)

    data = _load_mapping(cfg_path)
    raw_buses = data.get("can_buses")
    if raw_buses is None:
        raw_buses = data.get("buses")
    raw_motors = data.get("motors")
    if raw_motors is None:
        raw_motors = data.get("motor_mappings")

    buses = [CanBusConfig.model_validate(item) for item in (raw_buses or [])]
    motors = [MotorCanConfig.model_validate(item) for item in (raw_motors or [])]

    if not buses and not motors:
        ref = data.get("can_mapping")
        if isinstance(ref, str) and ref.strip():
            ref_path = Path(ref.strip())
            if not ref_path.is_absolute():
                ref_path = (cfg_path.parent / ref_path).resolve()
            if ref_path.exists():
                return _load_can_mapping_impl(ref_path, visited)

    return (buses, motors)


def load_can_mapping(path: Path) -> tuple[list[CanBusConfig], list[MotorCanConfig]]:
    """Load CAN bus and motor mapping tables from a standalone CAN config or robot_profile.yaml."""
    return _load_can_mapping_impl(Path(path), set())
