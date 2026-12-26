"""Cross-source sim2real consistency audit (URDF vs MJCF vs RL vs CAN).

Index map convention
--------------------
For any ordered pair of sources ``(src, dst)``, ``index_maps[f"{src}_to_{dst}"]``
is a list ``m`` of length ``len(dst_joints)`` such that::

    dst_vec[i] = src_vec[m[i]]

where ``m[i] == -1`` indicates that ``dst_joints[i]`` is missing from ``src``.
For example, if all entries of ``index_maps["urdf_to_rl"]`` are non-negative::

    rl_vec = [urdf_vec[idx] for idx in index_maps["urdf_to_rl"]]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from robokit.core.profile import infer_wheel_joints
from robokit.core.schema import (
    CanBusConfig,
    CheckIssue,
    JointAlignmentRow,
    MotorCanConfig,
    RlPolicySpec,
    RobotModel,
    RobotProfile,
    RuleOverride,
    Severity,
    Sim2RealReport,
)


def _get_rule_override(
    profile: RobotProfile | None, rule_id: str
) -> RuleOverride | None:
    if profile is None:
        return None
    return profile.rules.get(rule_id)


def _rule_threshold(
    profile: RobotProfile | None, rule_id: str, default: float
) -> float:
    override = _get_rule_override(profile, rule_id)
    if override is not None and override.threshold is not None:
        return float(override.threshold)
    return default


def _resolve_issue(
    profile: RobotProfile | None,
    rule_id: str,
    default_severity: Severity,
    category: str,
    message: str,
    *,
    target: str | None = None,
    target_type: str | None = None,
    suggestion: str | None = None,
    details: dict[str, Any] | None = None,
) -> CheckIssue | None:
    override = _get_rule_override(profile, rule_id)
    severity = default_severity
    if override is not None and override.severity is not None:
        if override.severity == "ignore":
            return None
        severity = Severity(override.severity)
    return CheckIssue(
        rule_id=rule_id,
        severity=severity,
        category=category,
        target=target,
        target_type=target_type,  # type: ignore[arg-type]
        message=message,
        suggestion=suggestion,
        details=details or {},
    )


def _rl_joint_order(rl_config: RlPolicySpec) -> list[str]:
    if rl_config.joint_order:
        return list(rl_config.joint_order)
    ordered: list[str] = []
    seen: set[str] = set()
    for mapping in (
        rl_config.default_joint_pos,
        rl_config.kp,
        rl_config.kd,
        rl_config.action_scale,
        rl_config.torque_limits,
        rl_config.velocity_limits,
        rl_config.joint_limits,
        rl_config.joint_signs,
    ):
        for key in mapping:
            if key not in seen:
                seen.add(key)
                ordered.append(key)
    return ordered


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _build_index_maps(source_orders: dict[str, list[str]]) -> dict[str, list[int]]:
    """Build ``src_to_dst`` index maps where ``dst_vec[i] = src_vec[m[i]]``.

    Missing joints in ``src`` map to ``-1``.
    """
    names = [name for name, order in source_orders.items() if order]
    index_maps: dict[str, list[int]] = {}
    for src in names:
        src_order = source_orders[src]
        src_idx = {joint: idx for idx, joint in enumerate(src_order)}
        src_set = set(src_idx)
        for dst in names:
            if src == dst:
                continue
            dst_order = source_orders[dst]
            if not src_set.intersection(dst_order):
                continue
            index_maps[f"{src}_to_{dst}"] = [src_idx.get(j, -1) for j in dst_order]
    return index_maps


def _collect_wheel_joints(
    urdf: RobotModel | None,
    mjcf: RobotModel | None,
    profile: RobotProfile | None,
) -> set[str]:
    wheels: set[str] = set()
    if profile is not None and profile.wheel_joints:
        wheels.update(profile.wheel_joints)
    if urdf is not None:
        wheels.update(infer_wheel_joints(urdf))
    if mjcf is not None:
        wheels.update(infer_wheel_joints(mjcf))
    return wheels


def _pick_reference_limits(
    joint: str,
    urdf: RobotModel | None,
    mjcf: RobotModel | None,
    rl_config: RlPolicySpec | None,
) -> tuple[bool, float | None, float | None, str | None]:
    """Return ``(is_continuous, lower, upper, limit_source)``."""
    if urdf is not None and joint in urdf.joints:
        uj = urdf.joints[joint]
        if uj.joint_type == "continuous":
            return True, None, None, "urdf"
        if uj.limit is not None and (
            uj.limit.lower is not None or uj.limit.upper is not None
        ):
            return False, uj.limit.lower, uj.limit.upper, "urdf"

    if mjcf is not None and joint in mjcf.joints:
        mj = mjcf.joints[joint]
        if mj.joint_type == "continuous":
            return True, None, None, "mjcf"
        if mj.limit is not None and (
            mj.limit.lower is not None or mj.limit.upper is not None
        ):
            return False, mj.limit.lower, mj.limit.upper, "mjcf"

    if rl_config is not None and joint in rl_config.joint_limits:
        low, high = rl_config.joint_limits[joint]
        return False, float(low), float(high), "rl"

    return False, None, None, None


def _pick_default_pos(
    joint: str,
    rl_config: RlPolicySpec | None,
    profile: RobotProfile | None,
) -> float | None:
    if rl_config is not None and joint in rl_config.default_joint_pos:
        return float(rl_config.default_joint_pos[joint])
    if profile is not None and "stand" in profile.poses:
        stand_pose = profile.poses["stand"]
        if joint in stand_pose:
            return float(stand_pose[joint])
    return None


def _infer_robot_name(
    urdf: RobotModel | None,
    mjcf: RobotModel | None,
    profile: RobotProfile | None,
) -> str:
    if profile is not None and profile.name:
        return profile.name
    if urdf is not None and urdf.name:
        return urdf.name
    if mjcf is not None and mjcf.name:
        return mjcf.name
    return "robot"


def _add_row_status(
    statuses: dict[str, str], joint: str, severity: Severity
) -> None:
    if joint not in statuses:
        return
    if severity == Severity.ERROR:
        statuses[joint] = "error"
    elif severity == Severity.WARN and statuses[joint] != "error":
        statuses[joint] = "warn"


def run_sim2real_audit(
    urdf: RobotModel | None = None,
    mjcf: RobotModel | None = None,
    rl_config: RlPolicySpec | None = None,
    can_buses: list[CanBusConfig] | None = None,
    motors: list[MotorCanConfig] | None = None,
    profile: RobotProfile | None = None,
) -> Sim2RealReport:
    """Audit joint alignment, limits, gains, axis signs, and CAN mapping across sources."""
    if profile is not None:
        if can_buses is None:
            can_buses = list(profile.can_buses)
        if motors is None:
            motors = list(profile.motors)

    buses = list(can_buses) if can_buses is not None else []
    motor_list = list(motors) if motors is not None else []
    can_present = bool(buses) or bool(motor_list)

    sources_present: list[str] = []
    if urdf is not None:
        sources_present.append("urdf")
    if mjcf is not None:
        sources_present.append("mjcf")
    if rl_config is not None:
        sources_present.append("rl")
    if can_present:
        sources_present.append("can")

    source_orders: dict[str, list[str]] = {}
    if urdf is not None:
        source_orders["urdf"] = list(urdf.joint_order)
    if mjcf is not None:
        source_orders["mjcf"] = list(mjcf.joint_order)
    if rl_config is not None:
        source_orders["rl"] = _rl_joint_order(rl_config)
    if motor_list:
        source_orders["can"] = _dedupe_preserve_order([m.joint for m in motor_list])

    union_joints: list[str] = []
    seen_union: set[str] = set()
    for src in ("urdf", "mjcf", "rl", "can"):
        for j in source_orders.get(src, []):
            if j not in seen_union:
                seen_union.add(j)
                union_joints.append(j)

    source_idx_maps: dict[str, dict[str, int]] = {
        src: {j: idx for idx, j in enumerate(order)}
        for src, order in source_orders.items()
    }
    index_maps = _build_index_maps(source_orders)
    wheel_joints = _collect_wheel_joints(urdf, mjcf, profile)

    issues: list[CheckIssue] = []

    # 1. JOINT_MISSING_IN_SOURCE
    comparable_sources = [src for src in ("urdf", "mjcf", "rl", "can") if source_orders.get(src)]
    if len(comparable_sources) >= 2:
        for joint in union_joints:
            missing_in = [
                src for src in comparable_sources if joint not in source_idx_maps[src]
            ]
            if missing_in:
                present_in = [
                    src for src in comparable_sources if joint in source_idx_maps[src]
                ]
                issue = _resolve_issue(
                    profile,
                    "JOINT_MISSING_IN_SOURCE",
                    Severity.ERROR,
                    "alignment",
                    f"Joint '{joint}' is present in {present_in} but missing in {missing_in}.",
                    target=joint,
                    target_type="joint",
                    suggestion="Ensure every movable joint appears consistently in all sources.",
                    details={
                        "joint": joint,
                        "present_in": present_in,
                        "missing_in": missing_in,
                    },
                )
                if issue is not None:
                    issues.append(issue)

    # 2. JOINT_ORDER_MISMATCH
    if len(comparable_sources) >= 2:
        ref_src = comparable_sources[0]
        ref_order = source_orders[ref_src]
        ref_set = set(ref_order)
        for other_src in comparable_sources[1:]:
            other_order = source_orders[other_src]
            other_set = set(other_order)
            common_in_ref = [j for j in ref_order if j in other_set]
            common_in_other = [j for j in other_order if j in ref_set]
            if common_in_ref != common_in_other:
                mismatched_joints = [
                    j
                    for j_ref, j_oth in zip(common_in_ref, common_in_other)
                    if j_ref != j_oth
                    for j in (j_ref,)
                ]
                issue = _resolve_issue(
                    profile,
                    "JOINT_ORDER_MISMATCH",
                    Severity.WARN,
                    "alignment",
                    (
                        f"Joint order mismatch between '{ref_src}' and '{other_src}'. "
                        f"Use index_maps['{ref_src}_to_{other_src}'] to remap safely."
                    ),
                    target=f"{ref_src}<->{other_src}",
                    target_type="config",
                    suggestion=(
                        f"Reorder '{other_src}' to match '{ref_src}', or apply "
                        f"index_maps['{ref_src}_to_{other_src}'] in deployment code."
                    ),
                    details={
                        "reference_source": ref_src,
                        "source": other_src,
                        "ref_order": common_in_ref,
                        "actual_order": common_in_other,
                        "joints": mismatched_joints,
                    },
                )
                if issue is not None:
                    issues.append(issue)

    axis_dot_min = _rule_threshold(profile, "JOINT_AXIS_OR_SIGN_CONFLICT", 0.999)
    limit_tol = _rule_threshold(profile, "LIMIT_MISMATCH_URDF_MJCF", 1e-3)
    margin_tol = _rule_threshold(profile, "DEFAULT_POS_LOW_MARGIN", 0.05)
    effort_tol = _rule_threshold(profile, "EFFORT_LIMIT_EXCEEDED", 1e-3)

    # 3. URDF vs MJCF joint type, axis, and limits checks
    if urdf is not None and mjcf is not None:
        common_urdf_mjcf = [j for j in urdf.joint_order if j in mjcf.joints]
        for joint in common_urdf_mjcf:
            uj = urdf.joints[joint]
            mj = mjcf.joints[joint]

            if uj.joint_type != mj.joint_type:
                issue = _resolve_issue(
                    profile,
                    "JOINT_TYPE_MISMATCH",
                    Severity.ERROR,
                    "alignment",
                    (
                        f"Joint '{joint}' type mismatch: URDF is '{uj.joint_type}' "
                        f"but MJCF is '{mj.joint_type}'."
                    ),
                    target=joint,
                    target_type="joint",
                    suggestion="Align URDF joint type and MJCF limited attribute (continuous <-> limited='false').",
                    details={
                        "joint": joint,
                        "urdf_type": uj.joint_type,
                        "mjcf_type": mj.joint_type,
                    },
                )
                if issue is not None:
                    issues.append(issue)

            ua = np.array(uj.axis, dtype=float)
            ma = np.array(mj.axis, dtype=float)
            un = float(np.linalg.norm(ua))
            mn = float(np.linalg.norm(ma))
            if un < 1e-9 or mn < 1e-9:
                dot = 0.0
                axis_bad = True
            else:
                dot = float(np.dot(ua / un, ma / mn))
                axis_bad = dot < axis_dot_min
            if axis_bad:
                issue = _resolve_issue(
                    profile,
                    "JOINT_AXIS_OR_SIGN_CONFLICT",
                    Severity.ERROR,
                    "alignment",
                    (
                        f"Joint '{joint}' axis conflict between URDF {tuple(uj.axis)} and "
                        f"MJCF {tuple(mj.axis)} (dot={dot:.5f} < {axis_dot_min})."
                    ),
                    target=joint,
                    target_type="joint",
                    suggestion="Align URDF and MJCF joint axis vectors and signs.",
                    details={
                        "joint": joint,
                        "urdf_axis": list(uj.axis),
                        "mjcf_axis": list(mj.axis),
                        "dot": dot,
                        "threshold": axis_dot_min,
                    },
                )
                if issue is not None:
                    issues.append(issue)

            if uj.joint_type != "continuous" and mj.joint_type != "continuous":
                ul = uj.limit.lower if uj.limit else None
                uu = uj.limit.upper if uj.limit else None
                ml = mj.limit.lower if mj.limit else None
                mu = mj.limit.upper if mj.limit else None
                diffs: list[str] = []
                if (ul is None) != (ml is None):
                    diffs.append(f"lower ({ul} vs {ml})")
                elif ul is not None and ml is not None and abs(float(ul) - float(ml)) > limit_tol:
                    diffs.append(f"lower ({ul:.5g} vs {ml:.5g})")
                if (uu is None) != (mu is None):
                    diffs.append(f"upper ({uu} vs {mu})")
                elif uu is not None and mu is not None and abs(float(uu) - float(mu)) > limit_tol:
                    diffs.append(f"upper ({uu:.5g} vs {mu:.5g})")
                if diffs:
                    issue = _resolve_issue(
                        profile,
                        "LIMIT_MISMATCH_URDF_MJCF",
                        Severity.WARN,
                        "limits",
                        (
                            f"Joint '{joint}' limit mismatch between URDF and MJCF: "
                            + ", ".join(diffs)
                            + "."
                        ),
                        target=joint,
                        target_type="joint",
                        suggestion="Sync URDF <limit lower/upper> with MJCF <joint range>.",
                        details={
                            "joint": joint,
                            "urdf_limits": [ul, uu],
                            "mjcf_limits": [ml, mu],
                            "threshold": limit_tol,
                        },
                    )
                    if issue is not None:
                        issues.append(issue)

    # 4. RL signs, default_pos limits/margins, effort limits, PD gains
    if rl_config is not None:
        for joint, sign in rl_config.joint_signs.items():
            if sign not in (-1, 1):
                issue = _resolve_issue(
                    profile,
                    "JOINT_AXIS_OR_SIGN_CONFLICT",
                    Severity.ERROR,
                    "alignment",
                    f"RL joint_signs['{joint}']={sign} is invalid; must be -1 or 1.",
                    target=joint,
                    target_type="joint",
                    suggestion="Set joint sign to either 1 or -1.",
                    details={"joint": joint, "rl_sign": sign},
                )
                if issue is not None:
                    issues.append(issue)

        for joint in source_orders.get("rl", []):
            if joint in rl_config.default_joint_pos:
                pos = float(rl_config.default_joint_pos[joint])
                is_cont, low, high, lim_src = _pick_reference_limits(
                    joint, urdf, mjcf, rl_config
                )
                if not is_cont:
                    out_of_limits = (
                        (low is not None and pos < float(low))
                        or (high is not None and pos > float(high))
                    )
                    if out_of_limits:
                        issue = _resolve_issue(
                            profile,
                            "DEFAULT_POS_OUT_OF_LIMITS",
                            Severity.ERROR,
                            "limits",
                            (
                                f"Joint '{joint}' default_pos={pos:.4f} is outside "
                                f"{lim_src} limits [{low}, {high}]."
                            ),
                            target=joint,
                            target_type="joint",
                            suggestion="Adjust default_joint_pos to lie strictly within joint limits.",
                            details={
                                "joint": joint,
                                "default_pos": pos,
                                "lower": low,
                                "upper": high,
                                "limit_source": lim_src,
                            },
                        )
                        if issue is not None:
                            issues.append(issue)
                    else:
                        low_margin = low is not None and (pos - float(low)) < margin_tol
                        high_margin = high is not None and (float(high) - pos) < margin_tol
                        if low_margin or high_margin:
                            margin = min(
                                [
                                    d
                                    for d in (
                                        (pos - float(low)) if low is not None else None,
                                        (float(high) - pos) if high is not None else None,
                                    )
                                    if d is not None
                                ]
                            )
                            issue = _resolve_issue(
                                profile,
                                "DEFAULT_POS_LOW_MARGIN",
                                Severity.WARN,
                                "limits",
                                (
                                    f"Joint '{joint}' default_pos={pos:.4f} is within "
                                    f"{margin:.4f} rad (< {margin_tol:.4f} rad) of {lim_src} "
                                    f"limits [{low}, {high}]."
                                ),
                                target=joint,
                                target_type="joint",
                                suggestion="Leave more margin from joint hard stops at the default pose.",
                                details={
                                    "joint": joint,
                                    "default_pos": pos,
                                    "lower": low,
                                    "upper": high,
                                    "margin": margin,
                                    "threshold": margin_tol,
                                    "limit_source": lim_src,
                                },
                            )
                            if issue is not None:
                                issues.append(issue)

            # RL effort limit check
            if joint in rl_config.torque_limits:
                rl_eff = float(rl_config.torque_limits[joint])
                _check_effort_against_models(
                    joint, rl_eff, "rl", urdf, mjcf, effort_tol, profile, issues
                )

            # PD gain checks
            kp = rl_config.kp.get(joint)
            kd = rl_config.kd.get(joint)
            if kp is not None and kp < 0.0:
                issue = _resolve_issue(
                    profile,
                    "PD_GAIN_INVALID",
                    Severity.ERROR,
                    "control",
                    f"Joint '{joint}' has negative kp ({kp}).",
                    target=joint,
                    target_type="joint",
                    suggestion="Set kp >= 0.",
                    details={"joint": joint, "kp": kp, "kd": kd},
                )
                if issue is not None:
                    issues.append(issue)
            if kd is not None and kd < 0.0:
                issue = _resolve_issue(
                    profile,
                    "PD_GAIN_INVALID",
                    Severity.ERROR,
                    "control",
                    f"Joint '{joint}' has negative kd ({kd}).",
                    target=joint,
                    target_type="joint",
                    suggestion="Set kd >= 0.",
                    details={"joint": joint, "kp": kp, "kd": kd},
                )
                if issue is not None:
                    issues.append(issue)

            if joint in wheel_joints:
                if kp is not None and abs(float(kp)) > 1e-9:
                    issue = _resolve_issue(
                        profile,
                        "PD_GAIN_INVALID",
                        Severity.WARN,
                        "control",
                        f"Velocity-controlled wheel joint '{joint}' has nonzero kp ({kp}).",
                        target=joint,
                        target_type="joint",
                        suggestion="Set kp=0.0 for continuous velocity-controlled wheels.",
                        details={"joint": joint, "kp": kp, "kd": kd, "is_wheel": True},
                    )
                    if issue is not None:
                        issues.append(issue)
            else:
                if kp is None or kd is None:
                    missing_fields = [
                        name
                        for name, val in (("kp", kp), ("kd", kd))
                        if val is None
                    ]
                    issue = _resolve_issue(
                        profile,
                        "PD_GAIN_INVALID",
                        Severity.WARN,
                        "control",
                        (
                            f"Position-controlled joint '{joint}' is missing PD gain(s): "
                            f"{missing_fields}."
                        ),
                        target=joint,
                        target_type="joint",
                        suggestion="Provide explicit kp and kd for every position-controlled joint.",
                        details={
                            "joint": joint,
                            "missing": missing_fields,
                            "kp": kp,
                            "kd": kd,
                        },
                    )
                    if issue is not None:
                        issues.append(issue)

    # 5. MJCF actuator negative kp/kd check (when present)
    if mjcf is not None:
        for act_name, act in mjcf.actuators.items():
            act_joint = act.get("joint")
            for gain_key in ("kp", "kd"):
                gain_val = act.get(gain_key)
                if gain_val is not None and float(gain_val) < 0.0:
                    issue = _resolve_issue(
                        profile,
                        "PD_GAIN_INVALID",
                        Severity.ERROR,
                        "control",
                        f"MJCF actuator '{act_name}' (joint '{act_joint}') has negative {gain_key} ({gain_val}).",
                        target=str(act_joint or act_name),
                        target_type="joint" if act_joint else "config",
                        details={"joint": act_joint, "actuator": act_name, gain_key: gain_val},
                    )
                    if issue is not None:
                        issues.append(issue)

    # 6. CAN bus, ID collisions, direction, torque limits, safe_init_window
    defined_buses = {b.interface for b in buses}
    seen_motor_ids: dict[tuple[str, int], str] = {}
    seen_feedback_ids: dict[tuple[str, int], str] = {}

    for motor in motor_list:
        if motor.bus not in defined_buses:
            issue = _resolve_issue(
                profile,
                "CAN_BUS_UNDEFINED",
                Severity.ERROR,
                "can",
                f"Motor for joint '{motor.joint}' references undefined CAN bus '{motor.bus}'.",
                target=motor.joint,
                target_type="motor",
                suggestion=f"Add interface '{motor.bus}' to can_buses.",
                details={
                    "joint": motor.joint,
                    "bus": motor.bus,
                    "defined_buses": sorted(defined_buses),
                },
            )
            if issue is not None:
                issues.append(issue)

        motor_key = (motor.bus, int(motor.motor_id))
        if motor_key in seen_motor_ids:
            other_joint = seen_motor_ids[motor_key]
            issue = _resolve_issue(
                profile,
                "CAN_ID_COLLISION",
                Severity.ERROR,
                "can",
                (
                    f"Duplicate CAN motor_id {motor.motor_id} on bus '{motor.bus}' "
                    f"between joints '{other_joint}' and '{motor.joint}'."
                ),
                target=f"{motor.bus}:{motor.motor_id}",
                target_type="motor",
                suggestion="Assign unique motor_id values per CAN bus.",
                details={
                    "bus": motor.bus,
                    "id_type": "motor_id",
                    "id": motor.motor_id,
                    "joints": [other_joint, motor.joint],
                },
            )
            if issue is not None:
                issues.append(issue)
        else:
            seen_motor_ids[motor_key] = motor.joint

        if motor.feedback_id is not None:
            fb_key = (motor.bus, int(motor.feedback_id))
            if fb_key in seen_feedback_ids:
                other_joint = seen_feedback_ids[fb_key]
                issue = _resolve_issue(
                    profile,
                    "CAN_ID_COLLISION",
                    Severity.ERROR,
                    "can",
                    (
                        f"Duplicate CAN feedback_id {motor.feedback_id} on bus '{motor.bus}' "
                        f"between joints '{other_joint}' and '{motor.joint}'."
                    ),
                    target=f"{motor.bus}:{motor.feedback_id}",
                    target_type="motor",
                    suggestion="Assign unique feedback_id values per CAN bus.",
                    details={
                        "bus": motor.bus,
                        "id_type": "feedback_id",
                        "id": motor.feedback_id,
                        "joints": [other_joint, motor.joint],
                    },
                )
                if issue is not None:
                    issues.append(issue)
            else:
                seen_feedback_ids[fb_key] = motor.joint

        if motor.direction not in (-1, 1):
            issue = _resolve_issue(
                profile,
                "JOINT_AXIS_OR_SIGN_CONFLICT",
                Severity.ERROR,
                "can",
                f"Motor for joint '{motor.joint}' has invalid direction ({motor.direction}); must be -1 or 1.",
                target=motor.joint,
                target_type="motor",
                suggestion="Set motor direction to either 1 or -1.",
                details={"joint": motor.joint, "direction": motor.direction},
            )
            if issue is not None:
                issues.append(issue)

        if motor.torque_limit is not None:
            _check_effort_against_models(
                motor.joint,
                float(motor.torque_limit),
                "can",
                urdf,
                mjcf,
                effort_tol,
                profile,
                issues,
            )

        if motor.safe_init_window is not None:
            low, high = float(motor.safe_init_window[0]), float(motor.safe_init_window[1])
            if low >= high:
                issue = _resolve_issue(
                    profile,
                    "SAFE_INIT_WINDOW_INVALID",
                    Severity.ERROR,
                    "safety",
                    f"Motor '{motor.joint}' has invalid safe_init_window [{low}, {high}] (low >= high).",
                    target=motor.joint,
                    target_type="motor",
                    suggestion="Ensure safe_init_window low < high.",
                    details={
                        "joint": motor.joint,
                        "safe_init_window": [low, high],
                    },
                )
                if issue is not None:
                    issues.append(issue)
            else:
                default_pos = _pick_default_pos(motor.joint, rl_config, profile)
                if default_pos is not None and (default_pos < low or default_pos > high):
                    issue = _resolve_issue(
                        profile,
                        "SAFE_INIT_WINDOW_INVALID",
                        Severity.ERROR,
                        "safety",
                        (
                            f"Joint '{motor.joint}' default_pos={default_pos:.4f} is outside "
                            f"safe_init_window [{low}, {high}]."
                        ),
                        target=motor.joint,
                        target_type="motor",
                        suggestion="Adjust safe_init_window or default_pos so startup pose stays safe.",
                        details={
                            "joint": motor.joint,
                            "default_pos": default_pos,
                            "safe_init_window": [low, high],
                        },
                    )
                    if issue is not None:
                        issues.append(issue)

    # Compute per-row statuses
    row_statuses: dict[str, str] = {joint: "ok" for joint in union_joints}
    for issue in issues:
        if issue.target in row_statuses:
            _add_row_status(row_statuses, issue.target, issue.severity)
        detail_joint = issue.details.get("joint")
        if isinstance(detail_joint, str):
            _add_row_status(row_statuses, detail_joint, issue.severity)
        detail_joints = issue.details.get("joints")
        if isinstance(detail_joints, list):
            for j in detail_joints:
                if isinstance(j, str):
                    _add_row_status(row_statuses, j, issue.severity)

    motor_by_joint: dict[str, MotorCanConfig] = {}
    for m in motor_list:
        motor_by_joint.setdefault(m.joint, m)

    alignment_table: list[JointAlignmentRow] = []
    for joint in union_joints:
        uj = urdf.joints.get(joint) if urdf is not None else None
        mj = mjcf.joints.get(joint) if mjcf is not None else None
        motor = motor_by_joint.get(joint)
        alignment_table.append(
            JointAlignmentRow(
                joint=joint,
                urdf_idx=source_idx_maps.get("urdf", {}).get(joint),
                mjcf_idx=source_idx_maps.get("mjcf", {}).get(joint),
                rl_idx=source_idx_maps.get("rl", {}).get(joint),
                can_idx=source_idx_maps.get("can", {}).get(joint),
                urdf_type=uj.joint_type if uj is not None else None,
                mjcf_type=mj.joint_type if mj is not None else None,
                default_pos=_pick_default_pos(joint, rl_config, profile),
                urdf_limits=(
                    (uj.limit.lower, uj.limit.upper)
                    if uj is not None and uj.limit is not None
                    else None
                ),
                mjcf_limits=(
                    (mj.limit.lower, mj.limit.upper)
                    if mj is not None and mj.limit is not None
                    else None
                ),
                kp=(
                    float(rl_config.kp[joint])
                    if rl_config is not None and joint in rl_config.kp
                    else None
                ),
                kd=(
                    float(rl_config.kd[joint])
                    if rl_config is not None and joint in rl_config.kd
                    else None
                ),
                can_bus=motor.bus if motor is not None else None,
                can_id=motor.motor_id if motor is not None else None,
                direction=motor.direction if motor is not None else None,
                status=row_statuses[joint],  # type: ignore[arg-type]
            )
        )

    summary = {"error": 0, "warn": 0, "info": 0}
    for issue in issues:
        if issue.severity == Severity.ERROR:
            summary["error"] += 1
        elif issue.severity == Severity.WARN:
            summary["warn"] += 1
        elif issue.severity == Severity.INFO:
            summary["info"] += 1

    return Sim2RealReport(
        robot_name=_infer_robot_name(urdf, mjcf, profile),
        sources_present=sources_present,
        alignment_table=alignment_table,
        index_maps=index_maps,
        issues=issues,
        summary=summary,
        passed=(summary["error"] == 0),
    )


def _check_effort_against_models(
    joint: str,
    effort_value: float,
    source_name: str,
    urdf: RobotModel | None,
    mjcf: RobotModel | None,
    tol: float,
    profile: RobotProfile | None,
    issues: list[CheckIssue],
) -> None:
    refs: list[tuple[str, float]] = []
    if urdf is not None and joint in urdf.joints:
        lim = urdf.joints[joint].limit
        if lim is not None and lim.effort is not None:
            refs.append(("urdf", float(lim.effort)))
    if mjcf is not None and joint in mjcf.joints:
        lim = mjcf.joints[joint].limit
        if lim is not None and lim.effort is not None:
            refs.append(("mjcf", float(lim.effort)))

    for ref_src, ref_eff in refs:
        if effort_value > ref_eff + tol:
            issue = _resolve_issue(
                profile,
                "EFFORT_LIMIT_EXCEEDED",
                Severity.WARN,
                "limits",
                (
                    f"Joint '{joint}' {source_name} torque limit ({effort_value:.4g} Nm) "
                    f"exceeds {ref_src} effort limit ({ref_eff:.4g} Nm)."
                ),
                target=joint,
                target_type="joint",
                suggestion=f"Clamp {source_name} torque limit to <= {ref_eff:.4g} Nm.",
                details={
                    "joint": joint,
                    "source": source_name,
                    "effort": effort_value,
                    "reference_source": ref_src,
                    "reference_effort": ref_eff,
                    "threshold": tol,
                },
            )
            if issue is not None:
                issues.append(issue)
            break
