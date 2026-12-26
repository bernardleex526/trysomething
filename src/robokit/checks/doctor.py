"""URDF / MJCF robot description diagnostics (Tool 1 doctor checks)."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from robokit.core.math3d import analyze_inertia, compute_fk
from robokit.core.profile import (
    infer_module_groups,
    infer_symmetry_pairs,
    infer_wheel_joints,
)
from robokit.core.schema import (
    CheckIssue,
    DoctorReport,
    JointModel,
    LinkModel,
    ModuleMassSummary,
    RobotModel,
    RobotProfile,
    RuleOverride,
    Severity,
    SymmetryPair,
)

_AXIS_INDEX: dict[str, int] = {"x": 0, "y": 1, "z": 2}


def _get_rule_override(
    profile: RobotProfile | None, rule_id: str
) -> RuleOverride | None:
    if profile is None:
        return None
    return profile.rules.get(rule_id)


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


def _rule_threshold(
    profile: RobotProfile | None, rule_id: str, default: float
) -> float:
    override = _get_rule_override(profile, rule_id)
    if override is not None and override.threshold is not None:
        return float(override.threshold)
    return default


def _is_ignored(profile: RobotProfile | None, rule_id: str) -> bool:
    override = _get_rule_override(profile, rule_id)
    return override is not None and override.severity == "ignore"


def _has_geometry(link: LinkModel) -> bool:
    return bool(link.visuals) or bool(link.collisions)


def _is_all_zero_inertia(link: LinkModel) -> bool:
    if link.inertial is None:
        return True
    it = link.inertial.inertia
    return (
        it.ixx == 0.0
        and it.ixy == 0.0
        and it.ixz == 0.0
        and it.iyy == 0.0
        and it.iyz == 0.0
        and it.izz == 0.0
    )


def _is_virtual_link(
    link: LinkModel, incoming_joint: JointModel | None
) -> bool:
    has_geom = _has_geometry(link)
    no_mass = link.inertial is None or link.inertial.mass == 0.0
    is_root_or_fixed = (
        incoming_joint is None or incoming_joint.joint_type == "fixed"
    )
    return (not has_geom) and no_mass and is_root_or_fixed


def _check_tree(
    model: RobotModel,
    profile: RobotProfile | None,
    issues: list[CheckIssue],
) -> None:
    if _is_ignored(profile, "TREE_DISCONNECTED"):
        return

    if model.root_link not in model.links:
        issue = _resolve_issue(
            profile,
            "TREE_DISCONNECTED",
            Severity.ERROR,
            "topology",
            f"Declared root_link '{model.root_link}' does not exist in links.",
            target=model.root_link,
            target_type="link",
            suggestion="Ensure root_link matches a defined link name.",
        )
        if issue is not None:
            issues.append(issue)

    children_map: dict[str, list[str]] = {name: [] for name in model.links}
    parent_joints_by_child: dict[str, list[JointModel]] = {}

    for joint in model.joints.values():
        if joint.parent not in model.links:
            issue = _resolve_issue(
                profile,
                "TREE_DISCONNECTED",
                Severity.ERROR,
                "topology",
                f"Joint '{joint.name}' references missing parent link '{joint.parent}'.",
                target=joint.name,
                target_type="joint",
                details={"parent": joint.parent, "child": joint.child},
            )
            if issue is not None:
                issues.append(issue)
        if joint.child not in model.links:
            issue = _resolve_issue(
                profile,
                "TREE_DISCONNECTED",
                Severity.ERROR,
                "topology",
                f"Joint '{joint.name}' references missing child link '{joint.child}'.",
                target=joint.name,
                target_type="joint",
                details={"parent": joint.parent, "child": joint.child},
            )
            if issue is not None:
                issues.append(issue)
        if joint.parent in model.links and joint.child in model.links:
            children_map[joint.parent].append(joint.child)
            parent_joints_by_child.setdefault(joint.child, []).append(joint)

    for child_name, pjoints in parent_joints_by_child.items():
        if len(pjoints) > 1:
            joint_names = [j.name for j in pjoints]
            issue = _resolve_issue(
                profile,
                "TREE_DISCONNECTED",
                Severity.ERROR,
                "topology",
                f"Link '{child_name}' has multiple parent joints: {joint_names}.",
                target=child_name,
                target_type="link",
                suggestion="A kinematic tree link may only have one parent joint.",
                details={"parent_joints": joint_names},
            )
            if issue is not None:
                issues.append(issue)

    # Detect cycles across the entire directed graph using 3-color DFS.
    # 0 = unvisited, 1 = visiting, 2 = visited
    state: dict[str, int] = {name: 0 for name in model.links}
    reported_cycles: set[str] = set()

    def _dfs(node: str) -> None:
        state[node] = 1
        for nxt in children_map.get(node, []):
            st = state.get(nxt, 0)
            if st == 1:
                if nxt not in reported_cycles:
                    reported_cycles.add(nxt)
                    issue = _resolve_issue(
                        profile,
                        "TREE_DISCONNECTED",
                        Severity.ERROR,
                        "topology",
                        f"Kinematic cycle detected involving link '{nxt}' (from '{node}').",
                        target=nxt,
                        target_type="link",
                        suggestion="Break closed kinematic loops in URDF/MJCF tree definitions.",
                        details={"from_link": node, "to_link": nxt},
                    )
                    if issue is not None:
                        issues.append(issue)
            elif st == 0:
                _dfs(nxt)
        state[node] = 2

    start_order = (
        [model.root_link] if model.root_link in model.links else []
    ) + [name for name in model.links if name != model.root_link]
    for name in start_order:
        if state[name] == 0:
            _dfs(name)

    # Check reachability from root_link for orphan links.
    reachable: set[str] = set()
    if model.root_link in model.links:
        queue: deque[str] = deque([model.root_link])
        reachable.add(model.root_link)
        while queue:
            cur = queue.popleft()
            for nxt in children_map.get(cur, []):
                if nxt not in reachable:
                    reachable.add(nxt)
                    queue.append(nxt)

    for link_name in model.links:
        if link_name not in reachable:
            issue = _resolve_issue(
                profile,
                "TREE_DISCONNECTED",
                Severity.ERROR,
                "topology",
                f"Link '{link_name}' is unreachable (orphan) from root link '{model.root_link}'.",
                target=link_name,
                target_type="link",
                suggestion=f"Connect '{link_name}' to the tree rooted at '{model.root_link}' via a joint.",
                details={"root_link": model.root_link},
            )
            if issue is not None:
                issues.append(issue)


def _check_links(
    model: RobotModel,
    profile: RobotProfile | None,
    incoming_joint: dict[str, JointModel],
    issues: list[CheckIssue],
) -> None:
    tiny_mass_threshold = _rule_threshold(profile, "MASS_ZERO_OR_NEGATIVE", 1e-4)

    for link_name, link in model.links.items():
        parent_joint = incoming_joint.get(link_name)
        has_geom = _has_geometry(link)
        virtual = _is_virtual_link(link, parent_joint)
        is_fixed_child = (
            parent_joint is not None and parent_joint.joint_type == "fixed"
        )

        # INERTIA_MISSING
        if link.inertial is None:
            if not is_fixed_child and not virtual:
                issue = _resolve_issue(
                    profile,
                    "INERTIA_MISSING",
                    Severity.WARN,
                    "inertia",
                    f"Link '{link_name}' is missing an <inertial> block.",
                    target=link_name,
                    target_type="link",
                    suggestion="Add realistic mass and inertia tensor for simulation stability.",
                )
                if issue is not None:
                    issues.append(issue)
        else:
            mass = float(link.inertial.mass)
            if not math.isfinite(mass):
                issue = _resolve_issue(
                    profile,
                    "MASS_ZERO_OR_NEGATIVE",
                    Severity.ERROR,
                    "inertia",
                    f"Link '{link_name}' has non-finite mass ({mass}).",
                    target=link_name,
                    target_type="link",
                    details={"mass": mass},
                )
                if issue is not None:
                    issues.append(issue)
            elif mass < 0.0:
                issue = _resolve_issue(
                    profile,
                    "MASS_ZERO_OR_NEGATIVE",
                    Severity.ERROR,
                    "inertia",
                    f"Link '{link_name}' has negative mass ({mass:.6g} kg).",
                    target=link_name,
                    target_type="link",
                    suggestion="Set mass to a strictly positive value.",
                    details={"mass": mass},
                )
                if issue is not None:
                    issues.append(issue)
            elif mass == 0.0:
                if not virtual:
                    issue = _resolve_issue(
                        profile,
                        "MASS_ZERO_OR_NEGATIVE",
                        Severity.ERROR,
                        "inertia",
                        f"Non-virtual link '{link_name}' has zero mass.",
                        target=link_name,
                        target_type="link",
                        suggestion="Assign a positive mass or remove geometry if this is a virtual frame.",
                        details={"mass": mass},
                    )
                    if issue is not None:
                        issues.append(issue)
            elif mass < tiny_mass_threshold:
                issue = _resolve_issue(
                    profile,
                    "MASS_ZERO_OR_NEGATIVE",
                    Severity.WARN,
                    "inertia",
                    f"Link '{link_name}' has very small mass ({mass:.6g} kg < {tiny_mass_threshold:.6g} kg).",
                    target=link_name,
                    target_type="link",
                    suggestion="Verify unit conversion (kg vs g) or increase mass for numerical stability.",
                    details={"mass": mass, "threshold": tiny_mass_threshold},
                )
                if issue is not None:
                    issues.append(issue)

            # Inertia matrix checks (skip pure virtual zero-mass zero-inertia frames)
            if not (virtual and mass == 0.0 and _is_all_zero_inertia(link)):
                analysis = analyze_inertia(link.inertial.inertia)
                eigenvalues = [float(v) for v in analysis["eigenvalues"]]
                if not analysis["is_positive_definite"]:
                    issue = _resolve_issue(
                        profile,
                        "INERTIA_NON_POSITIVE_DEFINITE",
                        Severity.ERROR,
                        "inertia",
                        (
                            f"Link '{link_name}' inertia tensor is not positive definite "
                            f"(eigenvalues={eigenvalues})."
                        ),
                        target=link_name,
                        target_type="link",
                        suggestion="Ensure principal moments of inertia are all strictly positive (> 0).",
                        details={
                            "eigenvalues": eigenvalues,
                            "is_symmetric": bool(analysis["is_symmetric"]),
                        },
                    )
                    if issue is not None:
                        issues.append(issue)

                if not analysis["satisfies_triangle_inequality"]:
                    issue = _resolve_issue(
                        profile,
                        "INERTIA_TRIANGLE_INEQUALITY",
                        Severity.ERROR,
                        "inertia",
                        (
                            f"Link '{link_name}' inertia tensor violates the triangle inequality "
                            f"(eigenvalues={eigenvalues})."
                        ),
                        target=link_name,
                        target_type="link",
                        suggestion="Ensure I1 + I2 > I3 for principal moments of inertia.",
                        details={"eigenvalues": eigenvalues},
                    )
                    if issue is not None:
                        issues.append(issue)

        # Mass-bearing geometry checks
        mass_bearing = link.inertial is not None and link.inertial.mass > 0.0
        if mass_bearing and not link.collisions:
            issue = _resolve_issue(
                profile,
                "COLLISION_MISSING",
                Severity.WARN,
                "geometry",
                f"Mass-bearing link '{link_name}' has no <collision> geometry.",
                target=link_name,
                target_type="link",
                suggestion="Add simplified box/cylinder/sphere collision geometry for contact physics.",
            )
            if issue is not None:
                issues.append(issue)

        if mass_bearing and not link.visuals:
            issue = _resolve_issue(
                profile,
                "VISUAL_MISSING",
                Severity.INFO,
                "geometry",
                f"Mass-bearing link '{link_name}' has no <visual> geometry.",
                target=link_name,
                target_type="link",
                suggestion="Add visual geometry for debugging and Studio inspection.",
            )
            if issue is not None:
                issues.append(issue)

        # Mesh existence checks across visuals and collisions
        for section, items in (("visual", link.visuals), ("collision", link.collisions)):
            for idx, item in enumerate(items):
                geom = item.geometry
                if geom.kind != "mesh" or not geom.filename:
                    continue
                resolved = Path(geom.resolved_path) if geom.resolved_path else None
                if resolved is None or not resolved.exists():
                    issue = _resolve_issue(
                        profile,
                        "MESH_NOT_FOUND",
                        Severity.ERROR,
                        "geometry",
                        (
                            f"Link '{link_name}' {section}[{idx}] mesh '{geom.filename}' "
                            "could not be resolved on disk."
                        ),
                        target=link_name,
                        target_type="link",
                        suggestion="Check package:// path, package_paths, or pass --pkg-path name=path.",
                        details={
                            "section": section,
                            "index": idx,
                            "filename": geom.filename,
                            "resolved_path": geom.resolved_path,
                        },
                    )
                    if issue is not None:
                        issues.append(issue)

        _ = has_geom  # retained for readability


def _check_joints(
    model: RobotModel,
    profile: RobotProfile | None,
    wheel_joints: set[str],
    issues: list[CheckIssue],
) -> None:
    for joint_name, joint in model.joints.items():
        # WHEEL_NOT_CONTINUOUS
        if joint_name in wheel_joints and joint.joint_type == "revolute":
            issue = _resolve_issue(
                profile,
                "WHEEL_NOT_CONTINUOUS",
                Severity.ERROR,
                "kinematics",
                f"Wheel joint '{joint_name}' is declared as 'revolute' instead of 'continuous'.",
                target=joint_name,
                target_type="joint",
                suggestion="Change wheel joint type to 'continuous' so it can spin without position limits.",
                details={
                    "joint_type": joint.joint_type,
                    "lower": joint.limit.lower if joint.limit else None,
                    "upper": joint.limit.upper if joint.limit else None,
                },
            )
            if issue is not None:
                issues.append(issue)

        # LIMIT_INVALID
        if joint.limit is not None:
            lim = joint.limit
            if joint.joint_type in ("revolute", "prismatic"):
                if lim.lower is not None and lim.upper is not None:
                    if not (math.isfinite(lim.lower) and math.isfinite(lim.upper)):
                        issue = _resolve_issue(
                            profile,
                            "LIMIT_INVALID",
                            Severity.ERROR,
                            "limits",
                            f"Joint '{joint_name}' has non-finite position limits ({lim.lower}, {lim.upper}).",
                            target=joint_name,
                            target_type="joint",
                            details={"lower": lim.lower, "upper": lim.upper},
                        )
                        if issue is not None:
                            issues.append(issue)
                    elif lim.lower >= lim.upper:
                        issue = _resolve_issue(
                            profile,
                            "LIMIT_INVALID",
                            Severity.ERROR,
                            "limits",
                            f"Joint '{joint_name}' has lower limit ({lim.lower}) >= upper limit ({lim.upper}).",
                            target=joint_name,
                            target_type="joint",
                            suggestion="Ensure lower < upper.",
                            details={"lower": lim.lower, "upper": lim.upper},
                        )
                        if issue is not None:
                            issues.append(issue)

            if lim.effort is not None and (not math.isfinite(lim.effort) or lim.effort <= 0.0):
                issue = _resolve_issue(
                    profile,
                    "LIMIT_INVALID",
                    Severity.ERROR,
                    "limits",
                    f"Joint '{joint_name}' has invalid effort limit ({lim.effort}); must be > 0.",
                    target=joint_name,
                    target_type="joint",
                    suggestion="Set a strictly positive effort limit.",
                    details={"effort": lim.effort},
                )
                if issue is not None:
                    issues.append(issue)

            if lim.velocity is not None and (not math.isfinite(lim.velocity) or lim.velocity <= 0.0):
                issue = _resolve_issue(
                    profile,
                    "LIMIT_INVALID",
                    Severity.ERROR,
                    "limits",
                    f"Joint '{joint_name}' has invalid velocity limit ({lim.velocity}); must be > 0.",
                    target=joint_name,
                    target_type="joint",
                    suggestion="Set a strictly positive velocity limit.",
                    details={"velocity": lim.velocity},
                )
                if issue is not None:
                    issues.append(issue)

        # DYNAMICS_NEGATIVE
        if joint.dynamics is not None:
            dyn = joint.dynamics
            if dyn.damping is not None and dyn.damping < 0.0:
                issue = _resolve_issue(
                    profile,
                    "DYNAMICS_NEGATIVE",
                    Severity.ERROR,
                    "dynamics",
                    f"Joint '{joint_name}' has negative damping ({dyn.damping}).",
                    target=joint_name,
                    target_type="joint",
                    suggestion="Use damping >= 0.",
                    details={"damping": dyn.damping},
                )
                if issue is not None:
                    issues.append(issue)
            if dyn.friction is not None and dyn.friction < 0.0:
                issue = _resolve_issue(
                    profile,
                    "DYNAMICS_NEGATIVE",
                    Severity.ERROR,
                    "dynamics",
                    f"Joint '{joint_name}' has negative friction ({dyn.friction}).",
                    target=joint_name,
                    target_type="joint",
                    suggestion="Use friction >= 0.",
                    details={"friction": dyn.friction},
                )
                if issue is not None:
                    issues.append(issue)


def _check_symmetry(
    model: RobotModel,
    profile: RobotProfile | None,
    link_pairs: list[SymmetryPair],
    joint_pairs: list[SymmetryPair],
    issues: list[CheckIssue],
) -> None:
    mass_override = _get_rule_override(profile, "SYMMETRY_MASS_MISMATCH")
    mass_abs_tol = (
        float(mass_override.threshold)
        if mass_override is not None and mass_override.threshold is not None
        else 0.02
    )
    use_default_rel_tol = mass_override is None or mass_override.threshold is None
    com_tol = _rule_threshold(profile, "SYMMETRY_COM_MISMATCH", 0.005)
    joint_tol = _rule_threshold(profile, "SYMMETRY_JOINT_MISMATCH", 1e-3)

    for pair in link_pairs:
        left_link = model.links.get(pair.left)
        right_link = model.links.get(pair.right)
        if left_link is None or right_link is None:
            continue
        if left_link.inertial is None or right_link.inertial is None:
            continue

        lm = float(left_link.inertial.mass)
        rm = float(right_link.inertial.mass)
        diff = abs(lm - rm)
        max_m = max(abs(lm), abs(rm))
        rel_diff = (diff / max_m) if max_m > 0.0 else 0.0
        mass_mismatch = diff > mass_abs_tol or (use_default_rel_tol and rel_diff > 0.02)
        if mass_mismatch:
            issue = _resolve_issue(
                profile,
                "SYMMETRY_MASS_MISMATCH",
                Severity.WARN,
                "symmetry",
                (
                    f"Symmetric links '{pair.left}' ({lm:.4f} kg) and '{pair.right}' "
                    f"({rm:.4f} kg) differ by {diff:.4f} kg ({rel_diff * 100.0:.2f}%)."
                ),
                target=f"{pair.left}<->{pair.right}",
                target_type="link",
                suggestion="Verify left/right CAD masses match within symmetry tolerance.",
                details={
                    "left": pair.left,
                    "right": pair.right,
                    "left_mass": lm,
                    "right_mass": rm,
                    "abs_diff": diff,
                    "rel_diff": rel_diff,
                    "threshold": mass_abs_tol,
                },
            )
            if issue is not None:
                issues.append(issue)

        axis_idx = _AXIS_INDEX[pair.mirror_axis]
        l_com = np.array(left_link.inertial.origin.xyz, dtype=float)
        r_com = np.array(right_link.inertial.origin.xyz, dtype=float)
        r_mirrored = r_com.copy()
        r_mirrored[axis_idx] = -r_mirrored[axis_idx]
        com_delta = float(np.linalg.norm(l_com - r_mirrored))
        if com_delta > com_tol:
            issue = _resolve_issue(
                profile,
                "SYMMETRY_COM_MISMATCH",
                Severity.WARN,
                "symmetry",
                (
                    f"Symmetric links '{pair.left}' and '{pair.right}' CoM differs by "
                    f"{com_delta:.5f} m when mirrored across '{pair.mirror_axis}' axis "
                    f"(tolerance {com_tol:.5f} m)."
                ),
                target=f"{pair.left}<->{pair.right}",
                target_type="link",
                suggestion="Mirror the CoM coordinate across the symmetry plane or verify link frames.",
                details={
                    "left": pair.left,
                    "right": pair.right,
                    "mirror_axis": pair.mirror_axis,
                    "left_com": l_com.tolist(),
                    "right_com": r_com.tolist(),
                    "mirrored_right_com": r_mirrored.tolist(),
                    "delta_norm": com_delta,
                    "threshold": com_tol,
                },
            )
            if issue is not None:
                issues.append(issue)

    for pair in joint_pairs:
        lj = model.joints.get(pair.left)
        rj = model.joints.get(pair.right)
        if lj is None or rj is None:
            continue

        mismatches: list[str] = []
        if lj.joint_type != rj.joint_type:
            mismatches.append(f"type ({lj.joint_type} vs {rj.joint_type})")

        la = np.array(lj.axis, dtype=float)
        ra = np.array(rj.axis, dtype=float)
        if np.any(np.abs(la - ra) > joint_tol):
            mismatches.append(f"axis ({tuple(round(float(x), 5) for x in la)} vs {tuple(round(float(x), 5) for x in ra)})")

        if (lj.limit is None) != (rj.limit is None):
            mismatches.append("limit presence mismatch")
        elif lj.limit is not None and rj.limit is not None:
            for field in ("lower", "upper", "effort", "velocity"):
                lv = getattr(lj.limit, field)
                rv = getattr(rj.limit, field)
                if (lv is None) != (rv is None):
                    mismatches.append(f"{field} ({lv} vs {rv})")
                elif lv is not None and rv is not None and abs(float(lv) - float(rv)) > joint_tol:
                    mismatches.append(f"{field} ({lv:.5g} vs {rv:.5g})")

        if mismatches:
            issue = _resolve_issue(
                profile,
                "SYMMETRY_JOINT_MISMATCH",
                Severity.WARN,
                "symmetry",
                (
                    f"Symmetric joints '{pair.left}' and '{pair.right}' mismatch: "
                    + ", ".join(mismatches)
                    + "."
                ),
                target=f"{pair.left}<->{pair.right}",
                target_type="joint",
                suggestion="Align left/right joint type, axis convention, limits, effort, and velocity.",
                details={
                    "left": pair.left,
                    "right": pair.right,
                    "mirror_axis": pair.mirror_axis,
                    "mismatches": mismatches,
                    "threshold": joint_tol,
                },
            )
            if issue is not None:
                issues.append(issue)


def _compute_module_summaries(
    model: RobotModel,
    profile: RobotProfile | None,
    fk_links: dict[str, Any],
) -> list[ModuleMassSummary]:
    groups = (
        profile.module_groups
        if profile is not None and profile.module_groups
        else infer_module_groups(model)
    )
    summaries: list[ModuleMassSummary] = []
    for module_name, link_names in groups.items():
        valid_links = [name for name in link_names if name in model.links]
        total_m = 0.0
        weighted_com = np.zeros(3, dtype=float)
        for lname in valid_links:
            link = model.links[lname]
            if link.inertial is None or link.inertial.mass <= 0.0:
                continue
            fk_state = fk_links.get(lname)
            if fk_state is None:
                continue
            T = np.array(fk_state.matrix, dtype=float)
            local_com = np.array(
                [
                    link.inertial.origin.xyz[0],
                    link.inertial.origin.xyz[1],
                    link.inertial.origin.xyz[2],
                    1.0,
                ],
                dtype=float,
            )
            world_com = (T @ local_com)[:3]
            m = float(link.inertial.mass)
            total_m += m
            weighted_com += m * world_com
        if total_m > 0.0:
            com_arr = weighted_com / total_m
            com = (float(com_arr[0]), float(com_arr[1]), float(com_arr[2]))
        else:
            com = (0.0, 0.0, 0.0)
        summaries.append(
            ModuleMassSummary(
                module=module_name,
                link_count=len(valid_links),
                mass=float(total_m),
                com=com,
            )
        )
    return summaries


def run_doctor(
    model: RobotModel, profile: RobotProfile | None = None
) -> DoctorReport:
    """Run deterministic structural, inertia, geometry, and symmetry checks on a model."""
    issues: list[CheckIssue] = []

    incoming_joint: dict[str, JointModel] = {}
    for joint in model.joints.values():
        incoming_joint.setdefault(joint.child, joint)

    wheel_joints = set(
        profile.wheel_joints
        if profile is not None and profile.wheel_joints
        else infer_wheel_joints(model)
    )

    if profile is not None and profile.symmetry_pairs:
        link_pairs = [
            p
            for p in profile.symmetry_pairs
            if p.left in model.links and p.right in model.links
        ]
        joint_pairs = [
            p
            for p in profile.symmetry_pairs
            if p.left in model.joints and p.right in model.joints
        ]
    else:
        link_pairs = infer_symmetry_pairs(list(model.links.keys()))
        joint_pairs = infer_symmetry_pairs(list(model.joints.keys()))

    _check_tree(model, profile, issues)
    _check_links(model, profile, incoming_joint, issues)
    _check_joints(model, profile, wheel_joints, issues)
    _check_symmetry(model, profile, link_pairs, joint_pairs, issues)

    fk = compute_fk(model, joint_positions={}, symmetry_pairs=link_pairs)
    modules = _compute_module_summaries(model, profile, fk.links)

    summary = {"error": 0, "warn": 0, "info": 0}
    for issue in issues:
        if issue.severity == Severity.ERROR:
            summary["error"] += 1
        elif issue.severity == Severity.WARN:
            summary["warn"] += 1
        elif issue.severity == Severity.INFO:
            summary["info"] += 1

    return DoctorReport(
        robot_name=model.name,
        source_path=model.source_path,
        summary=summary,
        total_mass=float(fk.total_mass),
        total_com=tuple(float(v) for v in fk.com),  # type: ignore[arg-type]
        modules=modules,
        issues=issues,
        passed=(summary["error"] == 0),
    )
