"""Tests for Tool 1 URDF/MJCF doctor diagnostics and rule overrides."""

from __future__ import annotations

from pathlib import Path

from robokit.checks.doctor import run_doctor
from robokit.core.profile import load_profile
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
    RobotProfile,
    RuleOverride,
    Severity,
    SymmetryPair,
    VisualOrCollision,
)
from robokit.parsers.urdf import load_urdf

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_PROFILE = REPO_ROOT / "examples" / "wheel_legged_dog" / "robot_profile.yaml"
ARM_PROFILE = REPO_ROOT / "examples" / "arm_6dof" / "robot_profile.yaml"


def _valid_box_inertial(mass: float = 1.0, xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Inertial:
    return Inertial(
        origin=Pose(xyz=xyz),
        mass=mass,
        inertia=Inertia(ixx=0.05, iyy=0.06, izz=0.07),
    )


def _box_geom(size: list[float] | None = None) -> VisualOrCollision:
    return VisualOrCollision(geometry=GeometrySpec(kind="box", size=size or [0.2, 0.2, 0.1]))


def _make_base_model() -> RobotModel:
    return RobotModel(
        name="synthetic_bot",
        source_format="urdf",
        root_link="base_link",
        links={
            "base_link": LinkModel(
                name="base_link",
                inertial=_valid_box_inertial(2.0),
                visuals=[_box_geom()],
                collisions=[_box_geom()],
            )
        },
        joints={},
        joint_order=[],
        all_joint_order=[],
    )


def _rule_ids(report) -> set[str]:
    return {issue.rule_id for issue in report.issues}


def test_examples_pass_cleanly() -> None:
    for profile_path in (DOG_PROFILE, ARM_PROFILE):
        profile = load_profile(profile_path)
        assert profile.urdf is not None
        model = load_urdf(Path(profile.urdf), pkg_paths=profile.package_paths)
        report = run_doctor(model, profile=profile)
        assert report.passed is True
        assert report.summary["error"] == 0
        assert report.summary["warn"] == 0
        assert report.total_mass > 0.0
        assert len(report.modules) > 0


def test_inertia_and_mass_rules() -> None:
    model = _make_base_model()
    # INERTIA_MISSING on non-fixed link
    model.links["missing_inertial"] = LinkModel(
        name="missing_inertial",
        inertial=None,
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.joints["j_missing"] = JointModel(
        name="j_missing", joint_type="revolute", parent="base_link", child="missing_inertial",
        limit=JointLimit(lower=-1.0, upper=1.0, effort=10.0, velocity=5.0),
    )
    model.joint_order.append("j_missing")
    model.all_joint_order.append("j_missing")

    # INERTIA_NON_POSITIVE_DEFINITE
    model.links["bad_pd"] = LinkModel(
        name="bad_pd",
        inertial=Inertial(mass=1.0, inertia=Inertia(ixx=-0.01, iyy=0.02, izz=0.03)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    # INERTIA_TRIANGLE_INEQUALITY (PD but I1 + I2 <= I3)
    model.links["bad_tri"] = LinkModel(
        name="bad_tri",
        inertial=Inertial(mass=1.0, inertia=Inertia(ixx=0.01, iyy=0.01, izz=0.05)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    # MASS_ZERO_OR_NEGATIVE (negative mass) and tiny mass warning
    model.links["neg_mass"] = LinkModel(
        name="neg_mass",
        inertial=Inertial(mass=-0.5, inertia=Inertia(ixx=0.01, iyy=0.01, izz=0.01)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.links["tiny_mass"] = LinkModel(
        name="tiny_mass",
        inertial=Inertial(mass=1e-6, inertia=Inertia(ixx=0.01, iyy=0.01, izz=0.01)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    # Attach all links so TREE_DISCONNECTED does not muddy results
    for idx, lname in enumerate(("bad_pd", "bad_tri", "neg_mass", "tiny_mass")):
        jn = f"j_attach_{idx}"
        model.joints[jn] = JointModel(name=jn, joint_type="fixed", parent="base_link", child=lname)
        model.all_joint_order.append(jn)

    report = run_doctor(model)
    ids = _rule_ids(report)
    assert report.passed is False
    assert "INERTIA_MISSING" in ids
    assert "INERTIA_NON_POSITIVE_DEFINITE" in ids
    assert "INERTIA_TRIANGLE_INEQUALITY" in ids
    assert "MASS_ZERO_OR_NEGATIVE" in ids

    mass_issues = [i for i in report.issues if i.rule_id == "MASS_ZERO_OR_NEGATIVE"]
    assert any(i.target == "neg_mass" and i.severity == Severity.ERROR for i in mass_issues)
    assert any(i.target == "tiny_mass" and i.severity == Severity.WARN for i in mass_issues)


def test_geometry_wheel_limit_dynamics_and_tree_rules() -> None:
    model = _make_base_model()

    # COLLISION_MISSING & VISUAL_MISSING
    model.links["no_col"] = LinkModel(name="no_col", inertial=_valid_box_inertial(1.0), visuals=[_box_geom()])
    model.links["no_vis"] = LinkModel(name="no_vis", inertial=_valid_box_inertial(1.0), collisions=[_box_geom()])
    # MESH_NOT_FOUND
    model.links["bad_mesh"] = LinkModel(
        name="bad_mesh",
        inertial=_valid_box_inertial(1.0),
        visuals=[
            VisualOrCollision(
                geometry=GeometrySpec(
                    kind="mesh",
                    filename="package://missing_pkg/nope.stl",
                    resolved_path=None,
                )
            )
        ],
        collisions=[_box_geom()],
    )
    # WHEEL_NOT_CONTINUOUS + LIMIT_INVALID + DYNAMICS_NEGATIVE
    model.links["FL_wheel_link"] = LinkModel(
        name="FL_wheel_link",
        inertial=_valid_box_inertial(0.5),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.joints["FL_wheel_joint"] = JointModel(
        name="FL_wheel_joint",
        joint_type="revolute",
        parent="base_link",
        child="FL_wheel_link",
        axis=(0.0, 1.0, 0.0),
        limit=JointLimit(lower=1.0, upper=0.5, effort=-5.0, velocity=0.0),
        dynamics=JointDynamics(damping=-0.1, friction=-0.02),
    )
    model.joint_order.append("FL_wheel_joint")
    model.all_joint_order.append("FL_wheel_joint")

    for idx, lname in enumerate(("no_col", "no_vis", "bad_mesh")):
        jn = f"jf_{idx}"
        model.joints[jn] = JointModel(name=jn, joint_type="fixed", parent="base_link", child=lname)
        model.all_joint_order.append(jn)

    # TREE_DISCONNECTED (orphan link)
    model.links["orphan_link"] = LinkModel(name="orphan_link")

    report = run_doctor(model)
    ids = _rule_ids(report)
    assert {
        "COLLISION_MISSING",
        "VISUAL_MISSING",
        "MESH_NOT_FOUND",
        "WHEEL_NOT_CONTINUOUS",
        "LIMIT_INVALID",
        "DYNAMICS_NEGATIVE",
        "TREE_DISCONNECTED",
    }.issubset(ids)

    # Also test cycle + duplicate parent in TREE_DISCONNECTED
    cyc_model = _make_base_model()
    cyc_model.links["a"] = LinkModel(name="a")
    cyc_model.links["b"] = LinkModel(name="b")
    cyc_model.joints["j1"] = JointModel(name="j1", joint_type="fixed", parent="base_link", child="a")
    cyc_model.joints["j2"] = JointModel(name="j2", joint_type="fixed", parent="a", child="b")
    cyc_model.joints["j3"] = JointModel(name="j3", joint_type="fixed", parent="b", child="a")
    cyc_model.all_joint_order = ["j1", "j2", "j3"]
    cyc_report = run_doctor(cyc_model)
    assert "TREE_DISCONNECTED" in _rule_ids(cyc_report)


def test_symmetry_rules() -> None:
    model = _make_base_model()
    model.links["FL_thigh"] = LinkModel(
        name="FL_thigh",
        inertial=_valid_box_inertial(1.0, xyz=(0.0, 0.1, 0.0)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.links["FR_thigh"] = LinkModel(
        name="FR_thigh",
        inertial=_valid_box_inertial(1.5, xyz=(0.0, -0.15, 0.0)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.joints["FL_thigh_joint"] = JointModel(
        name="FL_thigh_joint",
        joint_type="revolute",
        parent="base_link",
        child="FL_thigh",
        axis=(0.0, 1.0, 0.0),
        limit=JointLimit(lower=-1.0, upper=1.0, effort=20.0, velocity=5.0),
    )
    model.joints["FR_thigh_joint"] = JointModel(
        name="FR_thigh_joint",
        joint_type="revolute",
        parent="base_link",
        child="FR_thigh",
        axis=(0.0, -1.0, 0.0),
        limit=JointLimit(lower=-1.0, upper=1.2, effort=20.0, velocity=5.0),
    )
    model.joint_order = ["FL_thigh_joint", "FR_thigh_joint"]
    model.all_joint_order = ["FL_thigh_joint", "FR_thigh_joint"]

    profile = RobotProfile(
        name="sym_test",
        symmetry_pairs=[
            SymmetryPair(left="FL_thigh", right="FR_thigh", mirror_axis="y"),
            SymmetryPair(left="FL_thigh_joint", right="FR_thigh_joint", mirror_axis="y"),
        ],
    )
    report = run_doctor(model, profile=profile)
    ids = _rule_ids(report)
    assert "SYMMETRY_MASS_MISMATCH" in ids
    assert "SYMMETRY_COM_MISMATCH" in ids
    assert "SYMMETRY_JOINT_MISMATCH" in ids


def test_profile_rule_overrides() -> None:
    model = _make_base_model()
    model.links["FL_thigh"] = LinkModel(
        name="FL_thigh",
        inertial=_valid_box_inertial(1.0, xyz=(0.0, 0.1, 0.0)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.links["FR_thigh"] = LinkModel(
        name="FR_thigh",
        inertial=_valid_box_inertial(1.08, xyz=(0.0, -0.1, 0.0)),
        visuals=[_box_geom()],
        collisions=[_box_geom()],
    )
    model.links["no_col"] = LinkModel(name="no_col", inertial=_valid_box_inertial(1.0), visuals=[_box_geom()])
    model.joints["j1"] = JointModel(name="j1", joint_type="fixed", parent="base_link", child="FL_thigh")
    model.joints["j2"] = JointModel(name="j2", joint_type="fixed", parent="base_link", child="FR_thigh")
    model.joints["j3"] = JointModel(name="j3", joint_type="fixed", parent="base_link", child="no_col")
    model.all_joint_order = ["j1", "j2", "j3"]

    # Default: COLLISION_MISSING is WARN, SYMMETRY_MASS_MISMATCH triggers (diff 0.08 > 0.02)
    base_report = run_doctor(model)
    assert "COLLISION_MISSING" in _rule_ids(base_report)
    assert "SYMMETRY_MASS_MISMATCH" in _rule_ids(base_report)

    # Override: ignore COLLISION_MISSING, raise threshold on SYMMETRY_MASS_MISMATCH to 0.2
    relaxed = RobotProfile(
        name="relaxed",
        rules={
            "COLLISION_MISSING": RuleOverride(severity="ignore"),
            "SYMMETRY_MASS_MISMATCH": RuleOverride(threshold=0.2),
        },
    )
    r_relaxed = run_doctor(model, profile=relaxed)
    assert "COLLISION_MISSING" not in _rule_ids(r_relaxed)
    assert "SYMMETRY_MASS_MISMATCH" not in _rule_ids(r_relaxed)

    # Override: promote COLLISION_MISSING warning to error
    strict_prof = RobotProfile(
        name="strict",
        rules={"COLLISION_MISSING": RuleOverride(severity="error")},
    )
    r_strict = run_doctor(model, profile=strict_prof)
    col_issues = [i for i in r_strict.issues if i.rule_id == "COLLISION_MISSING"]
    assert col_issues and col_issues[0].severity == Severity.ERROR
    assert r_strict.passed is False
