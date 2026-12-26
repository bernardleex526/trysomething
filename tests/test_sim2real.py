"""Tests for cross-source sim2real consistency audits."""

from __future__ import annotations

from pathlib import Path

from robokit.checks.sim2real import run_sim2real_audit
from robokit.core.profile import load_profile
from robokit.core.schema import (
    CanBusConfig,
    JointLimit,
    JointModel,
    LinkModel,
    MotorCanConfig,
    RlPolicySpec,
    RobotModel,
    RobotProfile,
    Severity,
)
from robokit.parsers.configs import load_rl_config
from robokit.parsers.mjcf import load_mjcf
from robokit.parsers.urdf import load_urdf, parse_urdf_string

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_DIR = REPO_ROOT / "examples" / "wheel_legged_dog"
DOG_PROFILE = DOG_DIR / "robot_profile.yaml"
ARM_PROFILE = REPO_ROOT / "examples" / "arm_6dof" / "robot_profile.yaml"


def _load_full_profile(profile_path: Path):
    profile = load_profile(profile_path)
    urdf = load_urdf(Path(profile.urdf), pkg_paths=profile.package_paths) if profile.urdf else None
    mjcf = load_mjcf(Path(profile.mjcf)) if profile.mjcf else None
    rl = (
        load_rl_config(Path(profile.rl_config), field_map=profile.rl_field_map or None)
        if profile.rl_config
        else None
    )
    return profile, urdf, mjcf, rl


def _rule_ids(report) -> set[str]:
    return {issue.rule_id for issue in report.issues}


def _simple_model(
    source_format: str = "urdf",
    *,
    wheel_type: str = "continuous",
    j1_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    j1_limits: tuple[float, float] = (-1.0, 1.0),
    effort: float = 20.0,
) -> RobotModel:
    return RobotModel(
        name="mini",
        source_format=source_format,  # type: ignore[arg-type]
        root_link="base",
        links={"base": LinkModel(name="base"), "l1": LinkModel(name="l1"), "w1": LinkModel(name="w1")},
        joints={
            "hip_joint": JointModel(
                name="hip_joint",
                joint_type="revolute",
                parent="base",
                child="l1",
                axis=j1_axis,
                limit=JointLimit(lower=j1_limits[0], upper=j1_limits[1], effort=effort, velocity=10.0),
            ),
            "wheel_joint": JointModel(
                name="wheel_joint",
                joint_type=wheel_type,  # type: ignore[arg-type]
                parent="l1",
                child="w1",
                axis=(0.0, 1.0, 0.0),
                limit=JointLimit(effort=10.0, velocity=20.0)
                if wheel_type == "continuous"
                else JointLimit(lower=-1.0, upper=1.0, effort=10.0, velocity=20.0),
            ),
        },
        joint_order=["hip_joint", "wheel_joint"],
        all_joint_order=["hip_joint", "wheel_joint"],
    )


def test_examples_pass_cleanly() -> None:
    for profile_path in (DOG_PROFILE, ARM_PROFILE):
        profile, urdf, mjcf, rl = _load_full_profile(profile_path)
        report = run_sim2real_audit(urdf=urdf, mjcf=mjcf, rl_config=rl, profile=profile)
        assert report.passed is True
        assert report.summary["error"] == 0
        assert report.summary["warn"] == 0
        assert set(report.sources_present) == {"urdf", "mjcf", "rl", "can"}
        assert all(row.status == "ok" for row in report.alignment_table)


def test_reordered_rl_policy_index_maps() -> None:
    profile, urdf, mjcf, _ = _load_full_profile(DOG_PROFILE)
    assert urdf is not None
    reordered_rl = load_rl_config(DOG_DIR / "configs" / "rl_policy_reordered.yaml")
    report = run_sim2real_audit(urdf=urdf, mjcf=mjcf, rl_config=reordered_rl, profile=profile)
    assert report.passed is True
    assert "JOINT_ORDER_MISMATCH" in _rule_ids(report)

    urdf_order = urdf.joint_order
    rl_order = reordered_rl.joint_order
    assert urdf_order != rl_order

    urdf_to_rl = report.index_maps["urdf_to_rl"]
    rl_to_urdf = report.index_maps["rl_to_urdf"]
    assert [urdf_order[i] for i in urdf_to_rl] == rl_order
    assert [rl_order[i] for i in rl_to_urdf] == urdf_order


def test_missing_order_type_axis_and_limit_rules() -> None:
    urdf = _simple_model("urdf")
    mjcf = _simple_model(
        "mjcf",
        wheel_type="revolute",  # JOINT_TYPE_MISMATCH
        j1_axis=(0.0, -1.0, 0.0),  # JOINT_AXIS_OR_SIGN_CONFLICT
        j1_limits=(-0.8, 1.0),  # LIMIT_MISMATCH_URDF_MJCF
    )
    # Reverse order and drop wheel_joint in RL -> JOINT_ORDER_MISMATCH + JOINT_MISSING_IN_SOURCE
    rl = RlPolicySpec(
        joint_order=["hip_joint"],
        default_joint_pos={"hip_joint": 1.5},  # DEFAULT_POS_OUT_OF_LIMITS
        kp={"hip_joint": -5.0},  # PD_GAIN_INVALID (error)
        kd={},  # missing kd on non-wheel -> PD_GAIN_INVALID (warn)
        torque_limits={"hip_joint": 25.0},  # EFFORT_LIMIT_EXCEEDED
        joint_signs={"hip_joint": 2},  # JOINT_AXIS_OR_SIGN_CONFLICT
    )
    # Also test invalid CAN direction & bus & ID collision & safe_init_window
    buses = [CanBusConfig(interface="can0")]
    motors = [
        MotorCanConfig(
            joint="hip_joint",
            bus="can0",
            motor_id=1,
            feedback_id=11,
            direction=0,  # JOINT_AXIS_OR_SIGN_CONFLICT
            torque_limit=30.0,  # EFFORT_LIMIT_EXCEEDED
            safe_init_window=(0.5, -0.5),  # SAFE_INIT_WINDOW_INVALID
        ),
        MotorCanConfig(
            joint="wheel_joint",
            bus="can_missing",  # CAN_BUS_UNDEFINED
            motor_id=1,
            feedback_id=11,
        ),
        MotorCanConfig(
            joint="hip_joint",
            bus="can0",
            motor_id=1,  # CAN_ID_COLLISION (motor_id)
            feedback_id=11,  # CAN_ID_COLLISION (feedback_id)
        ),
    ]

    report = run_sim2real_audit(urdf=urdf, mjcf=mjcf, rl_config=rl, can_buses=buses, motors=motors)
    ids = _rule_ids(report)
    assert report.passed is False
    expected = {
        "JOINT_MISSING_IN_SOURCE",
        "JOINT_TYPE_MISMATCH",
        "JOINT_AXIS_OR_SIGN_CONFLICT",
        "DEFAULT_POS_OUT_OF_LIMITS",
        "LIMIT_MISMATCH_URDF_MJCF",
        "EFFORT_LIMIT_EXCEEDED",
        "PD_GAIN_INVALID",
        "CAN_BUS_UNDEFINED",
        "CAN_ID_COLLISION",
        "SAFE_INIT_WINDOW_INVALID",
    }
    assert expected.issubset(ids)

    collisions = [i for i in report.issues if i.rule_id == "CAN_ID_COLLISION"]
    assert any(i.details.get("id_type") == "motor_id" for i in collisions)
    assert any(i.details.get("id_type") == "feedback_id" for i in collisions)


def test_low_margin_nonzero_wheel_kp_order_mismatch_and_safe_window_pose() -> None:
    urdf = _simple_model("urdf")
    rl = RlPolicySpec(
        joint_order=["wheel_joint", "hip_joint"],  # JOINT_ORDER_MISMATCH
        default_joint_pos={"hip_joint": 0.98, "wheel_joint": 0.0},  # DEFAULT_POS_LOW_MARGIN (< 0.05)
        kp={"hip_joint": 30.0, "wheel_joint": 5.0},  # nonzero kp on wheel -> PD_GAIN_INVALID (warn)
        kd={"hip_joint": 1.0, "wheel_joint": 0.5},
    )
    buses = [CanBusConfig(interface="can0")]
    motors = [
        MotorCanConfig(
            joint="hip_joint",
            bus="can0",
            motor_id=1,
            safe_init_window=(-0.5, 0.5),  # 0.98 outside [-0.5, 0.5] -> SAFE_INIT_WINDOW_INVALID
        ),
        MotorCanConfig(joint="wheel_joint", bus="can0", motor_id=2),
    ]
    report = run_sim2real_audit(urdf=urdf, rl_config=rl, can_buses=buses, motors=motors)
    ids = _rule_ids(report)
    assert "JOINT_ORDER_MISMATCH" in ids
    assert "DEFAULT_POS_LOW_MARGIN" in ids
    assert "PD_GAIN_INVALID" in ids
    assert "SAFE_INIT_WINDOW_INVALID" in ids
    wheel_kp_warns = [
        i for i in report.issues if i.rule_id == "PD_GAIN_INVALID" and i.target == "wheel_joint"
    ]
    assert wheel_kp_warns and wheel_kp_warns[0].severity == Severity.WARN

    # Test missing kp on non-wheel leg joint (separate from negative kp)
    rl_missing_gain = RlPolicySpec(
        joint_order=["hip_joint", "wheel_joint"],
        default_joint_pos={"hip_joint": 0.0, "wheel_joint": 0.0},
        kp={},
        kd={"wheel_joint": 0.5},
    )
    rep_mg = run_sim2real_audit(urdf=urdf, rl_config=rl_missing_gain)
    leg_pd = [i for i in rep_mg.issues if i.rule_id == "PD_GAIN_INVALID" and i.target == "hip_joint"]
    assert leg_pd and leg_pd[0].severity == Severity.WARN

    # Also test profile-based CAN auto-load & order mismatch detection
    profile = RobotProfile(name="p", can_buses=buses, motors=motors[:1])
    rep_p = run_sim2real_audit(urdf=urdf, profile=profile)
    assert "can" in rep_p.sources_present
    assert "JOINT_MISSING_IN_SOURCE" in _rule_ids(rep_p)


def test_continuous_non_wheel_wrist_allows_nonzero_kp() -> None:
    wrist_urdf = parse_urdf_string(
        """
        <robot name="wrist_arm">
          <link name="base_link"/>
          <link name="link6"/>
          <joint name="joint6" type="continuous">
            <parent link="base_link"/>
            <child link="link6"/>
            <axis xyz="0 0 1"/>
          </joint>
        </robot>
        """
    )
    rl = RlPolicySpec(
        joint_order=["joint6"],
        default_joint_pos={"joint6": 0.0},
        kp={"joint6": 20.0},
        kd={"joint6": 1.0},
    )
    report = run_sim2real_audit(urdf=wrist_urdf, rl_config=rl)
    assert "PD_GAIN_INVALID" not in _rule_ids(report)

