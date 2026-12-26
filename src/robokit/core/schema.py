"""Canonical Pydantic v2 data models for robokit."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Severity(str, Enum):
    """Issue severity levels emitted by checks and audits."""

    ERROR = "error"
    WARN = "warn"
    INFO = "info"
    PASS = "pass"


class Pose(BaseModel):
    """3D pose using translation (meters) and URDF extrinsic XYZ / intrinsic ZYX RPY (radians)."""

    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


class Inertia(BaseModel):
    """Symmetric 3x3 inertia tensor components (kg*m^2)."""

    ixx: float = 0.0
    ixy: float = 0.0
    ixz: float = 0.0
    iyy: float = 0.0
    iyz: float = 0.0
    izz: float = 0.0


class Inertial(BaseModel):
    """Link inertial properties."""

    origin: Pose = Field(default_factory=Pose)
    mass: float = 0.0
    inertia: Inertia = Field(default_factory=Inertia)


class GeometrySpec(BaseModel):
    """Unified geometry description for URDF and MJCF shapes."""

    kind: Literal["box", "cylinder", "sphere", "mesh", "capsule"]
    size: list[float] | None = None
    radius: float | None = None
    length: float | None = None
    filename: str | None = None
    resolved_path: str | None = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


class VisualOrCollision(BaseModel):
    """Visual or collision element attached to a link."""

    name: str | None = None
    origin: Pose = Field(default_factory=Pose)
    geometry: GeometrySpec
    material_name: str | None = None
    material_rgba: tuple[float, float, float, float] | None = None


class LinkModel(BaseModel):
    """Canonical representation of a robot link/body."""

    name: str
    inertial: Inertial | None = None
    visuals: list[VisualOrCollision] = Field(default_factory=list)
    collisions: list[VisualOrCollision] = Field(default_factory=list)


class JointLimit(BaseModel):
    """Joint position, effort, and velocity limits."""

    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None


class JointDynamics(BaseModel):
    """Joint damping and static friction parameters."""

    damping: float | None = None
    friction: float | None = None


class JointModel(BaseModel):
    """Canonical representation of a robot joint."""

    name: str
    joint_type: Literal["revolute", "continuous", "prismatic", "fixed", "floating", "planar"]
    parent: str
    child: str
    origin: Pose = Field(default_factory=Pose)
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    limit: JointLimit | None = None
    dynamics: JointDynamics | None = None
    mimic_joint: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0


class RobotModel(BaseModel):
    """Unified robot kinematic and inertial model parsed from URDF, xacro, or MJCF."""

    name: str
    source_format: Literal["urdf", "xacro", "mjcf"]
    source_path: str | None = None
    root_link: str
    links: dict[str, LinkModel]
    joints: dict[str, JointModel]
    joint_order: list[str]
    all_joint_order: list[str]
    actuators: dict[str, dict[str, Any]] = Field(default_factory=dict)


class CanBusConfig(BaseModel):
    """SocketCAN / USB-CAN bus specification."""

    interface: str
    bustype: str = "socketcan"
    bitrate: int = 1000000
    description: str = ""


class MotorCanConfig(BaseModel):
    """Mapping between a logical robot joint and a physical CAN motor."""

    joint: str
    bus: str
    motor_id: int
    feedback_id: int | None = None
    motor_type: str = "generic_qdd"
    direction: int = 1
    zero_offset: float = 0.0
    gear_ratio: float = 1.0
    torque_limit: float | None = None
    temp_warn_c: float = 65.0
    temp_max_c: float = 80.0
    safe_init_window: tuple[float, float] | None = None
    decoder_params: dict[str, float] = Field(default_factory=dict)


class RlPolicySpec(BaseModel):
    """Normalized RL policy deployment configuration."""

    source_path: str | None = None
    framework_hint: str = "auto"
    joint_order: list[str] = Field(default_factory=list)
    default_joint_pos: dict[str, float] = Field(default_factory=dict)
    kp: dict[str, float] = Field(default_factory=dict)
    kd: dict[str, float] = Field(default_factory=dict)
    action_scale: dict[str, float] = Field(default_factory=dict)
    torque_limits: dict[str, float] = Field(default_factory=dict)
    velocity_limits: dict[str, float] = Field(default_factory=dict)
    joint_limits: dict[str, tuple[float, float]] = Field(default_factory=dict)
    joint_signs: dict[str, int] = Field(default_factory=dict)
    dt: float | None = None
    decimation: int | None = None


class SymmetryPair(BaseModel):
    """Left/right mirrored link or joint pair."""

    left: str
    right: str
    mirror_axis: Literal["x", "y", "z"] = "y"


class RuleOverride(BaseModel):
    """Per-rule override in a RobotProfile."""

    severity: Literal["error", "warn", "ignore"] | None = None
    threshold: float | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class PreflightTopicSpec(BaseModel):
    """Expected ROS 2 topic contract for Tool 2 preflight checks."""

    topic: str
    msg_type: str | None = None
    min_hz: float = 10.0
    max_jitter_ms: float | None = None
    required: bool = True


class PreflightConfig(BaseModel):
    """Tool 2 hardware/ROS 2 preflight configuration."""

    ros_distro_hint: str = "auto"
    expected_topics: list[PreflightTopicSpec] = Field(default_factory=list)
    required_tf_chains: list[tuple[str, str]] = Field(default_factory=list)
    imu_topic: str | None = None
    imu_gravity_tol: float = 0.5
    required_devices: list[str] = Field(default_factory=list)
    imu_expected_gravity_axis: Literal["+z", "-z", "+x", "-x", "+y", "-y"] = "+z"
    imu_max_gyro_bias: float = 0.05
    max_clock_offset_ms: float = 20.0
    cpu_temp_warn_c: float = 75.0
    cpu_temp_max_c: float = 90.0
    min_free_mem_pct: float = 10.0
    min_free_disk_pct: float = 10.0
    max_load_per_core: float = 1.5
    bus_voltage_range: tuple[float, float] | None = None
    sample_duration_s: float = 1.5


class RobotProfile(BaseModel):
    """Shared profile describing a robot across doctor checks, sim2real audit, Studio, and preflight."""

    schema_version: str = "1.0"
    name: str
    morphology: Literal[
        "wheel_legged",
        "quadruped",
        "wheeled_humanoid",
        "arm",
        "mobile_manipulator",
        "custom",
    ] = "custom"
    base_link: str | None = None
    urdf: str | None = None
    mjcf: str | None = None
    rl_config: str | None = None
    can_mapping: str | None = None
    package_paths: dict[str, str] = Field(default_factory=dict)
    rl_field_map: dict[str, str] = Field(default_factory=dict)
    wheel_joints: list[str] = Field(default_factory=list)
    module_groups: dict[str, list[str]] = Field(default_factory=dict)
    symmetry_pairs: list[SymmetryPair] = Field(default_factory=list)
    end_effectors: list[str] = Field(default_factory=list)
    poses: dict[str, dict[str, float]] = Field(default_factory=dict)
    joint_order: list[str] = Field(default_factory=list)
    can_buses: list[CanBusConfig] = Field(default_factory=list)
    motors: list[MotorCanConfig] = Field(default_factory=list)
    rules: dict[str, RuleOverride] = Field(default_factory=dict)
    preflight: PreflightConfig = Field(default_factory=PreflightConfig)


class CheckIssue(BaseModel):
    """Single validation or audit finding."""

    rule_id: str
    severity: Severity
    category: str
    target: str | None = None
    target_type: (
        Literal[
            "link",
            "joint",
            "motor",
            "bus",
            "model",
            "config",
            "topic",
            "tf",
            "imu",
            "system",
            "device",
        ]
        | None
    ) = None
    message: str
    suggestion: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ModuleMassSummary(BaseModel):
    """Aggregated mass and center-of-mass summary for a module group."""

    module: str
    link_count: int
    mass: float
    com: tuple[float, float, float]


class DoctorReport(BaseModel):
    """Report produced by URDF/MJCF static model health checks."""

    robot_name: str
    source_path: str | None = None
    summary: dict[str, int]
    total_mass: float
    total_com: tuple[float, float, float]
    modules: list[ModuleMassSummary]
    issues: list[CheckIssue]
    passed: bool


class JointAlignmentRow(BaseModel):
    """Single joint row comparing URDF, MJCF, RL policy, and CAN bus configuration."""

    joint: str
    urdf_idx: int | None = None
    mjcf_idx: int | None = None
    rl_idx: int | None = None
    can_idx: int | None = None
    urdf_type: str | None = None
    mjcf_type: str | None = None
    default_pos: float | None = None
    urdf_limits: tuple[float | None, float | None] | None = None
    mjcf_limits: tuple[float | None, float | None] | None = None
    kp: float | None = None
    kd: float | None = None
    can_bus: str | None = None
    can_id: int | None = None
    direction: int | None = None
    status: Literal["ok", "warn", "error"] = "ok"


class Sim2RealReport(BaseModel):
    """Report produced by cross-artifact sim2real consistency auditing."""

    robot_name: str
    sources_present: list[str]
    alignment_table: list[JointAlignmentRow]
    index_maps: dict[str, list[int]]
    issues: list[CheckIssue]
    summary: dict[str, int]
    passed: bool


class LinkFkState(BaseModel):
    """Forward kinematics pose of a single link in world frame."""

    link: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    rpy_deg: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    matrix: list[list[float]]


class SymmetryDelta(BaseModel):
    """Mirror asymmetry vector and Euclidean norm for a left/right pair."""

    left: str
    right: str
    mirror_axis: str
    delta_xyz: tuple[float, float, float]
    norm: float


class KinematicsSnapshot(BaseModel):
    """Full FK, center-of-mass, ground clearance, and symmetry snapshot."""

    joint_positions: dict[str, float]
    links: dict[str, LinkFkState]
    total_mass: float
    com: tuple[float, float, float]
    com_ground_projection: tuple[float, float, float]
    ground_z: float
    symmetry_deltas: list[SymmetryDelta]
