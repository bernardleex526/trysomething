"""FastAPI server for the 100% offline RoboKit Web 3D Studio."""

from __future__ import annotations

import hashlib
import mimetypes
import threading
import webbrowser
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from robokit.core.math3d import compute_fk
from robokit.core.profile import (
    infer_module_groups,
    infer_symmetry_pairs,
    infer_wheel_joints,
)
from robokit.core.schema import (
    CanBusConfig,
    DoctorReport,
    GeometrySpec,
    MotorCanConfig,
    RlPolicySpec,
    RobotModel,
    RobotProfile,
    Sim2RealReport,
    SymmetryPair,
    VisualOrCollision,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_MESH_MEDIA_TYPES: dict[str, str] = {
    ".stl": "model/stl",
    ".obj": "text/plain; charset=utf-8",
    ".dae": "model/vnd.collada+xml",
}


class KinematicsRequest(BaseModel):
    """Request payload for real-time forward kinematics calculation."""

    joint_positions: dict[str, float] = Field(default_factory=dict)
    end_effectors: list[str] | None = None


class ExportRequest(BaseModel):
    """Request payload for generating config/code snippets from the current pose."""

    format: Literal["cpp", "python", "isaac", "mujoco", "yaml"]
    pose_name: str = "tuned"
    joint_positions: dict[str, float] = Field(default_factory=dict)


def _register_mesh(
    geom: GeometrySpec,
    mesh_allowlist: dict[str, Path],
    path_to_id: dict[Path, str],
) -> tuple[str | None, str | None]:
    """Register an existing resolved mesh file in the startup allowlist."""
    if geom.kind != "mesh" or not geom.resolved_path:
        return None, None
    try:
        resolved = Path(geom.resolved_path).expanduser().resolve(strict=False)
    except (OSError, ValueError):
        return None, None
    if not resolved.is_file():
        return None, None

    if resolved in path_to_id:
        mesh_id = path_to_id[resolved]
    else:
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
        mesh_id = f"m_{digest}"
        # Guard against extremely unlikely hash collisions.
        suffix = 1
        while mesh_id in mesh_allowlist and mesh_allowlist[mesh_id] != resolved:
            mesh_id = f"m_{digest}_{suffix}"
            suffix += 1
        mesh_allowlist[mesh_id] = resolved
        path_to_id[resolved] = mesh_id

    ext = resolved.suffix.lower() or None
    return f"/api/meshes/{mesh_id}", ext


def _serialize_geom_item(
    item: VisualOrCollision,
    mesh_allowlist: dict[str, Path],
    path_to_id: dict[Path, str],
) -> dict[str, Any]:
    g = item.geometry
    mesh_url, mesh_ext = _register_mesh(g, mesh_allowlist, path_to_id)
    if mesh_ext is None and g.filename:
        ext_candidate = Path(g.filename).suffix.lower()
        mesh_ext = ext_candidate or None
    return {
        "name": item.name,
        "origin": item.origin.model_dump(mode="json"),
        "material_name": item.material_name,
        "material_rgba": list(item.material_rgba) if item.material_rgba is not None else None,
        "kind": g.kind,
        "size": list(g.size) if g.size is not None else None,
        "radius": g.radius,
        "length": g.length,
        "scale": list(g.scale),
        "filename": g.filename,
        "mesh_url": mesh_url,
        "mesh_ext": mesh_ext,
    }


def _infer_end_effectors(model: RobotModel) -> list[str]:
    parents = {j.parent for j in model.joints.values()}
    leaves = [name for name in model.links if name not in parents]
    return leaves if leaves else ([model.root_link] if model.root_link in model.links else [])


def _resolve_symmetry_pairs(
    model: RobotModel,
    profile: RobotProfile | None,
) -> list[SymmetryPair]:
    if profile and profile.symmetry_pairs:
        return list(profile.symmetry_pairs)
    return infer_symmetry_pairs(list(model.links.keys()) + list(model.joints.keys()))


def _build_pose_presets(
    model: RobotModel,
    profile: RobotProfile | None,
) -> dict[str, dict[str, float]]:
    movable = list(model.joint_order)
    zero_pose = {j: 0.0 for j in movable}
    poses: dict[str, dict[str, float]] = {"zero": zero_pose}

    if profile and profile.poses:
        for pose_name, values in profile.poses.items():
            if pose_name == "zero":
                continue
            merged = dict(zero_pose)
            for jname, val in values.items():
                merged[jname] = float(val)
            poses[pose_name] = merged

    lower_pose: dict[str, float] = {}
    upper_pose: dict[str, float] = {}
    for jname in movable:
        joint = model.joints.get(jname)
        if joint and joint.joint_type in ("revolute", "prismatic") and joint.limit is not None:
            lo = joint.limit.lower
            hi = joint.limit.upper
            lower_pose[jname] = float(lo) if lo is not None else 0.0
            upper_pose[jname] = float(hi) if hi is not None else 0.0
        else:
            lower_pose[jname] = 0.0
            upper_pose[jname] = 0.0

    poses["lower_limit"] = lower_pose
    poses["upper_limit"] = upper_pose
    return poses


def _maybe_run_doctor(
    model: RobotModel,
    profile: RobotProfile | None,
    doctor_report: DoctorReport | None,
) -> DoctorReport | None:
    if doctor_report is not None:
        return doctor_report
    try:
        from robokit.checks.doctor import run_doctor
    except ImportError:
        return None
    return run_doctor(model, profile)


def _maybe_run_sim2real(
    model: RobotModel,
    profile: RobotProfile | None,
    mjcf_model: RobotModel | None,
    rl_config: RlPolicySpec | None,
    sim2real_report: Sim2RealReport | None,
) -> Sim2RealReport | None:
    if sim2real_report is not None:
        return sim2real_report
    has_profile_can = bool(profile and (profile.motors or profile.can_buses))
    if mjcf_model is None and rl_config is None and not has_profile_can:
        return None
    try:
        from robokit.checks.sim2real import run_sim2real_audit
    except ImportError:
        return None
    can_buses: list[CanBusConfig] | None = profile.can_buses if (profile and profile.can_buses) else None
    motors: list[MotorCanConfig] | None = profile.motors if (profile and profile.motors) else None
    return run_sim2real_audit(
        urdf=model if model.source_format in ("urdf", "xacro") else None,
        mjcf=mjcf_model if mjcf_model is not None else (model if model.source_format == "mjcf" else None),
        rl_config=rl_config,
        can_buses=can_buses,
        motors=motors,
        profile=profile,
    )


def create_studio_app(
    model: RobotModel,
    profile: RobotProfile | None = None,
    mjcf_model: RobotModel | None = None,
    rl_config: RlPolicySpec | None = None,
    doctor_report: DoctorReport | None = None,
    sim2real_report: Sim2RealReport | None = None,
) -> FastAPI:
    """Create a FastAPI app serving the offline RoboKit Web 3D Studio."""
    robot_name = (profile.name if profile and profile.name else model.name) or "robot"
    morphology = profile.morphology if profile else "custom"
    wheel_joints = (
        list(profile.wheel_joints)
        if (profile and profile.wheel_joints)
        else infer_wheel_joints(model)
    )
    symmetry_pairs = _resolve_symmetry_pairs(model, profile)
    end_effectors = (
        [e for e in profile.end_effectors if e in model.links]
        if (profile and profile.end_effectors)
        else _infer_end_effectors(model)
    )
    module_groups = (
        {k: list(v) for k, v in profile.module_groups.items()}
        if (profile and profile.module_groups)
        else infer_module_groups(model)
    )

    mesh_allowlist: dict[str, Path] = {}
    path_to_id: dict[Path, str] = {}

    links_payload: dict[str, Any] = {}
    for lname, link in model.links.items():
        links_payload[lname] = {
            "name": link.name,
            "inertial": link.inertial.model_dump(mode="json") if link.inertial else None,
            "visuals": [
                _serialize_geom_item(v, mesh_allowlist, path_to_id) for v in link.visuals
            ],
            "collisions": [
                _serialize_geom_item(c, mesh_allowlist, path_to_id) for c in link.collisions
            ],
        }

    joints_payload: dict[str, Any] = {}
    for jname, joint in model.joints.items():
        joints_payload[jname] = {
            "name": joint.name,
            "joint_type": joint.joint_type,
            "parent": joint.parent,
            "child": joint.child,
            "origin": joint.origin.model_dump(mode="json"),
            "axis": list(joint.axis),
            "limit": joint.limit.model_dump(mode="json") if joint.limit else None,
            "dynamics": joint.dynamics.model_dump(mode="json") if joint.dynamics else None,
            "mimic_joint": joint.mimic_joint,
            "mimic_multiplier": joint.mimic_multiplier,
            "mimic_offset": joint.mimic_offset,
        }

    poses = _build_pose_presets(model, profile)
    default_pose_name = "zero"
    initial_kinematics = compute_fk(
        model,
        joint_positions=poses[default_pose_name],
        symmetry_pairs=symmetry_pairs,
    )
    eff_doctor = _maybe_run_doctor(model, profile, doctor_report)
    eff_sim2real = _maybe_run_sim2real(model, profile, mjcf_model, rl_config, sim2real_report)

    app = FastAPI(title=f"RoboKit Studio - {robot_name}", docs_url=None, redoc_url=None)
    app.state.mesh_allowlist = mesh_allowlist

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=500, detail="Studio frontend assets not found.")
        return FileResponse(str(index_path), media_type="text/html; charset=utf-8")

    @app.get("/api/bootstrap")
    def get_bootstrap() -> dict[str, Any]:
        return {
            "robot_name": robot_name,
            "source_format": model.source_format,
            "root_link": model.root_link,
            "morphology": morphology,
            "joint_order": list(model.joint_order),
            "all_joint_order": list(model.all_joint_order),
            "wheel_joints": wheel_joints,
            "symmetry_pairs": [p.model_dump(mode="json") for p in symmetry_pairs],
            "end_effectors": end_effectors,
            "module_groups": module_groups,
            "links": links_payload,
            "joints": joints_payload,
            "poses": poses,
            "default_pose_name": default_pose_name,
            "initial_kinematics": initial_kinematics.model_dump(mode="json"),
            "doctor_report": eff_doctor.model_dump(mode="json") if eff_doctor else None,
            "sim2real_report": eff_sim2real.model_dump(mode="json") if eff_sim2real else None,
        }

    @app.post("/api/kinematics")
    def post_kinematics(req: KinematicsRequest) -> dict[str, Any]:
        snapshot = compute_fk(
            model,
            joint_positions=req.joint_positions,
            symmetry_pairs=symmetry_pairs,
        )
        return snapshot.model_dump(mode="json")

    @app.post("/api/export")
    def post_export(req: ExportRequest) -> dict[str, Any]:
        from robokit.exporters import codegen

        pose = {j: float(req.joint_positions.get(j, 0.0)) for j in model.joint_order}
        for j, v in req.joint_positions.items():
            if j not in pose:
                pose[j] = float(v)
        motors = profile.motors if (profile and profile.motors) else None

        if req.format == "yaml":
            code = codegen.export_yaml_pose(req.pose_name, pose)
        elif req.format == "cpp":
            code = codegen.export_cpp_header(
                robot_name,
                eff_sim2real,
                model,
                pose=pose,
                rl_config=rl_config,
                motors=motors,
            )
        elif req.format == "python":
            code = codegen.export_python_snippet(
                robot_name,
                eff_sim2real,
                model,
                pose=pose,
                rl_config=rl_config,
                motors=motors,
            )
        elif req.format == "isaac":
            code = codegen.export_isaac_lab_snippet(
                robot_name,
                eff_sim2real,
                model,
                pose=pose,
                rl_config=rl_config,
                motors=motors,
            )
        elif req.format == "mujoco":
            code = codegen.export_mujoco_snippet(
                robot_name,
                eff_sim2real,
                model,
                pose=pose,
                rl_config=rl_config,
                motors=motors,
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported export format: {req.format}")

        return {"format": req.format, "pose_name": req.pose_name, "code": code}

    @app.get("/api/meshes/{mesh_id}")
    def get_mesh(mesh_id: str) -> FileResponse:
        if "/" in mesh_id or "\\" in mesh_id or ".." in mesh_id:
            raise HTTPException(status_code=404, detail="Mesh not found.")
        mesh_path = mesh_allowlist.get(mesh_id)
        if mesh_path is None or not mesh_path.is_file():
            raise HTTPException(status_code=404, detail="Mesh not found.")
        ext = mesh_path.suffix.lower()
        media_type = _MESH_MEDIA_TYPES.get(ext) or mimetypes.guess_type(str(mesh_path))[0] or "application/octet-stream"
        return FileResponse(str(mesh_path), media_type=media_type)

    return app


def run_studio(
    model: RobotModel,
    profile: RobotProfile | None = None,
    mjcf_model: RobotModel | None = None,
    rl_config: RlPolicySpec | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Launch the offline RoboKit Web 3D Studio using uvicorn."""
    import uvicorn

    app = create_studio_app(
        model=model,
        profile=profile,
        mjcf_model=mjcf_model,
        rl_config=rl_config,
    )
    if open_browser:
        url = f"http://{host}:{port}"
        timer = threading.Timer(0.6, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host=host, port=port, log_level="info")
