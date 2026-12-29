"""Command-line interface for robokit (``rk`` / ``robokit``)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from robokit.checks.doctor import run_doctor
from robokit.checks.sim2real import run_sim2real_audit
from robokit.core.profile import init_profile_from_model, load_profile, save_profile
from robokit.core.schema import (
    CanBusConfig,
    DoctorReport,
    MotorCanConfig,
    RlPolicySpec,
    RobotModel,
    RobotProfile,
    Severity,
    Sim2RealReport,
)
from robokit.exporters.codegen import (
    export_cpp_header,
    export_isaac_lab_snippet,
    export_mujoco_snippet,
    export_python_snippet,
    export_yaml_pose,
)
from robokit.parsers.configs import load_can_mapping, load_rl_config
from robokit.parsers.mjcf import load_mjcf
from robokit.parsers.urdf import load_urdf

_MORPHOLOGY_CHOICES = [
    "wheel_legged",
    "quadruped",
    "wheeled_humanoid",
    "arm",
    "mobile_manipulator",
    "custom",
]

_PROFILE_SUFFIXES = {".yaml", ".yml"}


def _parse_pkg_paths(entries: tuple[str, ...]) -> dict[str, str]:
    result: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise click.BadParameter(
                f"Invalid --pkg-path value '{entry}'; expected format name=path."
            )
        name, path_str = entry.split("=", 1)
        name = name.strip()
        path_str = path_str.strip()
        if not name or not path_str:
            raise click.BadParameter(
                f"Invalid --pkg-path value '{entry}'; expected format name=path."
            )
        result[name] = str(Path(path_str).resolve())
    return result


def _is_profile_file(path: Path) -> bool:
    return path.suffix.lower() in _PROFILE_SUFFIXES


def _merge_pkg_paths(
    profile: RobotProfile | None, cli_pkg_paths: dict[str, str]
) -> dict[str, str]:
    merged: dict[str, str] = {}
    if profile is not None and profile.package_paths:
        merged.update(profile.package_paths)
    merged.update(cli_pkg_paths)
    return merged


def _load_target_model_and_profile(
    target: Path, cli_pkg_paths: dict[str, str]
) -> tuple[RobotModel, RobotProfile | None]:
    if _is_profile_file(target):
        profile = load_profile(target)
        if not profile.urdf:
            raise click.ClickException(
                f"Profile '{target}' does not specify a 'urdf' path."
            )
        pkg_paths = _merge_pkg_paths(profile, cli_pkg_paths)
        urdf_path = Path(profile.urdf)
        if not urdf_path.exists():
            raise click.ClickException(
                f"URDF file referenced by profile does not exist: {urdf_path}"
            )
        model = load_urdf(urdf_path, pkg_paths=pkg_paths)
        return model, profile

    if target.suffix.lower() == ".xml":
        # Support MJCF directly when passed an .xml file that is not URDF.
        text_head = target.read_text(encoding="utf-8", errors="ignore")[:500]
        if "<mujoco" in text_head:
            return load_mjcf(target), None
    return load_urdf(target, pkg_paths=cli_pkg_paths), None


def _load_sim2real_inputs(
    *,
    profile_path: Path | None,
    urdf_path: Path | None,
    mjcf_path: Path | None,
    rl_path: Path | None,
    can_path: Path | None,
    cli_pkg_paths: dict[str, str],
) -> tuple[
    RobotProfile | None,
    RobotModel | None,
    RobotModel | None,
    RlPolicySpec | None,
    list[CanBusConfig] | None,
    list[MotorCanConfig] | None,
]:
    profile: RobotProfile | None = load_profile(profile_path) if profile_path else None
    pkg_paths = _merge_pkg_paths(profile, cli_pkg_paths)

    eff_urdf = urdf_path or (Path(profile.urdf) if profile and profile.urdf else None)
    eff_mjcf = mjcf_path or (Path(profile.mjcf) if profile and profile.mjcf else None)
    eff_rl = rl_path or (
        Path(profile.rl_config) if profile and profile.rl_config else None
    )

    urdf_model = load_urdf(eff_urdf, pkg_paths=pkg_paths) if eff_urdf else None
    mjcf_model = load_mjcf(eff_mjcf) if eff_mjcf else None
    rl_spec = (
        load_rl_config(
            eff_rl,
            field_map=(profile.rl_field_map if profile and profile.rl_field_map else None),
        )
        if eff_rl
        else None
    )

    can_buses: list[CanBusConfig] | None = None
    motors: list[MotorCanConfig] | None = None
    if can_path is not None:
        can_buses, motors = load_can_mapping(can_path)
    elif profile is not None:
        if profile.can_buses or profile.motors:
            can_buses = list(profile.can_buses)
            motors = list(profile.motors)
        elif profile.can_mapping:
            can_buses, motors = load_can_mapping(Path(profile.can_mapping))

    return profile, urdf_model, mjcf_model, rl_spec, can_buses, motors


def _severity_style(sev: Severity) -> str:
    if sev == Severity.ERROR:
        return "bold red"
    if sev == Severity.WARN:
        return "yellow"
    if sev == Severity.INFO:
        return "cyan"
    return "green"


def _render_doctor_report(report: DoctorReport) -> None:
    console = Console()
    status_str = "[bold green]PASS[/]" if report.passed else "[bold red]FAIL[/]"
    console.print(
        f"Doctor Report: [bold]{report.robot_name}[/]  {status_str}  "
        f"(errors={report.summary['error']}, warns={report.summary['warn']}, info={report.summary['info']})"
    )
    console.print(
        f"Total mass: [bold]{report.total_mass:.4f} kg[/]  "
        f"CoM: ({report.total_com[0]:.4f}, {report.total_com[1]:.4f}, {report.total_com[2]:.4f}) m"
    )

    if report.modules:
        mod_table = Table(title="Module Mass Summary")
        mod_table.add_column("Module", style="bold")
        mod_table.add_column("Links", justify="right")
        mod_table.add_column("Mass (kg)", justify="right")
        mod_table.add_column("CoM (m)")
        for mod in report.modules:
            mod_table.add_row(
                mod.module,
                str(mod.link_count),
                f"{mod.mass:.4f}",
                f"({mod.com[0]:.4f}, {mod.com[1]:.4f}, {mod.com[2]:.4f})",
            )
        console.print(mod_table)

    if report.issues:
        issue_table = Table(title="Issues")
        issue_table.add_column("Severity")
        issue_table.add_column("Rule ID", style="bold")
        issue_table.add_column("Target")
        issue_table.add_column("Message")
        for issue in report.issues:
            style = _severity_style(issue.severity)
            issue_table.add_row(
                f"[{style}]{issue.severity.value.upper()}[/]",
                issue.rule_id,
                issue.target or "-",
                issue.message,
            )
        console.print(issue_table)


def _render_sim2real_report(report: Sim2RealReport) -> None:
    console = Console()
    status_str = "[bold green]PASS[/]" if report.passed else "[bold red]FAIL[/]"
    console.print(
        f"Sim2Real Audit: [bold]{report.robot_name}[/]  {status_str}  "
        f"sources={report.sources_present}  "
        f"(errors={report.summary['error']}, warns={report.summary['warn']}, info={report.summary['info']})"
    )

    if report.alignment_table:
        table = Table(title="Joint Alignment")
        table.add_column("Joint", style="bold")
        table.add_column("URDF", justify="right")
        table.add_column("MJCF", justify="right")
        table.add_column("RL", justify="right")
        table.add_column("CAN", justify="right")
        table.add_column("Type")
        table.add_column("Default", justify="right")
        table.add_column("kp/kd", justify="right")
        table.add_column("Bus:ID")
        table.add_column("Status")
        for row in report.alignment_table:
            st_style = (
                "bold red"
                if row.status == "error"
                else "yellow"
                if row.status == "warn"
                else "green"
            )
            kp_kd = (
                f"{row.kp if row.kp is not None else '-'} / "
                f"{row.kd if row.kd is not None else '-'}"
                if row.kp is not None or row.kd is not None
                else "-"
            )
            bus_id = (
                f"{row.can_bus}:{row.can_id}"
                if row.can_bus is not None or row.can_id is not None
                else "-"
            )
            table.add_row(
                row.joint,
                "-" if row.urdf_idx is None else str(row.urdf_idx),
                "-" if row.mjcf_idx is None else str(row.mjcf_idx),
                "-" if row.rl_idx is None else str(row.rl_idx),
                "-" if row.can_idx is None else str(row.can_idx),
                row.urdf_type or row.mjcf_type or "-",
                "-" if row.default_pos is None else f"{row.default_pos:.3f}",
                kp_kd,
                bus_id,
                f"[{st_style}]{row.status.upper()}[/]",
            )
        console.print(table)

    if report.index_maps:
        console.print("[bold]Index maps[/] (dst[i] = src[map[i]], -1 if missing):")
        for name, mapping in report.index_maps.items():
            console.print(f"  {name}: {mapping}")

    if report.issues:
        issue_table = Table(title="Issues")
        issue_table.add_column("Severity")
        issue_table.add_column("Rule ID", style="bold")
        issue_table.add_column("Target")
        issue_table.add_column("Message")
        for issue in report.issues:
            style = _severity_style(issue.severity)
            issue_table.add_row(
                f"[{style}]{issue.severity.value.upper()}[/]",
                issue.rule_id,
                issue.target or "-",
                issue.message,
            )
        console.print(issue_table)


@click.group(help="robokit (rk): URDF/MJCF diagnostics, sim2real audits, and offline 3D Studio.")
def main() -> None:
    """Top-level CLI entry point."""


@main.group(help="Manage shared robot_profile.yaml files.")
def profile() -> None:
    """Profile management commands."""


@profile.command("init", help="Generate a robot_profile.yaml from a URDF/xacro file.")
@click.argument("urdf", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("robot_profile.yaml"),
    show_default=True,
    help="Output path for the generated profile YAML.",
)
@click.option(
    "--morphology",
    type=click.Choice(_MORPHOLOGY_CHOICES),
    default=None,
    help="Override inferred robot morphology.",
)
@click.option(
    "--pkg-path",
    "pkg_path_entries",
    multiple=True,
    help="Explicit ROS package mapping as name=path (repeatable).",
)
def profile_init(
    urdf: Path,
    output_path: Path,
    morphology: str | None,
    pkg_path_entries: tuple[str, ...],
) -> None:
    pkg_paths = _parse_pkg_paths(pkg_path_entries)
    model = load_urdf(urdf, pkg_paths=pkg_paths)
    try:
        urdf_rel = os.path.relpath(urdf.resolve(), start=output_path.resolve().parent)
    except ValueError:
        urdf_rel = str(urdf.resolve())

    prof = init_profile_from_model(
        model, morphology=morphology, urdf_rel_path=urdf_rel
    )
    if pkg_paths:
        prof.package_paths.update(pkg_paths)
    save_profile(prof, output_path)
    click.echo(f"Wrote profile '{prof.name}' ({prof.morphology}) to {output_path}")


@main.group(help="URDF / xacro / MJCF description checks.")
def urdf() -> None:
    """URDF commands."""


@urdf.command("check", help="Run structural, inertia, geometry, and symmetry checks.")
@click.argument("target", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--pkg-path",
    "pkg_path_entries",
    multiple=True,
    help="Explicit ROS package mapping as name=path (repeatable).",
)
@click.option("--json", "as_json", is_flag=True, help="Output pure JSON to stdout.")
@click.option("--strict", is_flag=True, help="Exit with code 1 on warnings as well as errors.")
def urdf_check(
    target: Path,
    pkg_path_entries: tuple[str, ...],
    as_json: bool,
    strict: bool,
) -> None:
    pkg_paths = _parse_pkg_paths(pkg_path_entries)
    model, prof = _load_target_model_and_profile(target, pkg_paths)
    report = run_doctor(model, profile=prof)

    if as_json:
        click.echo(report.model_dump_json(indent=2))
    else:
        _render_doctor_report(report)

    has_fail = report.summary["error"] > 0 or (strict and report.summary["warn"] > 0)
    if has_fail:
        sys.exit(1)


@main.group(help="Cross-source sim2real consistency audits and code export.")
def sim2real() -> None:
    """Sim2real commands."""


@sim2real.command("audit", help="Audit consistency across URDF, MJCF, RL config, and CAN mapping.")
@click.option(
    "--profile",
    "profile_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to robot_profile.yaml.",
)
@click.option(
    "--urdf",
    "urdf_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to URDF/xacro file.",
)
@click.option(
    "--mjcf",
    "mjcf_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to MuJoCo MJCF XML file.",
)
@click.option(
    "--rl",
    "rl_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to RL policy config YAML/JSON.",
)
@click.option(
    "--can",
    "can_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to CAN mapping YAML/JSON.",
)
@click.option(
    "--pkg-path",
    "pkg_path_entries",
    multiple=True,
    help="Explicit ROS package mapping as name=path (repeatable).",
)
@click.option("--json", "as_json", is_flag=True, help="Output pure JSON to stdout.")
@click.option("--strict", is_flag=True, help="Exit with code 1 on warnings as well as errors.")
def sim2real_audit(
    profile_path: Path | None,
    urdf_path: Path | None,
    mjcf_path: Path | None,
    rl_path: Path | None,
    can_path: Path | None,
    pkg_path_entries: tuple[str, ...],
    as_json: bool,
    strict: bool,
) -> None:
    pkg_paths = _parse_pkg_paths(pkg_path_entries)
    prof, urdf_model, mjcf_model, rl_spec, can_buses, motors = _load_sim2real_inputs(
        profile_path=profile_path,
        urdf_path=urdf_path,
        mjcf_path=mjcf_path,
        rl_path=rl_path,
        can_path=can_path,
        cli_pkg_paths=pkg_paths,
    )
    if (
        urdf_model is None
        and mjcf_model is None
        and rl_spec is None
        and not can_buses
        and not motors
    ):
        raise click.ClickException(
            "No sources provided. Pass --profile and/or one of --urdf, --mjcf, --rl, --can."
        )

    report = run_sim2real_audit(
        urdf=urdf_model,
        mjcf=mjcf_model,
        rl_config=rl_spec,
        can_buses=can_buses,
        motors=motors,
        profile=prof,
    )

    if as_json:
        click.echo(report.model_dump_json(indent=2))
    else:
        _render_sim2real_report(report)

    has_fail = report.summary["error"] > 0 or (strict and report.summary["warn"] > 0)
    if has_fail:
        sys.exit(1)


@sim2real.command("export", help="Export joint order, index maps, gains, poses, and CAN tables.")
@click.option(
    "--profile",
    "profile_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to robot_profile.yaml.",
)
@click.option(
    "--urdf",
    "urdf_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to URDF/xacro file.",
)
@click.option(
    "--mjcf",
    "mjcf_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to MuJoCo MJCF XML file.",
)
@click.option(
    "--rl",
    "rl_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to RL policy config YAML/JSON.",
)
@click.option(
    "--can",
    "can_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to CAN mapping YAML/JSON.",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["cpp", "python", "isaac", "mujoco", "yaml"]),
    required=True,
    help="Export format.",
)
@click.option(
    "--pose",
    "pose_name",
    default=None,
    help="Named pose from profile.poses (e.g. stand, zero, home).",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write exported content to file instead of stdout.",
)
@click.option(
    "--pkg-path",
    "pkg_path_entries",
    multiple=True,
    help="Explicit ROS package mapping as name=path (repeatable).",
)
def sim2real_export(
    profile_path: Path | None,
    urdf_path: Path | None,
    mjcf_path: Path | None,
    rl_path: Path | None,
    can_path: Path | None,
    fmt: str,
    pose_name: str | None,
    output_path: Path | None,
    pkg_path_entries: tuple[str, ...],
) -> None:
    pkg_paths = _parse_pkg_paths(pkg_path_entries)
    prof, urdf_model, mjcf_model, rl_spec, can_buses, motors = _load_sim2real_inputs(
        profile_path=profile_path,
        urdf_path=urdf_path,
        mjcf_path=mjcf_path,
        rl_path=rl_path,
        can_path=can_path,
        cli_pkg_paths=pkg_paths,
    )
    if (
        urdf_model is None
        and mjcf_model is None
        and rl_spec is None
        and not can_buses
        and not motors
    ):
        raise click.ClickException(
            "No sources provided. Pass --profile and/or one of --urdf, --mjcf, --rl, --can."
        )

    report = run_sim2real_audit(
        urdf=urdf_model,
        mjcf=mjcf_model,
        rl_config=rl_spec,
        can_buses=can_buses,
        motors=motors,
        profile=prof,
    )
    model = urdf_model or mjcf_model
    robot_name = report.robot_name

    # Resolve selected pose dictionary
    selected_pose: dict[str, float] | None = None
    effective_pose_name = pose_name or "default"
    if pose_name is not None:
        if prof is not None and pose_name in prof.poses:
            selected_pose = {k: float(v) for k, v in prof.poses[pose_name].items()}
        elif pose_name == "zero":
            base_joints = (
                list(model.joint_order)
                if model is not None
                else [r.joint for r in report.alignment_table]
            )
            selected_pose = {j: 0.0 for j in base_joints}
        elif pose_name == "default" and rl_spec is not None and rl_spec.default_joint_pos:
            selected_pose = dict(rl_spec.default_joint_pos)
        else:
            available = sorted(prof.poses.keys()) if prof is not None else []
            raise click.ClickException(
                f"Pose '{pose_name}' not found. Available profile poses: {available or ['zero']}."
            )
    else:
        if prof is not None and "stand" in prof.poses:
            selected_pose = {k: float(v) for k, v in prof.poses["stand"].items()}
            effective_pose_name = "stand"
        elif rl_spec is not None and rl_spec.default_joint_pos:
            selected_pose = dict(rl_spec.default_joint_pos)
            effective_pose_name = "default"
        else:
            base_joints = (
                list(model.joint_order)
                if model is not None
                else [r.joint for r in report.alignment_table]
            )
            selected_pose = {j: 0.0 for j in base_joints}
            effective_pose_name = "zero"

    if fmt == "cpp":
        content = export_cpp_header(
            robot_name, report, model, pose=selected_pose, rl_config=rl_spec, motors=motors
        )
    elif fmt == "python":
        content = export_python_snippet(
            robot_name, report, model, pose=selected_pose, rl_config=rl_spec, motors=motors
        )
    elif fmt == "isaac":
        content = export_isaac_lab_snippet(
            robot_name, report, model, pose=selected_pose, rl_config=rl_spec, motors=motors
        )
    elif fmt == "mujoco":
        content = export_mujoco_snippet(
            robot_name, report, model, pose=selected_pose, rl_config=rl_spec, motors=motors
        )
    else:
        content = export_yaml_pose(effective_pose_name, selected_pose)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        click.echo(f"Exported {fmt} to {output_path}", err=True)
    else:
        click.echo(content, nl=False)


@main.command("studio", help="Launch the offline interactive Web 3D Studio.")
@click.argument("target", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host.")
@click.option("--port", default=8765, show_default=True, type=int, help="Bind port.")
@click.option("--no-browser", is_flag=True, help="Do not open a web browser automatically.")
@click.option(
    "--pkg-path",
    "pkg_path_entries",
    multiple=True,
    help="Explicit ROS package mapping as name=path (repeatable).",
)
@click.option(
    "--mjcf",
    "mjcf_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional MuJoCo MJCF XML file for sim2real checks.",
)
@click.option(
    "--rl",
    "rl_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional RL policy config YAML/JSON.",
)
@click.option(
    "--can",
    "can_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional CAN mapping YAML/JSON.",
)
def studio_cmd(
    target: Path,
    host: str,
    port: int,
    no_browser: bool,
    pkg_path_entries: tuple[str, ...],
    mjcf_path: Path | None,
    rl_path: Path | None,
    can_path: Path | None,
) -> None:
    pkg_paths = _parse_pkg_paths(pkg_path_entries)
    model, prof = _load_target_model_and_profile(target, pkg_paths)

    eff_mjcf = mjcf_path or (Path(prof.mjcf) if prof and prof.mjcf else None)
    eff_rl = rl_path or (Path(prof.rl_config) if prof and prof.rl_config else None)
    mjcf_model = load_mjcf(eff_mjcf) if eff_mjcf else None
    rl_spec = (
        load_rl_config(
            eff_rl,
            field_map=(prof.rl_field_map if prof and prof.rl_field_map else None),
        )
        if eff_rl
        else None
    )

    if can_path is not None:
        can_buses, motors = load_can_mapping(can_path)
        if prof is not None:
            prof = prof.model_copy(update={"can_buses": can_buses, "motors": motors})
        else:
            prof = RobotProfile(
                name=model.name,
                can_buses=can_buses,
                motors=motors,
            )
    elif prof is not None and not prof.can_buses and not prof.motors and prof.can_mapping:
        can_buses, motors = load_can_mapping(Path(prof.can_mapping))
        prof = prof.model_copy(update={"can_buses": can_buses, "motors": motors})

    from robokit.studio.server import run_studio

    run_studio(
        model,
        profile=prof,
        mjcf_model=mjcf_model,
        rl_config=rl_spec,
        host=host,
        port=port,
        open_browser=not no_browser,
    )


def _render_preflight_plan(prof: RobotProfile, console: Console) -> None:
    can_buses = list(prof.can_buses)
    motors = list(prof.motors)
    if not can_buses and not motors and prof.can_mapping:
        can_path = Path(prof.can_mapping)
        if can_path.exists():
            can_buses, motors = load_can_mapping(can_path)

    pf = prof.preflight
    console.print(
        f"[bold]Tool 2 Preflight Plan[/] for [bold]{prof.name}[/] "
        f"(morphology={prof.morphology}, ros_distro_hint={pf.ros_distro_hint})"
    )
    console.print(
        "[dim]Read-only safety mode: CAN probing never transmits frames; "
        "rclpy and python-can are imported lazily only during live execution.[/]"
    )

    topic_table = Table(title="Expected ROS 2 Topics")
    topic_table.add_column("Topic", style="bold")
    topic_table.add_column("Type")
    topic_table.add_column("Min Hz", justify="right")
    topic_table.add_column("Max Jitter (ms)", justify="right")
    topic_table.add_column("Required")
    if pf.expected_topics:
        for spec in pf.expected_topics:
            topic_table.add_row(
                spec.topic,
                spec.msg_type or "-",
                f"{spec.min_hz:.1f}",
                "-" if spec.max_jitter_ms is None else f"{spec.max_jitter_ms:.1f}",
                "yes" if spec.required else "no",
            )
    else:
        topic_table.add_row("-", "-", "-", "-", "-")
    console.print(topic_table)

    console.print(
        f"Required TF chains: {pf.required_tf_chains if pf.required_tf_chains else 'none'}"
    )
    console.print(
        f"IMU topic: {pf.imu_topic or 'none'} "
        f"(axis={pf.imu_expected_gravity_axis}, gravity_tol={pf.imu_gravity_tol} m/s^2)"
    )

    can_table = Table(title=f"Configured CAN Buses ({len(can_buses)}) & Motors ({len(motors)})")
    can_table.add_column("Interface", style="bold")
    can_table.add_column("Bustype")
    can_table.add_column("Bitrate", justify="right")
    can_table.add_column("Motors", justify="right")
    can_table.add_column("Description")
    if can_buses:
        counts: dict[str, int] = {}
        for m in motors:
            counts[m.bus] = counts.get(m.bus, 0) + 1
        for bus in can_buses:
            can_table.add_row(
                bus.interface,
                bus.bustype,
                str(bus.bitrate),
                str(counts.get(bus.interface, 0)),
                bus.description or "-",
            )
    else:
        can_table.add_row("-", "-", "-", "0", "-")
    console.print(can_table)


def _render_preflight_report(report: object, console: Console) -> None:
    verdict = report.verdict.value  # type: ignore[attr-defined]
    if verdict == "PASS":
        banner_style = "bold green"
        verdict_note = "SELECTED DIAGNOSTICS PASSED"
    elif verdict == "WARN":
        banner_style = "bold yellow"
        verdict_note = "CHECK WARNINGS"
    elif verdict == "INCOMPLETE":
        banner_style = "bold yellow"
        verdict_note = "NO DIAGNOSTIC LAYERS SELECTED"
    else:
        banner_style = "bold red"
        verdict_note = "DO NOT ENABLE MOTORS"

    mode_label = (
        f"mock ({report.fault_scenario})"  # type: ignore[attr-defined]
        if report.mode == "mock"  # type: ignore[attr-defined]
        else "live (read-only)"
    )
    console.print(
        f"[{banner_style}]PREFLIGHT {verdict}[/] — {verdict_note}  |  "
        f"robot=[bold]{report.robot_name}[/]  mode={mode_label}  "  # type: ignore[attr-defined]
        f"layers={report.layers_run}  "  # type: ignore[attr-defined]
        f"(errors={report.summary['error']}, warns={report.summary['warn']}, info={report.summary['info']})"  # type: ignore[attr-defined]
    )

    console.print(
        f"Evidence: {report.evidence_scope} | coverage={report.coverage}"  # type: ignore[attr-defined]
    )
    console.print("[bold]NO MOTOR ENABLE AUTHORIZATION[/]")

    if report.can_interfaces:  # type: ignore[attr-defined]
        can_table = Table(title="L1 CAN Interfaces")
        can_table.add_column("Interface", style="bold")
        can_table.add_column("State")
        can_table.add_column("CAN State")
        can_table.add_column("Bitrate", justify="right")
        can_table.add_column("TX/RX/Bus Err", justify="right")
        can_table.add_column("Driver")
        for st in report.can_interfaces:  # type: ignore[attr-defined]
            up_str = (
                "[red]MISSING[/]"
                if not st.exists
                else ("[green]UP[/]" if st.is_up else "[red]DOWN[/]")
            )
            br = "-" if st.bitrate is None else str(st.bitrate)
            can_table.add_row(
                st.interface,
                up_str,
                st.can_state or "-",
                br,
                f"{st.tx_errors}/{st.rx_errors}/{st.bus_errors}",
                st.driver or "-",
            )
        console.print(can_table)

    if report.motors:  # type: ignore[attr-defined]
        m_table = Table(title="L1 Motor Telemetry (Passive Decode)")
        m_table.add_column("Joint", style="bold")
        m_table.add_column("Bus:ID")
        m_table.add_column("Decoder")
        m_table.add_column("Online")
        m_table.add_column("Pos (rad)", justify="right")
        m_table.add_column("Safe Win")
        m_table.add_column("Temp M/R (C)", justify="right")
        m_table.add_column("Fault")
        for m in report.motors:  # type: ignore[attr-defined]
            online_str = "[green]YES[/]" if m.online else "[red]NO[/]"
            pos_str = "-" if m.position_rad is None else f"{m.position_rad:.3f}"
            if m.in_safe_init_window is True:
                win_str = "[green]OK[/]"
            elif m.in_safe_init_window is False:
                win_str = "[red]OUT[/]"
            else:
                win_str = "-"
            tm = "-" if m.temp_mos_c is None else f"{m.temp_mos_c:.0f}"
            tr = "-" if m.temp_rotor_c is None else f"{m.temp_rotor_c:.0f}"
            fault_str = (
                f"[red]{m.error_label}[/]" if m.error_code != 0 else m.error_label
            )
            m_table.add_row(
                m.joint,
                f"{m.bus}:{m.motor_id}",
                m.decoder,
                online_str,
                pos_str,
                win_str,
                f"{tm}/{tr}",
                fault_str,
            )
        console.print(m_table)

    if report.topics or report.tf_chains or report.imu is not None:  # type: ignore[attr-defined]
        t_table = Table(title=f"L2 ROS 2 Topics (distro={report.ros_distro or 'unknown'})")  # type: ignore[attr-defined]
        t_table.add_column("Topic", style="bold")
        t_table.add_column("Hz / Min", justify="right")
        t_table.add_column("Jitter / Max (ms)", justify="right")
        t_table.add_column("Req")
        t_table.add_column("Status")
        for t in report.topics:  # type: ignore[attr-defined]
            st_style = (
                "bold red"
                if t.status == "block"
                else "yellow"
                if t.status == "warn"
                else "green"
            )
            jit_str = (
                f"{'-' if t.jitter_ms is None else f'{t.jitter_ms:.2f}'} / "
                f"{'-' if t.max_jitter_ms is None else f'{t.max_jitter_ms:.1f}'}"
            )
            t_table.add_row(
                t.topic,
                f"{t.measured_hz:.1f} / {t.min_hz:.1f}",
                jit_str,
                "yes" if t.required else "no",
                f"[{st_style}]{t.status.upper()}[/]",
            )
        console.print(t_table)

        if report.tf_chains:  # type: ignore[attr-defined]
            tf_parts = []
            for chain in report.tf_chains:  # type: ignore[attr-defined]
                if chain.connected:
                    tf_parts.append(f"[green]{chain.parent}->{chain.child}[/]")
                else:
                    tf_parts.append(f"[red]{chain.parent}->{chain.child} (BROKEN)[/]")
            console.print("L2 TF Chains: " + ", ".join(tf_parts))

        if report.imu is not None:  # type: ignore[attr-defined]
            imu = report.imu  # type: ignore[attr-defined]
            if imu.gravity_norm is not None:
                orient = "[green]OK[/]" if imu.orientation_ok else "[red]SUSPECT[/]"
                gyro_str = (
                    "-" if imu.gyro_bias_norm is None else f"{imu.gyro_bias_norm:.4f} rad/s"
                )
                console.print(
                    f"L2 IMU ({imu.topic}): |g|={imu.gravity_norm:.3f} m/s^2 "
                    f"(err={imu.gravity_error:.3f}), orient={orient}, gyro_bias={gyro_str}"
                )
            else:
                console.print(f"L2 IMU ({imu.topic}): [red]NO SAMPLES[/]")

    if report.system is not None:  # type: ignore[attr-defined]
        sys_h = report.system  # type: ignore[attr-defined]
        temp_str = "-" if sys_h.max_temp_c is None else f"{sys_h.max_temp_c:.1f} C"
        sync_str = (
            "unknown"
            if sys_h.clock_synced is None
            else ("[green]synced[/]" if sys_h.clock_synced else "[yellow]unsynced[/]")
        )
        off_str = (
            "-" if sys_h.clock_offset_ms is None else f"{sys_h.clock_offset_ms:+.2f} ms"
        )
        console.print(
            f"L3 System ({sys_h.hostname}): load1m={sys_h.load_avg_1m:.2f}/{sys_h.cpu_count}c  "
            f"mem_free={sys_h.mem_free_pct:.1f}%  disk_free={sys_h.disk_free_pct:.1f}%  "
            f"max_temp={temp_str}  clock={sync_str} ({off_str})"
        )

    if report.issues:  # type: ignore[attr-defined]
        issue_table = Table(title="Issues")
        issue_table.add_column("Severity")
        issue_table.add_column("Rule ID", style="bold")
        issue_table.add_column("Target")
        issue_table.add_column("Message")
        for issue in report.issues:  # type: ignore[attr-defined]
            style = _severity_style(issue.severity)
            issue_table.add_row(
                f"[{style}]{issue.severity.value.upper()}[/]",
                issue.rule_id,
                issue.target or "-",
                issue.message,
            )
        console.print(issue_table)


@main.command("preflight", help="Run Tool 2 real-hardware/ROS 2 pre-enable safety checks.")
@click.option(
    "--profile",
    "profile_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to robot_profile.yaml.",
)
@click.option(
    "--layers",
    default="all",
    show_default=True,
    help="Comma-separated layers to run: all, can, ros2, system.",
)
@click.option("--skip-can", is_flag=True, help="Skip L1 SocketCAN & motor checks.")
@click.option("--skip-ros2", is_flag=True, help="Skip L2 ROS 2 topic/TF/IMU checks.")
@click.option("--skip-system", is_flag=True, help="Skip L3 system & clock-sync checks.")
@click.option(
    "--duration",
    "duration_s",
    type=float,
    default=None,
    help="Sampling window in seconds (overrides profile.preflight.sample_duration_s).",
)
@click.option(
    "--plan",
    "plan_only",
    is_flag=True,
    help="Only preview configured preflight checks without probing hardware.",
)
@click.option(
    "--mock",
    is_flag=True,
    help="Run offline rehearsal with synthesized CAN frames, ROS 2 data, and system stats.",
)
@click.option(
    "--fault-scenario",
    default=None,
    help="Inject a named mock fault scenario (implies --mock; see --list-scenarios).",
)
@click.option(
    "--list-scenarios",
    is_flag=True,
    help="List available built-in mock fault scenarios and exit.",
)
@click.option(
    "--snapshot",
    "snapshot_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Save a diagnostic snapshot directory or .tar.gz/.tgz archive.",
)
@click.option("--json", "as_json", is_flag=True, help="Output pure JSON to stdout.")
@click.option(
    "--strict",
    is_flag=True,
    help="Exit with code 1 on WARN (BLOCK=2, INCOMPLETE=3).",
)
def preflight_cmd(
    profile_path: Path | None,
    layers: str,
    skip_can: bool,
    skip_ros2: bool,
    skip_system: bool,
    duration_s: float | None,
    plan_only: bool,
    mock: bool,
    fault_scenario: str | None,
    list_scenarios: bool,
    snapshot_path: Path | None,
    as_json: bool,
    strict: bool,
) -> None:
    from robokit.preflight import FAULT_SCENARIOS, create_diagnostic_snapshot, run_preflight
    from robokit.preflight.models import BUILTIN_LAYERS

    console = Console()
    if list_scenarios:
        table = Table(title="Mock Preflight Fault Scenarios")
        table.add_column("Scenario", style="bold")
        table.add_column("Description")
        for name, desc in FAULT_SCENARIOS.items():
            table.add_row(name, desc)
        console.print(table)
        return

    if profile_path is None:
        default_profile = Path("robot_profile.yaml")
        if default_profile.exists():
            profile_path = default_profile
        else:
            raise click.ClickException(
                "No --profile provided and ./robot_profile.yaml was not found."
            )

    prof = load_profile(profile_path)
    if plan_only:
        _render_preflight_plan(prof, console)
        return

    valid_layers = BUILTIN_LAYERS
    if layers.strip().lower() == "all":
        selected = list(valid_layers)
    else:
        selected = list(dict.fromkeys(item.strip().lower() for item in layers.split(",") if item.strip()))
        invalid = [item for item in selected if item not in valid_layers]
        if invalid:
            raise click.ClickException(
                f"Invalid layer(s): {invalid}. Choose from 'all', 'can', 'ros2', 'system'."
            )
    if skip_can and "can" in selected:
        selected.remove("can")
    if skip_ros2 and "ros2" in selected:
        selected.remove("ros2")
    if skip_system and "system" in selected:
        selected.remove("system")

    try:
        report = run_preflight(
            prof,
            layers=selected,
            duration_s=duration_s,
            mock=mock,
            fault_scenario=fault_scenario,
            strict=strict,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    if snapshot_path is not None:
        try:
            out_snap = create_diagnostic_snapshot(
                report,
                snapshot_path,
                profile_path=profile_path,
            )
        except FileExistsError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"Saved diagnostic snapshot to {out_snap}", err=as_json)

    if as_json:
        click.echo(report.model_dump_json(indent=2))
    else:
        _render_preflight_report(report, console)

    if report.exit_code != 0:
        sys.exit(report.exit_code)


if __name__ == "__main__":
    main()
