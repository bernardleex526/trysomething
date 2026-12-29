"""Diagnostic snapshot bundler for offline reproduction of preflight failures."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import yaml

from robokit.preflight.models import PreflightReport


def _collect_git_context(repo_dir: Path | None) -> tuple[dict[str, Any], str]:
    cwd = str(repo_dir) if repo_dir is not None else None
    info: dict[str, Any] = {"available": False}
    diff_text = ""

    def _run_git(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    top = _run_git("rev-parse", "--show-toplevel")
    if top is None or top.returncode != 0:
        return info, diff_text

    head = _run_git("rev-parse", "HEAD")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    status = _run_git("status", "--short")
    diff = _run_git("diff")

    info = {
        "available": True,
        "repo_root": top.stdout.strip(),
        "commit": head.stdout.strip() if head and head.returncode == 0 else None,
        "branch": branch.stdout.strip() if branch and branch.returncode == 0 else None,
        "dirty": bool(status and status.stdout.strip()),
        "status_short": status.stdout.splitlines() if status and status.returncode == 0 else [],
    }
    if diff and diff.returncode == 0:
        diff_text = diff.stdout
    return info, diff_text


def _populate_snapshot_dir(
    root: Path,
    report: PreflightReport,
    *,
    profile_path: Path | None = None,
    repo_dir: Path | None = None,
) -> None:
    profile_dir = root / "profile"
    diag_dir = root / "diagnostics"
    profile_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    (root / "preflight_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )

    copied_files: list[str] = ["manifest.json", "preflight_report.json"]

    if profile_path is not None and profile_path.exists():
        dst_profile = profile_dir / profile_path.name
        shutil.copy2(profile_path, dst_profile)
        copied_files.append(f"profile/{profile_path.name}")

        # Include referenced can_mapping YAML if present alongside the profile.
        try:
            raw = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                can_ref = raw.get("can_mapping")
                if isinstance(can_ref, str) and can_ref.strip():
                    ref_path = Path(can_ref.strip())
                    if not ref_path.is_absolute():
                        ref_path = (profile_path.resolve().parent / ref_path).resolve()
                    if ref_path.exists() and ref_path.is_file():
                        dst_can = profile_dir / ref_path.name
                        shutil.copy2(ref_path, dst_can)
                        copied_files.append(f"profile/{ref_path.name}")
        except (OSError, yaml.YAMLError):
            pass

    (diag_dir / "can_interfaces.json").write_text(
        json.dumps([item.model_dump(mode="json") for item in report.can_interfaces], indent=2),
        encoding="utf-8",
    )
    (diag_dir / "motors.json").write_text(
        json.dumps([item.model_dump(mode="json") for item in report.motors], indent=2),
        encoding="utf-8",
    )
    (diag_dir / "ros2_summary.json").write_text(
        json.dumps(
            {
                "ros_distro": report.ros_distro,
                "topics": [item.model_dump(mode="json") for item in report.topics],
                "tf_chains": [item.model_dump(mode="json") for item in report.tf_chains],
                "imu": report.imu.model_dump(mode="json") if report.imu is not None else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (diag_dir / "system_health.json").write_text(
        json.dumps(
            report.system.model_dump(mode="json") if report.system is not None else None,
            indent=2,
        ),
        encoding="utf-8",
    )

    git_info, git_diff = _collect_git_context(
        repo_dir if repo_dir is not None else (profile_path.parent if profile_path else None)
    )
    (diag_dir / "git_info.json").write_text(json.dumps(git_info, indent=2), encoding="utf-8")
    (diag_dir / "git_diff.patch").write_text(git_diff, encoding="utf-8")
    copied_files.extend(
        [
            "diagnostics/can_interfaces.json",
            "diagnostics/motors.json",
            "diagnostics/ros2_summary.json",
            "diagnostics/system_health.json",
            "diagnostics/git_info.json",
            "diagnostics/git_diff.patch",
        ]
    )

    manifest = {
        "robot_name": report.robot_name,
        "morphology": report.morphology,
        "timestamp_utc": report.timestamp_utc,
        "mode": report.mode,
        "layers_run": report.layers_run,
        "coverage": report.coverage,
        "evidence_scope": report.evidence_scope,
        "motor_enable_authorized": report.motor_enable_authorized,
        "fault_scenario": report.fault_scenario,
        "verdict": report.verdict.value,
        "exit_code": report.exit_code,
        "summary": report.summary,
        "files": sorted(copied_files),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def create_diagnostic_snapshot(
    report: PreflightReport,
    output_path: Path,
    *,
    profile_path: Path | None = None,
    repo_dir: Path | None = None,
) -> Path:
    """Create a diagnostic snapshot as a ``.tar.gz``/``.tgz`` archive or a directory."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    name_lower = out.name.lower()
    is_archive = name_lower.endswith(".tar.gz") or name_lower.endswith(".tgz")

    if is_archive:
        with tempfile.TemporaryDirectory(prefix="robokit_snap_") as tmp:
            stage = Path(tmp)
            _populate_snapshot_dir(
                stage, report, profile_path=profile_path, repo_dir=repo_dir
            )
            with tarfile.open(out, mode="w:gz") as tar:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        tar.add(path, arcname=str(path.relative_to(stage)))
        return out

    if out.exists():
        if not out.is_dir():
            raise FileExistsError(
                f"Snapshot directory path already exists as a file: {out}"
            )
        if any(out.iterdir()):
            manifest_path = out / "manifest.json"
            is_robokit_snapshot = False
            if manifest_path.is_file():
                try:
                    existing_manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                    if (
                        isinstance(existing_manifest, dict)
                        and "robot_name" in existing_manifest
                        and "verdict" in existing_manifest
                    ):
                        is_robokit_snapshot = True
                except (OSError, json.JSONDecodeError):
                    pass
            if not is_robokit_snapshot:
                raise FileExistsError(
                    f"Refusing to overwrite non-empty directory '{out}' that is not a robokit snapshot."
                )
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    _populate_snapshot_dir(out, report, profile_path=profile_path, repo_dir=repo_dir)
    return out


__all__ = ["create_diagnostic_snapshot"]
