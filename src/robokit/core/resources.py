"""ROS-optional URI resolution and xacro expansion."""

from __future__ import annotations

import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlparse


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _read_package_xml_name(pkg_dir: Path) -> str | None:
    pkg_xml = pkg_dir / "package.xml"
    if not pkg_xml.is_file():
        return None
    try:
        root = ET.parse(pkg_xml).getroot()
    except ET.ParseError:
        return None
    for child in root:
        if _strip_ns(child.tag) == "name" and child.text:
            return child.text.strip()
    return None


def _resolve_package_uri(
    pkg_name: str,
    rel_path: str,
    base_dir: Path | None = None,
    pkg_paths: dict[str, str] | None = None,
) -> Path | None:
    rel = Path(rel_path) if rel_path else Path()

    # 1. Explicit package_paths overrides
    if pkg_paths and pkg_name in pkg_paths:
        candidate = Path(pkg_paths[pkg_name]).expanduser() / rel
        if candidate.exists():
            return candidate.resolve()

    # 2. AMENT_PREFIX_PATH (ROS 2)
    ament_prefix = os.environ.get("AMENT_PREFIX_PATH", "")
    for prefix_str in ament_prefix.split(os.pathsep):
        if not prefix_str:
            continue
        prefix = Path(prefix_str)
        for candidate in (prefix / "share" / pkg_name / rel, prefix / pkg_name / rel):
            if candidate.exists():
                return candidate.resolve()

    # 3. ROS_PACKAGE_PATH (ROS 1 / hybrid)
    ros_pkg_path = os.environ.get("ROS_PACKAGE_PATH", "")
    for entry_str in ros_pkg_path.split(os.pathsep):
        if not entry_str:
            continue
        entry = Path(entry_str)
        if entry.name == pkg_name:
            candidate = entry / rel
            if candidate.exists():
                return candidate.resolve()
        candidate = entry / pkg_name / rel
        if candidate.exists():
            return candidate.resolve()

    # 4. Upward package.xml discovery from base_dir (works with zero ROS env sourced)
    if base_dir is not None:
        cur = base_dir.resolve()
        for parent in (cur, *cur.parents):
            if _read_package_xml_name(parent) == pkg_name:
                candidate = parent / rel
                if candidate.exists():
                    return candidate.resolve()
            sibling = parent / pkg_name
            if sibling.is_dir() and _read_package_xml_name(sibling) == pkg_name:
                candidate = sibling / rel
                if candidate.exists():
                    return candidate.resolve()

    return None


def resolve_uri(
    uri: str,
    base_dir: Path | None = None,
    pkg_paths: dict[str, str] | None = None,
) -> Path | None:
    """Resolve file://, package://, absolute, or relative URIs without requiring ROS.

    Cascade for ``package://<pkg>/<rel>``:
      1. explicit ``pkg_paths`` mapping
      2. ``AMENT_PREFIX_PATH`` / ``ROS_PACKAGE_PATH``
      3. upward ``package.xml`` scan from ``base_dir``
      4. returns ``None`` if no existing file is found
    """
    cleaned = uri.strip()
    if not cleaned:
        return None

    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        raw_path = unquote(parsed.path)
        if parsed.netloc and parsed.netloc != "localhost":
            raw_path = f"/{parsed.netloc}{raw_path}"
        candidate = Path(raw_path)
        return candidate.resolve() if candidate.exists() else None

    if cleaned.startswith("package://"):
        rest = cleaned[len("package://") :].lstrip("/")
        if "/" in rest:
            pkg_name, rel_path = rest.split("/", 1)
        else:
            pkg_name, rel_path = rest, ""
        if not pkg_name:
            return None
        return _resolve_package_uri(pkg_name, rel_path, base_dir=base_dir, pkg_paths=pkg_paths)

    path = Path(cleaned).expanduser()
    if path.is_absolute():
        return path.resolve() if path.exists() else None

    if base_dir is not None:
        candidate = Path(base_dir) / path
        if candidate.exists():
            return candidate.resolve()

    if path.exists():
        return path.resolve()
    return None


def _env_with_pkg_paths(pkg_paths: dict[str, str] | None) -> dict[str, str]:
    env = os.environ.copy()
    if not pkg_paths:
        return env
    extras: list[str] = []
    for raw_dir in pkg_paths.values():
        p = Path(raw_dir).expanduser().resolve()
        # ROS_PACKAGE_PATH accepts directories containing <pkg>/package.xml or <pkg> directly.
        extras.append(str(p.parent))
        extras.append(str(p))
    existing = env.get("ROS_PACKAGE_PATH", "")
    parts = list(dict.fromkeys([*extras, *(x for x in existing.split(os.pathsep) if x)]))
    env["ROS_PACKAGE_PATH"] = os.pathsep.join(parts)
    return env


def expand_xacro(
    path: Path,
    mappings: dict[str, str] | None = None,
    pkg_paths: dict[str, str] | None = None,
) -> str:
    """Expand a xacro file to URDF XML via Python ``xacro`` module or ``xacro`` CLI."""
    xacro_path = Path(path).resolve()
    if not xacro_path.is_file():
        raise FileNotFoundError(f"Xacro file not found: {xacro_path}")

    mapping_args = {str(k): str(v) for k, v in (mappings or {}).items()}
    old_ros_pkg_path = os.environ.get("ROS_PACKAGE_PATH")
    env = _env_with_pkg_paths(pkg_paths)

    try:
        import xacro  # type: ignore[import-untyped]
    except ImportError:
        xacro = None

    if xacro is not None:
        try:
            if pkg_paths:
                os.environ["ROS_PACKAGE_PATH"] = env["ROS_PACKAGE_PATH"]
            doc = xacro.process_file(str(xacro_path), mappings=mapping_args)
            return str(doc.toxml())
        except Exception as exc:
            raise RuntimeError(f"Failed to expand xacro '{xacro_path}' via Python module: {exc}") from exc
        finally:
            if pkg_paths:
                if old_ros_pkg_path is None:
                    os.environ.pop("ROS_PACKAGE_PATH", None)
                else:
                    os.environ["ROS_PACKAGE_PATH"] = old_ros_pkg_path

    xacro_bin = shutil.which("xacro")
    if xacro_bin is not None:
        cmd = [xacro_bin, str(xacro_path), *(f"{k}:={v}" for k, v in mapping_args.items())]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
        if proc.returncode != 0:
            raise RuntimeError(
                f"xacro CLI failed (exit {proc.returncode}) for '{xacro_path}': {proc.stderr.strip()}"
            )
        return proc.stdout

    raise RuntimeError(
        "Neither the Python 'xacro' module nor the 'xacro' CLI was found. "
        "Install xacro via 'pip install xacro' or your ROS distro package "
        "(e.g., 'sudo apt-get install ros-jazzy-xacro' or 'ros-humble-xacro'), "
        "or pass a pre-expanded .urdf file."
    )
