"""L3 onboard system resources, thermal, and NTP/PTP clock-sync preflight plugin."""

from __future__ import annotations

import os
import platform
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from robokit.core.schema import CheckIssue, RobotProfile, Severity
from robokit.preflight import PreflightResult
from robokit.preflight.models import (
    SystemHealthStatus,
    apply_rule_override,
    make_issue,
    summarize_issues,
)


def _read_load_avg_1m() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        try:
            raw = Path("/proc/loadavg").read_text(encoding="utf-8").split()[0]
            return float(raw)
        except (OSError, IndexError, ValueError):
            return 0.0


def _read_cpu_usage_pct() -> float | None:
    stat_path = Path("/proc/stat")
    if not stat_path.exists():
        return None

    def _snapshot() -> tuple[int, int] | None:
        try:
            first = stat_path.read_text(encoding="utf-8").splitlines()[0].split()
            if first[0] != "cpu":
                return None
            vals = [int(v) for v in first[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return total, idle
        except (OSError, IndexError, ValueError):
            return None

    s1 = _snapshot()
    if s1 is None:
        return None
    time.sleep(0.05)
    s2 = _snapshot()
    if s2 is None:
        return None
    d_total = s2[0] - s1[0]
    d_idle = s2[1] - s1[1]
    if d_total <= 0:
        return None
    return round(max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0)), 1)


def _read_memory_mb() -> tuple[float, float, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return (0.0, 0.0, 100.0)
    kv: dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                kv[parts[0][:-1]] = int(parts[1])
    except (OSError, ValueError):
        return (0.0, 0.0, 100.0)

    total_kb = kv.get("MemTotal", 0)
    avail_kb = kv.get("MemAvailable", kv.get("MemFree", 0))
    total_mb = total_kb / 1024.0
    avail_mb = avail_kb / 1024.0
    free_pct = (avail_kb / total_kb * 100.0) if total_kb > 0 else 100.0
    return (round(total_mb, 1), round(avail_mb, 1), round(free_pct, 1))


def _read_thermal_zones() -> dict[str, float]:
    zones: dict[str, float] = {}
    thermal_root = Path("/sys/class/thermal")
    if thermal_root.exists():
        for zone in sorted(thermal_root.glob("thermal_zone*")):
            try:
                raw_temp = (zone / "temp").read_text(encoding="utf-8").strip()
                temp_c = float(raw_temp)
                if temp_c > 200.0:
                    temp_c /= 1000.0
                ztype = zone.name
                type_file = zone / "type"
                if type_file.exists():
                    label = type_file.read_text(encoding="utf-8").strip()
                    if label:
                        ztype = f"{label} ({zone.name})"
                zones[ztype] = round(temp_c, 1)
            except (OSError, ValueError):
                continue

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                for idx, line in enumerate(proc.stdout.strip().splitlines()):
                    line = line.strip()
                    if line:
                        zones[f"gpu_{idx}"] = round(float(line), 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    return zones


def parse_timedatectl_offset_ms(output: str) -> float | None:
    """Parse ``Offset:`` from ``timedatectl timesync-status`` supporting us/µs/μs/ms/s."""
    m = re.search(r"Offset:\s*([+-]?\d+(?:\.\d+)?)\s*(us|µs|μs|ms|s)\b", output)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit in ("us", "µs", "μs"):
        val /= 1000.0
    elif unit == "s":
        val *= 1000.0
    return round(val, 3)


def _read_clock_sync() -> tuple[bool | None, float | None, str | None]:
    if shutil.which("chronyc"):
        try:
            proc = subprocess.run(
                ["chronyc", "tracking"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                synced: bool | None = None
                offset_ms: float | None = None
                for line in proc.stdout.splitlines():
                    if "Leap status" in line:
                        synced = "Normal" in line
                    elif "System time" in line:
                        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*seconds\s*(slow|fast)?", line)
                        if m:
                            val = float(m.group(1)) * 1000.0
                            if m.group(2) == "slow":
                                val = -abs(val)
                            offset_ms = round(val, 3)
                if synced is not None or offset_ms is not None:
                    return synced, offset_ms, "chronyc"
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    if shutil.which("timedatectl"):
        ntp_synced: bool | None = None
        try:
            proc = subprocess.run(
                ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                val_str = proc.stdout.strip().lower()
                if val_str in ("yes", "no"):
                    ntp_synced = val_str == "yes"
        except (OSError, subprocess.SubprocessError):
            pass

        try:
            proc = subprocess.run(
                ["timedatectl", "timesync-status"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                offset_ms = parse_timedatectl_offset_ms(proc.stdout)
                if offset_ms is not None:
                    return (
                        ntp_synced if ntp_synced is not None else True,
                        offset_ms,
                        "timesyncd",
                    )
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

        if ntp_synced is not None:
            return ntp_synced, None, "timedatectl"

    return None, None, None


def collect_system_health() -> SystemHealthStatus:
    """Collect onboard host CPU, memory, disk, thermal, and clock sync telemetry."""
    cpu_count = os.cpu_count() or 1
    load_1m = round(_read_load_avg_1m(), 2)
    cpu_pct = _read_cpu_usage_pct()
    mem_total_mb, mem_avail_mb, mem_free_pct = _read_memory_mb()

    try:
        disk = shutil.disk_usage("/")
        disk_free_pct = round(disk.free / disk.total * 100.0, 1) if disk.total > 0 else 100.0
    except OSError:
        disk_free_pct = 100.0

    zones = _read_thermal_zones()
    max_temp = max(zones.values()) if zones else None
    clock_synced, clock_offset_ms, clock_source = _read_clock_sync()

    return SystemHealthStatus(
        hostname=socket.gethostname(),
        platform=platform.platform(),
        cpu_count=cpu_count,
        load_avg_1m=load_1m,
        cpu_usage_pct=cpu_pct,
        mem_total_mb=mem_total_mb,
        mem_available_mb=mem_avail_mb,
        mem_free_pct=mem_free_pct,
        disk_free_pct=disk_free_pct,
        thermal_zones=zones,
        max_temp_c=max_temp,
        clock_synced=clock_synced,
        clock_offset_ms=clock_offset_ms,
        clock_source=clock_source,
    )


def evaluate_system_health(
    health: SystemHealthStatus,
    profile: RobotProfile,
) -> PreflightResult:
    """Evaluate L3 onboard resource, thermal, and clock synchronization checks."""
    issues: list[CheckIssue] = []
    pf = profile.preflight

    _, crit_override = apply_rule_override("SYSTEM_TEMP_CRITICAL", Severity.ERROR, profile)
    _, warn_override = apply_rule_override("SYSTEM_TEMP_WARN", Severity.WARN, profile)
    temp_crit = crit_override if crit_override is not None else pf.cpu_temp_max_c
    temp_warn = warn_override if warn_override is not None else pf.cpu_temp_warn_c

    if health.max_temp_c is not None:
        if health.max_temp_c >= temp_crit:
            make_issue(
                issues,
                rule_id="SYSTEM_TEMP_CRITICAL",
                default_severity=Severity.ERROR,
                category="system",
                target=health.hostname,
                target_type="system",
                profile=profile,
                message=(
                    f"System temperature {health.max_temp_c:.1f} C exceeds critical "
                    f"limit {temp_crit:.1f} C."
                ),
                suggestion="Check cooling fan, vents, and halt heavy processes before enabling motors.",
                details={"max_temp_c": health.max_temp_c, "limit_c": temp_crit},
            )
        elif health.max_temp_c >= temp_warn:
            make_issue(
                issues,
                rule_id="SYSTEM_TEMP_WARN",
                default_severity=Severity.WARN,
                category="system",
                target=health.hostname,
                target_type="system",
                profile=profile,
                message=(
                    f"System temperature {health.max_temp_c:.1f} C exceeds warning "
                    f"threshold {temp_warn:.1f} C."
                ),
                suggestion="Monitor board thermals during high-load control/SLAM runs.",
                details={"max_temp_c": health.max_temp_c, "limit_c": temp_warn},
            )

    _, mem_override = apply_rule_override("SYSTEM_MEM_LOW", Severity.WARN, profile)
    min_mem = mem_override if mem_override is not None else pf.min_free_mem_pct
    if health.mem_free_pct < min_mem:
        make_issue(
            issues,
            rule_id="SYSTEM_MEM_LOW",
            default_severity=Severity.WARN,
            category="system",
            target=health.hostname,
            target_type="system",
            profile=profile,
            message=(
                f"Available memory {health.mem_free_pct:.1f}% is below threshold "
                f"{min_mem:.1f}% ({health.mem_available_mb:.0f} / {health.mem_total_mb:.0f} MB)."
            ),
            suggestion="Close unused nodes/apps to avoid OOM kills during operation.",
            details={"mem_free_pct": health.mem_free_pct, "threshold": min_mem},
        )

    _, disk_override = apply_rule_override("SYSTEM_DISK_LOW", Severity.WARN, profile)
    min_disk = disk_override if disk_override is not None else pf.min_free_disk_pct
    if health.disk_free_pct < min_disk:
        make_issue(
            issues,
            rule_id="SYSTEM_DISK_LOW",
            default_severity=Severity.WARN,
            category="system",
            target=health.hostname,
            target_type="system",
            profile=profile,
            message=(
                f"Free disk space {health.disk_free_pct:.1f}% is below threshold {min_disk:.1f}%."
            ),
            suggestion="Clean old rosbag/mcap recordings or snapshots.",
            details={"disk_free_pct": health.disk_free_pct, "threshold": min_disk},
        )

    _, load_override = apply_rule_override("SYSTEM_LOAD_HIGH", Severity.WARN, profile)
    max_load_per_core = load_override if load_override is not None else pf.max_load_per_core
    load_per_core = health.load_avg_1m / max(1, health.cpu_count)
    if load_per_core > max_load_per_core:
        make_issue(
            issues,
            rule_id="SYSTEM_LOAD_HIGH",
            default_severity=Severity.WARN,
            category="system",
            target=health.hostname,
            target_type="system",
            profile=profile,
            message=(
                f"1-min CPU load {health.load_avg_1m:.2f} ({load_per_core:.2f}/core) "
                f"exceeds threshold {max_load_per_core:.2f}/core."
            ),
            suggestion="Stop competing workloads to protect real-time control jitter.",
            details={"load_avg_1m": health.load_avg_1m, "cpu_count": health.cpu_count},
        )

    if health.clock_synced is False:
        make_issue(
            issues,
            rule_id="CLOCK_UNSYNCED",
            default_severity=Severity.WARN,
            category="system",
            target=health.hostname,
            target_type="system",
            profile=profile,
            message="System clock is not synchronized via NTP/PTP.",
            suggestion="Enable chrony/systemd-timesyncd or PTP for SLAM/multi-sensor timestamps.",
            details={"clock_source": health.clock_source},
        )

    _, clock_override = apply_rule_override("CLOCK_OFFSET_HIGH", Severity.ERROR, profile)
    max_offset_ms = (
        clock_override if clock_override is not None else pf.max_clock_offset_ms
    )
    if health.clock_offset_ms is not None and abs(health.clock_offset_ms) > max_offset_ms:
        make_issue(
            issues,
            rule_id="CLOCK_OFFSET_HIGH",
            default_severity=Severity.ERROR,
            category="system",
            target=health.hostname,
            target_type="system",
            profile=profile,
            message=(
                f"System clock offset {health.clock_offset_ms:.2f} ms exceeds "
                f"limit +/-{max_offset_ms:.2f} ms."
            ),
            suggestion="Force clock resync (`chronyc makestep` or PTP master check) before logging/SLAM.",
            details={
                "clock_offset_ms": health.clock_offset_ms,
                "max_clock_offset_ms": max_offset_ms,
                "clock_source": health.clock_source,
            },
        )

    summary = summarize_issues(issues)
    return PreflightResult(
        plugin_name="system",
        passed=(summary["error"] == 0),
        summary=summary,
        issues=issues,
        metadata={"hostname": health.hostname, "clock_source": health.clock_source},
    )


class SystemPreflightPlugin:
    """Live L3 onboard host and clock synchronization preflight plugin."""

    name = "system"

    def is_available(self) -> bool:
        return True

    def run(self, profile: RobotProfile, **kwargs: Any) -> PreflightResult:
        _ = kwargs
        health = collect_system_health()
        result = evaluate_system_health(health, profile)
        result.metadata["system"] = health
        return result


__all__ = [
    "SystemPreflightPlugin",
    "collect_system_health",
    "evaluate_system_health",
    "parse_timedatectl_offset_ms",
]
