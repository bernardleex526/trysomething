"""Deterministic checks for robot descriptions and sim2real consistency."""

from __future__ import annotations

from robokit.checks.doctor import run_doctor
from robokit.checks.sim2real import run_sim2real_audit

__all__ = ["run_doctor", "run_sim2real_audit"]
