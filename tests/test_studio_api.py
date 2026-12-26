"""API and headless offline Playwright tests for RoboKit Web 3D Studio."""

from __future__ import annotations

import math
import re
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest
import uvicorn
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from robokit.core.profile import load_profile
from robokit.parsers.configs import load_rl_config
from robokit.parsers.mjcf import load_mjcf
from robokit.parsers.urdf import load_urdf
from robokit.studio.server import create_studio_app

REPO_ROOT = Path(__file__).resolve().parent.parent
DOG_PROFILE = REPO_ROOT / "examples" / "wheel_legged_dog" / "robot_profile.yaml"


def _create_dog_app():
    profile = load_profile(DOG_PROFILE)
    assert profile.urdf is not None
    model = load_urdf(Path(profile.urdf), pkg_paths=profile.package_paths)
    mjcf = load_mjcf(Path(profile.mjcf)) if profile.mjcf else None
    rl = (
        load_rl_config(Path(profile.rl_config), field_map=profile.rl_field_map or None)
        if profile.rl_config
        else None
    )
    return create_studio_app(model=model, profile=profile, mjcf_model=mjcf, rl_config=rl)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_studio_api_endpoints_and_mesh_security() -> None:
    app = _create_dog_app()
    client = TestClient(app)

    # Index HTML has local importmap and zero external URLs
    res_idx = client.get("/")
    assert res_idx.status_code == 200
    html = res_idx.text
    assert 'type="importmap"' in html
    assert not re.search(r"https?://", html, flags=re.IGNORECASE), "External URL found in index.html"

    # Vendored Three.js module served locally
    res_three = client.get("/static/vendor/three/three.module.min.js")
    assert res_three.status_code == 200
    assert len(res_three.content) > 100_000

    # Bootstrap payload
    res_boot = client.get("/api/bootstrap")
    assert res_boot.status_code == 200
    boot = res_boot.json()
    assert len(boot["joint_order"]) == 16
    assert "stand" in boot["poses"]
    assert "zero" in boot["poses"]
    assert boot["doctor_report"]["passed"] is True
    assert boot["sim2real_report"]["passed"] is True
    assert "initial_kinematics" in boot

    # Kinematics updates FK & CoM when a joint moves
    init_fk = boot["initial_kinematics"]
    moved = dict(boot["poses"]["zero"])
    moved["FL_thigh_joint"] = 0.8
    moved["FL_calf_joint"] = -1.2
    res_fk = client.post("/api/kinematics", json={"joint_positions": moved})
    assert res_fk.status_code == 200
    moved_fk = res_fk.json()
    assert moved_fk["com"] != init_fk["com"]
    assert not math.isclose(
        moved_fk["links"]["FL_wheel_link"]["xyz"][0],
        init_fk["links"]["FL_wheel_link"]["xyz"][0],
        abs_tol=1e-4,
    )

    # Export works for all 5 formats
    for fmt in ("cpp", "python", "isaac", "mujoco", "yaml"):
        res_exp = client.post(
            "/api/export",
            json={"format": fmt, "pose_name": "tuned", "joint_positions": moved},
        )
        assert res_exp.status_code == 200, res_exp.text
        payload = res_exp.json()
        assert payload["format"] == fmt
        assert len(payload["code"]) > 20

    # Valid allowlisted STL mesh returns 200
    mesh_urls = [
        v["mesh_url"]
        for link in boot["links"].values()
        for v in link["visuals"]
        if v.get("mesh_url")
    ]
    assert mesh_urls, "Expected at least one allowlisted STL mesh"
    res_mesh = client.get(mesh_urls[0])
    assert res_mesh.status_code == 200
    assert len(res_mesh.content) > 84

    # Unknown mesh IDs and traversal attempts return 404
    for bad in ("nonexistent_id", "../../pyproject.toml", "%2e%2e%2fpyproject.toml", "..%5cpyproject.toml"):
        res_bad = client.get(f"/api/meshes/{bad}")
        assert res_bad.status_code == 404, f"Expected 404 for {bad}, got {res_bad.status_code}"


def test_studio_playwright_offline_e2e() -> None:
    app = _create_dog_app()
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn failed to start"

    url = f"http://127.0.0.1:{port}/"
    external_attempts: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--enable-unsafe-swiftshader",
                ],
            )
            try:
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                page = context.new_page()

                def _route_handler(route):
                    req_url = route.request.url
                    parsed = urlparse(req_url)
                    if parsed.scheme in ("data", "blob"):
                        route.continue_()
                        return
                    if parsed.hostname in ("127.0.0.1", "localhost"):
                        route.continue_()
                        return
                    external_attempts.append(req_url)
                    route.abort()

                page.route("**/*", _route_handler)
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "response",
                    lambda resp: http_errors.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400
                    else None,
                )

                page.goto(url, wait_until="networkidle", timeout=20000)
                page.wait_for_selector("#studio-canvas", timeout=10000)
                page.wait_for_function(
                    "() => document.querySelector('#robot-name')?.textContent !== 'Loading…'",
                    timeout=10000,
                )
                page.wait_for_timeout(800)

                canvas_box = page.locator("#studio-canvas").bounding_box()
                assert canvas_box is not None
                assert canvas_box["width"] > 100 and canvas_box["height"] > 100

                # Exercise all display toggles
                for toggle_id in (
                    "#toggle-visual",
                    "#toggle-collision",
                    "#toggle-collision-overlay",
                    "#toggle-tf-axes",
                    "#toggle-joint-axes",
                    "#toggle-com",
                ):
                    btn = page.locator(toggle_id)
                    btn.click()
                    page.wait_for_timeout(60)
                    btn.click()
                    page.wait_for_timeout(60)

                # Click 'stand' pose preset
                initial_com = page.locator("#hud-com").text_content()
                page.locator("#pose-presets-bar button", has_text="stand").click()
                page.wait_for_timeout(400)
                stand_com = page.locator("#hud-com").text_content()
                stand_fk_html = page.locator("#fk-table-body").text_content()
                assert stand_com and stand_com != initial_com

                # Move a leg joint slider (FL_thigh_joint) and verify FK & CoM readout change
                slider = page.locator("input[type='range'][data-joint='FL_thigh_joint']")
                if slider.count() == 0:
                    slider = page.locator("input[type='range']").nth(4)
                slider.fill("0.1")
                slider.dispatch_event("input")
                slider.dispatch_event("change")
                page.wait_for_timeout(500)
                moved_com = page.locator("#hud-com").text_content()
                moved_fk_html = page.locator("#fk-table-body").text_content()
                assert moved_com != stand_com and moved_fk_html != stand_fk_html, (
                    f"Expected both CoM and FK readout to update: {stand_com} vs {moved_com}"
                )

                # Save optional verification screenshot to /tmp
                page.screenshot(path="/tmp/robokit_studio_verify.png")

                # Open Export modal and verify generated code appears
                page.locator("#btn-export-open").click()
                page.wait_for_selector("#export-modal:not(.hidden)", timeout=5000)
                page.wait_for_function(
                    "() => { const t = document.querySelector('#export-code-output')?.textContent || ''; return t.length > 20 && t !== 'Loading…'; }",
                    timeout=10000,
                )
                yaml_code = page.locator("#export-code-output").text_content() or ""
                assert "FL_hip_joint" in yaml_code

                page.locator(".fmt-tab[data-format='cpp']").click()
                page.wait_for_function(
                    "() => (document.querySelector('#export-code-output')?.textContent || '').includes('#pragma once')",
                    timeout=10000,
                )
                page.locator("#btn-export-close").click()
            finally:
                browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    assert external_attempts == [], f"Blocked external requests: {external_attempts}"
    assert page_errors == [], f"Page errors: {page_errors}"
    assert http_errors == [], f"HTTP >= 400 responses: {http_errors}"
    assert console_errors == [], f"Console errors: {console_errors}"
