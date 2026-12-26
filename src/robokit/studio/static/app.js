import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { ColladaLoader } from "three/addons/loaders/ColladaLoader.js";

const state = {
  bootstrap: null,
  jointPositions: {},
  activePoseName: "zero",
  selectedTarget: null, // { type: "link"|"joint", name: string }
  selectedEndEffectors: new Set(),
  snapshot: null,
  toggles: {
    visual: true,
    collision: false,
    collisionOverlay: false,
    tfAxes: false,
    jointAxes: false,
    com: true,
    wheelSpin: false,
  },
  exportFormat: "yaml",
  kinRequestSeq: 0,
  kinTimer: null,
  lastSpinSync: 0,
  collapsedTree: new Set(),
  lastFrameTime: performance.now(),
};

const threeCtx = {
  renderer: null,
  scene: null,
  camera: null,
  controls: null,
  robotRoot: null,
  linkGroups: new Map(),      // linkName -> THREE.Group (world matrix set directly)
  linkVisuals: new Map(),     // linkName -> THREE.Group
  linkCollisions: new Map(),  // linkName -> THREE.Group
  linkAxes: new Map(),        // linkName -> THREE.Group
  linkCollMaterials: new Map(), // linkName -> { solid: [], overlay: [] }
  jointAxisHelpers: new Map(), // jointName -> THREE.Group (attached to child link or parent link origin)
  originalMaterials: new WeakMap(), // mesh -> material or array
  selectionBox: null,
  comGroup: null,
  comSphere: null,
  comLine: null,
  comRing: null,
  comCenterDot: null,
  gridHelper: null,
  robotCenter: new THREE.Vector3(0, 0, 0.25),
  robotRadius: 1.0,
  hasFramedCamera: false,
};

const stlLoader = new STLLoader();
const objLoader = new OBJLoader();
const colladaLoader = new ColladaLoader();

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmt(n, digits = 3) {
  const num = Number(n);
  if (!Number.isFinite(num)) return "—";
  return num.toFixed(digits);
}

function clamp(val, lo, hi) {
  return Math.min(hi, Math.max(lo, val));
}

function originToMatrix4(origin) {
  const xyz = origin?.xyz ?? [0, 0, 0];
  const rpy = origin?.rpy ?? [0, 0, 0];
  // URDF extrinsic XYZ == intrinsic ZYX: Rz(yaw) * Ry(pitch) * Rx(roll)
  const euler = new THREE.Euler(Number(rpy[0]) || 0, Number(rpy[1]) || 0, Number(rpy[2]) || 0, "ZYX");
  const m = new THREE.Matrix4();
  m.makeRotationFromEuler(euler);
  m.setPosition(Number(xyz[0]) || 0, Number(xyz[1]) || 0, Number(xyz[2]) || 0);
  return m;
}

function arrayToMatrix4(rows) {
  const m = new THREE.Matrix4();
  m.set(
    rows[0][0], rows[0][1], rows[0][2], rows[0][3],
    rows[1][0], rows[1][1], rows[1][2], rows[1][3],
    rows[2][0], rows[2][1], rows[2][2], rows[2][3],
    rows[3][0], rows[3][1], rows[3][2], rows[3][3]
  );
  return m;
}

function resolveJointPositionsWithMimic(basePositions) {
  const joints = state.bootstrap.joints;
  const resolved = {};
  for (const jname of state.bootstrap.all_joint_order) {
    resolved[jname] = Number(basePositions[jname] ?? 0);
  }
  for (const [k, v] of Object.entries(basePositions)) {
    if (!(k in resolved)) resolved[k] = Number(v);
  }
  const mimics = Object.values(joints).filter((j) => j.mimic_joint && j.mimic_joint in resolved);
  for (let iter = 0; iter < mimics.length; iter++) {
    let changed = false;
    for (const j of mimics) {
      const nextVal = (Number(j.mimic_multiplier ?? 1) * resolved[j.mimic_joint]) + Number(j.mimic_offset ?? 0);
      if (Math.abs(nextVal - (resolved[j.name] ?? 0)) > 1e-12) {
        resolved[j.name] = nextVal;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return resolved;
}

function computeLocalLinkMatrices(positions) {
  const { links, joints, root_link, all_joint_order } = state.bootstrap;
  const resolved = resolveJointPositionsWithMimic(positions);
  const childrenByParent = new Map();
  const hasParent = new Set();

  for (const jname of all_joint_order) {
    const j = joints[jname];
    if (!j) continue;
    if (!childrenByParent.has(j.parent)) childrenByParent.set(j.parent, []);
    childrenByParent.get(j.parent).push(j);
    hasParent.add(j.child);
  }

  const mats = new Map();
  const bfs = (start) => {
    if (!(start in links) || mats.has(start)) return;
    mats.set(start, new THREE.Matrix4().identity());
    const queue = [start];
    while (queue.length > 0) {
      const parentName = queue.shift();
      const tParent = mats.get(parentName);
      const kids = childrenByParent.get(parentName) || [];
      for (const j of kids) {
        if (!(j.child in links) || mats.has(j.child)) continue;
        const tOrig = originToMatrix4(j.origin);
        const tMot = new THREE.Matrix4().identity();
        const q = Number(resolved[j.name] ?? 0);
        const ax = j.axis ?? [1, 0, 0];
        const axisVec = new THREE.Vector3(Number(ax[0]) || 0, Number(ax[1]) || 0, Number(ax[2]) || 0);
        if (axisVec.lengthSq() > 1e-12) {
          axisVec.normalize();
          if (j.joint_type === "revolute" || j.joint_type === "continuous") {
            tMot.makeRotationAxis(axisVec, q);
          } else if (j.joint_type === "prismatic") {
            tMot.makeTranslation(axisVec.x * q, axisVec.y * q, axisVec.z * q);
          }
        }
        const tChild = new THREE.Matrix4().copy(tParent).multiply(tOrig).multiply(tMot);
        mats.set(j.child, tChild);
        queue.push(j.child);
      }
    }
  };

  if (root_link in links) bfs(root_link);
  for (const lname of Object.keys(links)) {
    if (!mats.has(lname) && !hasParent.has(lname)) bfs(lname);
  }
  for (const lname of Object.keys(links)) {
    if (!mats.has(lname)) bfs(lname);
  }
  return mats;
}

function initThree() {
  const container = $("viewport-container");
  const canvas = $("studio-canvas");
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: "default",
      preserveDrawingBuffer: true,
    });
  } catch (err) {
    $("webgl-fallback").classList.remove("hidden");
    $("webgl-fallback-msg").textContent = String(err?.message || err);
    return false;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x0d1218, 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  threeCtx.renderer = renderer;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0e141b);
  scene.fog = new THREE.Fog(0x0e141b, 8, 28);
  threeCtx.scene = scene;

  // Z-up robotics convention
  const width = Math.max(container.clientWidth, 1);
  const height = Math.max(container.clientHeight, 1);
  const camera = new THREE.PerspectiveCamera(42, width / height, 0.01, 100);
  camera.up.set(0, 0, 1);
  camera.position.set(1.8, -1.8, 1.35);
  threeCtx.camera = camera;

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 0, 0.25);
  controls.update();
  threeCtx.controls = controls;

  // Lighting
  const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.25);
  hemi.position.set(0, 0, 10);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
  keyLight.position.set(3.5, -3.0, 5.5);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
  fillLight.position.set(-3.5, 3.0, 2.5);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0x64748b, 0.4);
  rimLight.position.set(0, 4.0, -1.5);
  scene.add(rimLight);

  // XY ground grid on z = 0 (GridHelper defaults to XZ plane -> rotate +PI/2 around X)
  const grid = new THREE.GridHelper(6, 24, 0x334155, 0x1e293b);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = 0;
  scene.add(grid);
  threeCtx.gridHelper = grid;

  // Subtle world origin triad (R=X, G=Y, B=Z)
  const worldAxes = new THREE.AxesHelper(0.28);
  worldAxes.position.set(0, 0, 0.002);
  scene.add(worldAxes);

  // Robot root container
  const robotRoot = new THREE.Group();
  scene.add(robotRoot);
  threeCtx.robotRoot = robotRoot;

  // CoM marker + dashed plumb line + ground projection ring
  const comGroup = new THREE.Group();
  const comSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.032, 20, 16),
    new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 0.75,
      roughness: 0.25,
      metalness: 0.1,
      depthTest: false,
      transparent: true,
      opacity: 0.96,
    })
  );
  comSphere.renderOrder = 20;
  comGroup.add(comSphere);

  const lineGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0.2),
    new THREE.Vector3(0, 0, 0),
  ]);
  const lineMat = new THREE.LineDashedMaterial({
    color: 0xf59e0b,
    dashSize: 0.03,
    gapSize: 0.02,
    depthTest: false,
    transparent: true,
    opacity: 0.9,
  });
  const comLine = new THREE.Line(lineGeo, lineMat);
  comLine.computeLineDistances();
  comLine.renderOrder = 19;
  comGroup.add(comLine);

  const ringGeo = new THREE.RingGeometry(0.042, 0.06, 36);
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0xf59e0b,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
  });
  const comRing = new THREE.Mesh(ringGeo, ringMat);
  comRing.renderOrder = 18;
  comGroup.add(comRing);

  const dotGeo = new THREE.CircleGeometry(0.014, 24);
  const dotMat = new THREE.MeshBasicMaterial({
    color: 0xfbbf24,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.92,
    depthTest: false,
  });
  const comCenterDot = new THREE.Mesh(dotGeo, dotMat);
  comCenterDot.renderOrder = 18;
  comGroup.add(comCenterDot);

  scene.add(comGroup);
  threeCtx.comGroup = comGroup;
  threeCtx.comSphere = comSphere;
  threeCtx.comLine = comLine;
  threeCtx.comRing = comRing;
  threeCtx.comCenterDot = comCenterDot;

  // Selection highlight wireframe box
  const selHelper = new THREE.Box3Helper(new THREE.Box3(), 0x38bdf8);
  selHelper.visible = false;
  selHelper.material.depthTest = false;
  selHelper.material.transparent = true;
  selHelper.material.opacity = 0.95;
  selHelper.renderOrder = 25;
  scene.add(selHelper);
  threeCtx.selectionBox = selHelper;

  const handleResize = () => {
    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  handleResize();
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(handleResize);
    ro.observe(container);
  }
  window.addEventListener("resize", handleResize);

  const tick = (now) => {
    requestAnimationFrame(tick);
    const dt = Math.min((now - state.lastFrameTime) / 1000, 0.1);
    state.lastFrameTime = now;

    if (state.toggles.wheelSpin && state.bootstrap) {
      const wheelList = getWheelLikeJoints();
      if (wheelList.length > 0) {
        const omega = 2.4; // rad/s
        for (const jname of wheelList) {
          let next = Number(state.jointPositions[jname] ?? 0) + omega * dt;
          if (next > Math.PI) next -= 2 * Math.PI;
          state.jointPositions[jname] = next;
          updateJointInputUI(jname, next);
        }
        applyLocalFkImmediate();
        if (now - state.lastSpinSync > 250) {
          state.lastSpinSync = now;
          fetchKinematics();
        }
      }
    }

    if (state.selectedTarget && threeCtx.selectionBox?.visible) {
      updateSelectionBox();
    }
    controls.update();
    renderer.render(scene, camera);
  };
  requestAnimationFrame(tick);
  return true;
}

function getWheelLikeJoints() {
  if (!state.bootstrap) return [];
  const wheels = new Set(state.bootstrap.wheel_joints || []);
  for (const [name, j] of Object.entries(state.bootstrap.joints)) {
    if (j.joint_type === "continuous") wheels.add(name);
  }
  return Array.from(wheels).filter((n) => state.bootstrap.joints[n]);
}

function makeVisualMaterial(rgba, fallbackHex = 0x94a3b8) {
  if (Array.isArray(rgba) && rgba.length >= 3) {
    const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
    const opacity = rgba.length >= 4 ? Number(rgba[3]) : 1.0;
    return new THREE.MeshStandardMaterial({
      color,
      roughness: 0.45,
      metalness: 0.25,
      transparent: opacity < 0.99,
      opacity,
    });
  }
  return new THREE.MeshStandardMaterial({
    color: fallbackHex,
    roughness: 0.48,
    metalness: 0.3,
  });
}

function makeCollisionMaterial(isOverlay) {
  if (isOverlay) {
    return new THREE.MeshBasicMaterial({
      color: 0x22c55e,
      transparent: true,
      opacity: 0.28,
      wireframe: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
  }
  return new THREE.MeshStandardMaterial({
    color: 0xf97316,
    roughness: 0.6,
    metalness: 0.1,
    transparent: true,
    opacity: 0.88,
  });
}

function makeCollisionWireframe(geometry) {
  const wire = new THREE.LineSegments(
    new THREE.EdgesGeometry(geometry, 28),
    new THREE.LineBasicMaterial({
      color: 0x4ade80,
      transparent: true,
      opacity: 0.65,
    })
  );
  return wire;
}

function createPrimitiveGeometry(spec) {
  const kind = spec.kind;
  if (kind === "box") {
    const s = spec.size || [0.05, 0.05, 0.05];
    return new THREE.BoxGeometry(Math.max(1e-4, s[0]), Math.max(1e-4, s[1]), Math.max(1e-4, s[2]));
  }
  if (kind === "cylinder") {
    const r = Math.max(1e-4, Number(spec.radius ?? 0.03));
    const len = Math.max(1e-4, Number(spec.length ?? 0.05));
    // URDF cylinders are aligned with local Z; Three.js cylinders are Y-aligned -> rotate +PI/2 around X
    const geo = new THREE.CylinderGeometry(r, r, len, 28);
    geo.rotateX(Math.PI / 2);
    return geo;
  }
  if (kind === "sphere") {
    const r = Math.max(1e-4, Number(spec.radius ?? 0.03));
    return new THREE.SphereGeometry(r, 20, 16);
  }
  if (kind === "capsule") {
    const r = Math.max(1e-4, Number(spec.radius ?? 0.03));
    const len = Math.max(0, Number(spec.length ?? 0.06));
    const cylLen = Math.max(0, len - 2 * r);
    const geo = new THREE.CapsuleGeometry(r, cylLen, 8, 16);
    geo.rotateX(Math.PI / 2);
    return geo;
  }
  return null;
}

function addFallbackPlaceholder(container, spec, reason) {
  console.warn(`[RoboKit Studio] Mesh fallback for ${spec.filename || "mesh"}: ${reason}`);
  const geo = new THREE.BoxGeometry(0.06, 0.06, 0.06);
  const mat = new THREE.MeshBasicMaterial({
    color: 0xf59e0b,
    wireframe: true,
    transparent: true,
    opacity: 0.75,
  });
  const mesh = new THREE.Mesh(geo, mat);
  container.add(mesh);
}

function loadMeshIntoGroup(spec, holder, isCollision, linkName) {
  const url = spec.mesh_url;
  const ext = (spec.mesh_ext || "").toLowerCase();
  const scale = Array.isArray(spec.scale) && spec.scale.length === 3 ? spec.scale : [1, 1, 1];
  const mat = isCollision ? makeCollisionMaterial(state.toggles.collisionOverlay) : makeVisualMaterial(spec.material_rgba, 0x9aa5b1);

  if (!url) {
    addFallbackPlaceholder(holder, spec, "file not resolved or unavailable on server");
    return Promise.resolve();
  }

  const recordCollisionMesh = (mesh, material) => {
    if (!isCollision) return;
    if (!threeCtx.linkCollMaterials.has(linkName)) {
      threeCtx.linkCollMaterials.set(linkName, []);
    }
    threeCtx.linkCollMaterials.get(linkName).push({
      mesh,
      overlayWire: null,
      isOverlay: state.toggles.collisionOverlay,
    });
    mesh.material = material;
  };

  return new Promise((resolve) => {
    const finish = () => resolve();
    if (ext === ".stl") {
      stlLoader.load(
        url,
        (geo) => {
          if (!geo.attributes.normal) geo.computeVertexNormals();
          const mesh = new THREE.Mesh(geo, mat);
          mesh.scale.set(scale[0], scale[1], scale[2]);
          if (isCollision) {
            recordCollisionMesh(mesh, mat);
            const wire = makeCollisionWireframe(geo);
            wire.scale.copy(mesh.scale);
            wire.visible = state.toggles.collisionOverlay;
            holder.add(wire);
            threeCtx.linkCollMaterials.get(linkName).at(-1).overlayWire = wire;
          }
          holder.add(mesh);
          finish();
        },
        undefined,
        (err) => {
          addFallbackPlaceholder(holder, spec, err?.message || "STL load error");
          finish();
        }
      );
    } else if (ext === ".obj") {
      objLoader.load(
        url,
        (obj) => {
          obj.scale.set(scale[0], scale[1], scale[2]);
          obj.traverse((child) => {
            if (child.isMesh) {
              if (isCollision) {
                recordCollisionMesh(child, mat.clone());
                const wire = makeCollisionWireframe(child.geometry);
                wire.visible = state.toggles.collisionOverlay;
                child.add(wire);
                threeCtx.linkCollMaterials.get(linkName).at(-1).overlayWire = wire;
              } else {
                child.material = makeVisualMaterial(spec.material_rgba, 0x9aa5b1);
              }
            }
          });
          holder.add(obj);
          finish();
        },
        undefined,
        (err) => {
          addFallbackPlaceholder(holder, spec, err?.message || "OBJ load error");
          finish();
        }
      );
    } else if (ext === ".dae") {
      colladaLoader.load(
        url,
        (collada) => {
          const root = collada.scene;
          // Three.js ColladaLoader rotates Z_UP assets by -PI/2 around X for Y-up scenes; undo for Z-up studio.
          if (Math.abs(root.rotation.x + Math.PI / 2) < 1e-3) {
            root.rotation.x = 0;
          }
          root.scale.set(scale[0], scale[1], scale[2]);
          if (isCollision) {
            root.traverse((child) => {
              if (child.isMesh) {
                recordCollisionMesh(child, mat.clone());
                const wire = makeCollisionWireframe(child.geometry);
                wire.visible = state.toggles.collisionOverlay;
                child.add(wire);
                threeCtx.linkCollMaterials.get(linkName).at(-1).overlayWire = wire;
              }
            });
          } else if (Array.isArray(spec.material_rgba)) {
            const overrideMat = makeVisualMaterial(spec.material_rgba);
            root.traverse((child) => {
              if (child.isMesh) child.material = overrideMat;
            });
          }
          holder.add(root);
          finish();
        },
        undefined,
        (err) => {
          addFallbackPlaceholder(holder, spec, err?.message || "DAE load error");
          finish();
        }
      );
    } else {
      addFallbackPlaceholder(holder, spec, `unsupported mesh extension '${ext || "unknown"}'`);
      finish();
    }
  });
}

function buildRobotScene() {
  const { links, joints } = state.bootstrap;
  const meshPromises = [];

  for (const [linkName, link] of Object.entries(links)) {
    const linkGroup = new THREE.Group();
    linkGroup.name = `link:${linkName}`;
    linkGroup.matrixAutoUpdate = false;

    const visualGroup = new THREE.Group();
    visualGroup.name = `visual:${linkName}`;
    visualGroup.visible = state.toggles.visual;

    const collGroup = new THREE.Group();
    collGroup.name = `collision:${linkName}`;
    collGroup.visible = state.toggles.collision || state.toggles.collisionOverlay;

    const axesGroup = new THREE.AxesHelper(0.11);
    axesGroup.visible = state.toggles.tfAxes;
    linkGroup.add(visualGroup, collGroup, axesGroup);

    // Visuals
    for (const item of link.visuals || []) {
      const holder = new THREE.Group();
      const origMat = originToMatrix4(item.origin);
      holder.applyMatrix4(origMat);
      if (item.kind === "mesh") {
        meshPromises.push(loadMeshIntoGroup(item, holder, false, linkName));
      } else {
        const geo = createPrimitiveGeometry(item);
        if (geo) {
          const mat = makeVisualMaterial(item.material_rgba, 0x94a3b8);
          holder.add(new THREE.Mesh(geo, mat));
        }
      }
      visualGroup.add(holder);
    }

    // Collisions
    for (const item of link.collisions || []) {
      const holder = new THREE.Group();
      const origMat = originToMatrix4(item.origin);
      holder.applyMatrix4(origMat);
      if (item.kind === "mesh") {
        meshPromises.push(loadMeshIntoGroup(item, holder, true, linkName));
      } else {
        const geo = createPrimitiveGeometry(item);
        if (geo) {
          const mat = makeCollisionMaterial(state.toggles.collisionOverlay);
          const mesh = new THREE.Mesh(geo, mat);
          const wire = makeCollisionWireframe(geo);
          wire.visible = state.toggles.collisionOverlay;
          holder.add(mesh, wire);
          if (!threeCtx.linkCollMaterials.has(linkName)) {
            threeCtx.linkCollMaterials.set(linkName, []);
          }
          threeCtx.linkCollMaterials.get(linkName).push({
            mesh,
            overlayWire: wire,
            isOverlay: state.toggles.collisionOverlay,
          });
        }
      }
      collGroup.add(holder);
    }

    threeCtx.robotRoot.add(linkGroup);
    threeCtx.linkGroups.set(linkName, linkGroup);
    threeCtx.linkVisuals.set(linkName, visualGroup);
    threeCtx.linkCollisions.set(linkName, collGroup);
    threeCtx.linkAxes.set(linkName, axesGroup);
  }

  // Joint axis arrows (attached directly to each child link at local origin along joint axis)
  for (const [jname, joint] of Object.entries(joints)) {
    if (joint.joint_type === "fixed") continue;
    const childGroup = threeCtx.linkGroups.get(joint.child);
    if (!childGroup) continue;
    const ax = joint.axis ?? [1, 0, 0];
    const dir = new THREE.Vector3(Number(ax[0]) || 0, Number(ax[1]) || 0, Number(ax[2]) || 0);
    if (dir.lengthSq() < 1e-12) continue;
    dir.normalize();
    const color = joint.joint_type === "prismatic" ? 0x38bdf8 : joint.joint_type === "continuous" ? 0x4ade80 : 0xfbbf24;
    const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0), 0.16, color, 0.036, 0.02);
    arrow.visible = state.toggles.jointAxes;
    childGroup.add(arrow);
    threeCtx.jointAxisHelpers.set(jname, arrow);
  }

  return Promise.all(meshPromises);
}

function applyDisplayToggles() {
  const t = state.toggles;
  for (const grp of threeCtx.linkVisuals.values()) {
    grp.visible = t.visual;
  }
  const showColl = t.collision || t.collisionOverlay;
  for (const [lname, grp] of threeCtx.linkCollisions.entries()) {
    grp.visible = showColl;
    const entries = threeCtx.linkCollMaterials.get(lname) || [];
    for (const entry of entries) {
      if (entry.isOverlay !== t.collisionOverlay) {
        const m = entry.mesh.material;
        entry.mesh.material = makeCollisionMaterial(t.collisionOverlay);
        entry.isOverlay = t.collisionOverlay;
        if (m && typeof m.dispose === "function") m.dispose();
      }
      if (entry.overlayWire) entry.overlayWire.visible = t.collisionOverlay;
    }
  }
  for (const ax of threeCtx.linkAxes.values()) {
    ax.visible = t.tfAxes;
  }
  for (const arrow of threeCtx.jointAxisHelpers.values()) {
    arrow.visible = t.jointAxes;
  }
  if (threeCtx.comGroup) {
    threeCtx.comGroup.visible = t.com;
  }

  $("toggle-visual").classList.toggle("active", t.visual);
  $("toggle-collision").classList.toggle("active", t.collision);
  $("toggle-collision-overlay").classList.toggle("active", t.collisionOverlay);
  $("toggle-tf-axes").classList.toggle("active", t.tfAxes);
  $("toggle-joint-axes").classList.toggle("active", t.jointAxes);
  $("toggle-com").classList.toggle("active", t.com);
  $("toggle-wheel-spin").classList.toggle("active", t.wheelSpin);
}

function applyLocalFkImmediate() {
  const mats = computeLocalLinkMatrices(state.jointPositions);
  for (const [lname, mat] of mats.entries()) {
    const grp = threeCtx.linkGroups.get(lname);
    if (grp) {
      grp.matrix.copy(mat);
      grp.matrixWorldNeedsUpdate = true;
    }
  }
  threeCtx.robotRoot.updateMatrixWorld(true);
}

function applySnapshot(snapshot) {
  state.snapshot = snapshot;
  if (!threeCtx.renderer) return;

  for (const [lname, linkFk] of Object.entries(snapshot.links || {})) {
    const grp = threeCtx.linkGroups.get(lname);
    if (grp && Array.isArray(linkFk.matrix) && linkFk.matrix.length === 4) {
      grp.matrix.copy(arrayToMatrix4(linkFk.matrix));
      grp.matrixWorldNeedsUpdate = true;
    }
  }
  threeCtx.robotRoot.updateMatrixWorld(true);

  const com = snapshot.com || [0, 0, 0];
  const gz = Number(snapshot.ground_z ?? 0);
  threeCtx.comSphere.position.set(com[0], com[1], com[2]);
  threeCtx.comRing.position.set(com[0], com[1], gz + 0.002);
  threeCtx.comCenterDot.position.set(com[0], com[1], gz + 0.0025);

  const posAttr = threeCtx.comLine.geometry.attributes.position;
  posAttr.setXYZ(0, com[0], com[1], com[2]);
  posAttr.setXYZ(1, com[0], com[1], gz + 0.002);
  posAttr.needsUpdate = true;
  threeCtx.comLine.computeLineDistances();

  if (threeCtx.gridHelper) {
    threeCtx.gridHelper.position.z = gz;
  }

  // Update telemetry readouts
  $("hud-mass").textContent = `${fmt(snapshot.total_mass, 2)} kg`;
  $("status-mass").textContent = `Mass: ${fmt(snapshot.total_mass, 2)} kg`;
  $("hud-com").textContent = `${fmt(com[0], 3)}, ${fmt(com[1], 3)}, ${fmt(com[2], 3)}`;
  $("hud-ground-z").textContent = `${fmt(gz, 3)} m`;

  renderFkTable(snapshot);
  renderSymmetryTable(snapshot);
  if (state.selectedTarget) updateSelectionBox();
}

function fitCameraToRobot() {
  if (!threeCtx.camera || !threeCtx.controls) return;
  threeCtx.robotRoot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(threeCtx.robotRoot);
  if (box.isEmpty()) {
    threeCtx.robotCenter.set(0, 0, 0.25);
    threeCtx.robotRadius = 0.8;
  } else {
    const sphere = new THREE.Sphere();
    box.getBoundingSphere(sphere);
    threeCtx.robotCenter.copy(sphere.center);
    threeCtx.robotRadius = Math.max(sphere.radius, 0.28);
  }
  if (!threeCtx.hasFramedCamera) {
    threeCtx.hasFramedCamera = true;
    setCameraView("iso");
  }
}

function setCameraView(mode) {
  if (!threeCtx.camera || !threeCtx.controls) return;
  const c = threeCtx.robotCenter;
  const d = threeCtx.robotRadius * 2.55;
  threeCtx.controls.target.copy(c);
  if (mode === "front") {
    threeCtx.camera.position.set(c.x + d * 1.15, c.y, c.z + d * 0.12);
  } else if (mode === "side") {
    threeCtx.camera.position.set(c.x, c.y - d * 1.15, c.z + d * 0.12);
  } else if (mode === "top") {
    threeCtx.camera.position.set(c.x + 0.001, c.y - 0.001, c.z + d * 1.35);
  } else {
    // iso & reset
    threeCtx.camera.position.set(c.x + d * 0.85, c.y - d * 0.85, c.z + d * 0.62);
  }
  threeCtx.camera.up.set(0, 0, 1);
  threeCtx.controls.update();
}

function clearMeshHighlights() {
  threeCtx.robotRoot?.traverse((obj) => {
    if (obj.isMesh && threeCtx.originalMaterials.has(obj)) {
      obj.material = threeCtx.originalMaterials.get(obj);
      threeCtx.originalMaterials.delete(obj);
    }
  });
}

function resolveTargetLinkName(target) {
  if (!target) return null;
  if (target.type === "link" && threeCtx.linkGroups.has(target.name)) return target.name;
  if (target.type === "joint") {
    const j = state.bootstrap.joints[target.name];
    if (j && threeCtx.linkGroups.has(j.child)) return j.child;
  }
  if (threeCtx.linkGroups.has(target.name)) return target.name;
  const jFallback = state.bootstrap.joints[target.name];
  if (jFallback && threeCtx.linkGroups.has(jFallback.child)) return jFallback.child;
  return null;
}

function updateSelectionBox() {
  const linkName = resolveTargetLinkName(state.selectedTarget);
  if (!linkName || !threeCtx.selectionBox) {
    if (threeCtx.selectionBox) threeCtx.selectionBox.visible = false;
    return;
  }
  const grp = threeCtx.linkGroups.get(linkName);
  const box = new THREE.Box3();
  const vis = threeCtx.linkVisuals.get(linkName);
  const coll = threeCtx.linkCollisions.get(linkName);
  if (vis && vis.children.length > 0 && vis.visible) {
    box.expandByObject(vis);
  } else if (coll && coll.children.length > 0) {
    box.expandByObject(coll);
  } else {
    const pos = new THREE.Vector3().setFromMatrixPosition(grp.matrixWorld);
    box.setFromCenterAndSize(pos, new THREE.Vector3(0.08, 0.08, 0.08));
  }
  if (box.isEmpty()) {
    const pos = new THREE.Vector3().setFromMatrixPosition(grp.matrixWorld);
    box.setFromCenterAndSize(pos, new THREE.Vector3(0.08, 0.08, 0.08));
  } else {
    box.expandByScalar(0.015);
  }
  threeCtx.selectionBox.box.copy(box);
  threeCtx.selectionBox.visible = true;
}

function selectTarget(type, name) {
  clearMeshHighlights();
  if (!name) {
    state.selectedTarget = null;
    $("hud-selection-row").classList.add("hidden");
    if (threeCtx.selectionBox) threeCtx.selectionBox.visible = false;
    updateSelectedClasses();
    return;
  }
  state.selectedTarget = { type, name };
  const linkName = resolveTargetLinkName(state.selectedTarget);
  if (linkName) {
    const vis = threeCtx.linkVisuals.get(linkName);
    vis?.traverse((obj) => {
      if (obj.isMesh && obj.material && !threeCtx.originalMaterials.has(obj)) {
        threeCtx.originalMaterials.set(obj, obj.material);
        const cloned = obj.material.clone();
        if ("emissive" in cloned) {
          cloned.emissive = new THREE.Color(0x38bdf8);
          cloned.emissiveIntensity = 0.45;
        } else if ("color" in cloned) {
          cloned.color = new THREE.Color(0x38bdf8);
        }
        obj.material = cloned;
      }
    });
  }
  $("hud-selection-row").classList.remove("hidden");
  $("hud-selection").textContent = name;
  updateSelectionBox();
  updateSelectedClasses();
}

function updateSelectedClasses() {
  const name = state.selectedTarget?.name || null;
  document.querySelectorAll("[data-select-name]").forEach((el) => {
    el.classList.toggle("selected", name !== null && el.getAttribute("data-select-name") === name);
  });
}

async function fetchKinematics() {
  const seq = ++state.kinRequestSeq;
  try {
    const resp = await fetch("/api/kinematics", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        joint_positions: state.jointPositions,
        end_effectors: Array.from(state.selectedEndEffectors),
      }),
    });
    if (!resp.ok) return;
    const snap = await resp.json();
    if (seq !== state.kinRequestSeq) return;
    applySnapshot(snap);
  } catch (err) {
    console.warn("[RoboKit Studio] FK request failed:", err);
  }
}

function scheduleKinematics(immediate = false) {
  if (state.kinTimer) {
    clearTimeout(state.kinTimer);
    state.kinTimer = null;
  }
  if (immediate) {
    fetchKinematics();
  } else {
    state.kinTimer = setTimeout(() => {
      state.kinTimer = null;
      fetchKinematics();
    }, 35);
  }
}

/* ---------------- UI Rendering ---------------- */

function renderHeader() {
  const b = state.bootstrap;
  $("robot-name").textContent = b.robot_name;
  $("morphology-badge").textContent = b.morphology;
  $("format-badge").textContent = b.source_format.toUpperCase();
  $("status-dof").textContent = `DOF: ${b.joint_order.length}`;

  const doc = b.doctor_report;
  const docEl = $("status-doctor");
  if (doc) {
    const e = doc.summary?.error ?? 0;
    const w = doc.summary?.warn ?? 0;
    docEl.textContent = `Doctor: ${e}E / ${w}W`;
    docEl.className = `pill ${e > 0 ? "pill-error" : w > 0 ? "pill-warn" : "pill-ok"}`;
    const badge = $("badge-doctor-count");
    badge.textContent = String(e + w);
    badge.className = `count-badge ${e > 0 ? "has-error" : w > 0 ? "has-warn" : "is-clean"}`;
  } else {
    docEl.textContent = "Doctor: n/a";
  }

  const s2r = b.sim2real_report;
  const s2rEl = $("status-sim2real");
  if (s2r) {
    const e = s2r.summary?.error ?? 0;
    const w = s2r.summary?.warn ?? 0;
    s2rEl.textContent = `Sim2Real: ${e}E / ${w}W`;
    s2rEl.className = `pill ${e > 0 ? "pill-error" : w > 0 ? "pill-warn" : "pill-ok"}`;
    const badge = $("badge-sim2real-count");
    badge.textContent = String(e + w);
    badge.className = `count-badge ${e > 0 ? "has-error" : w > 0 ? "has-warn" : "is-clean"}`;
  } else {
    s2rEl.textContent = "Sim2Real: none";
    const badge = $("badge-sim2real-count");
    badge.textContent = "0";
    badge.className = "count-badge";
  }
}

function renderTree() {
  const container = $("tree-container");
  const filter = ($("tree-filter").value || "").trim().toLowerCase();
  const { links, joints, root_link, all_joint_order } = state.bootstrap;

  const childrenByParent = new Map();
  for (const jname of all_joint_order) {
    const j = joints[jname];
    if (!j) continue;
    if (!childrenByParent.has(j.parent)) childrenByParent.set(j.parent, []);
    childrenByParent.get(j.parent).push(j);
  }

  const rows = [];
  const visited = new Set();

  const walkLink = (lname, depth) => {
    if (visited.has(lname) || !(lname in links)) return;
    visited.add(lname);
    const link = links[lname];
    const kids = childrenByParent.get(lname) || [];
    const mass = link.inertial?.mass ?? 0;
    const matches = !filter || lname.toLowerCase().includes(filter);
    const isCollapsed = state.collapsedTree.has(lname) && !filter;
    const hasKids = kids.length > 0;
    if (matches) {
      rows.push(`
        <div class="tree-row" data-select-name="${escapeHtml(lname)}" data-select-type="link" style="padding-left:${6 + depth * 12}px">
          <span class="tree-caret" data-toggle-link="${escapeHtml(lname)}">${hasKids ? (isCollapsed ? "▸" : "▾") : "·"}</span>
          <span class="tree-icon tree-icon-link">L</span>
          <span class="tree-label">${escapeHtml(lname)}</span>
          <span class="tree-meta">${mass > 0 ? `${fmt(mass, 2)}kg` : ""}</span>
        </div>
      `);
    }
    if (!isCollapsed) {
      for (const j of kids) {
        const jMatch = !filter || j.name.toLowerCase().includes(filter);
        if (jMatch) {
          rows.push(`
            <div class="tree-row" data-select-name="${escapeHtml(j.name)}" data-select-type="joint" style="padding-left:${6 + (depth + 1) * 12}px">
              <span class="tree-caret">·</span>
              <span class="tree-icon tree-icon-joint">J</span>
              <span class="tree-label">${escapeHtml(j.name)}</span>
              <span class="tree-meta">${escapeHtml(j.joint_type.slice(0, 4))}</span>
            </div>
          `);
        }
        walkLink(j.child, depth + 2);
      }
    }
  };

  if (root_link) walkLink(root_link, 0);
  for (const lname of Object.keys(links)) {
    if (!visited.has(lname)) walkLink(lname, 0);
  }
  container.innerHTML = rows.join("") || `<div class="empty-state">No matching links or joints</div>`;

  container.querySelectorAll("[data-toggle-link]").forEach((caret) => {
    caret.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const lname = caret.getAttribute("data-toggle-link");
      if (state.collapsedTree.has(lname)) state.collapsedTree.delete(lname);
      else state.collapsedTree.add(lname);
      renderTree();
      updateSelectedClasses();
    });
  });

  container.querySelectorAll(".tree-row").forEach((row) => {
    row.addEventListener("click", () => {
      selectTarget(row.getAttribute("data-select-type"), row.getAttribute("data-select-name"));
    });
  });
  updateSelectedClasses();
}

function selectIssueTarget(iss, defaultType) {
  if (!iss) return;
  const candidates = [];
  if (iss.target) {
    candidates.push(iss.target);
    if (String(iss.target).includes("<->")) {
      candidates.push(...String(iss.target).split("<->").map((s) => s.trim()).filter(Boolean));
    }
  }
  const d = iss.details || {};
  if (d.left) candidates.push(String(d.left));
  if (d.right) candidates.push(String(d.right));
  if (d.joint) candidates.push(String(d.joint));
  if (Array.isArray(d.joints)) {
    for (const j of d.joints) {
      if (j) candidates.push(String(j));
    }
  }
  const links = state.bootstrap?.links || {};
  const joints = state.bootstrap?.joints || {};
  for (const cand of candidates) {
    if (cand in joints) {
      selectTarget("joint", cand);
      return;
    }
    if (cand in links) {
      selectTarget("link", cand);
      return;
    }
  }
  if (iss.target) {
    selectTarget(defaultType, iss.target);
  }
}

function renderDoctorTab() {
  const report = state.bootstrap.doctor_report;
  const summaryEl = $("doctor-summary-card");
  const modEl = $("doctor-modules");
  const issuesEl = $("doctor-issues");

  if (!report) {
    summaryEl.innerHTML = "";
    modEl.innerHTML = "";
    issuesEl.innerHTML = `<div class="empty-state">Doctor report unavailable.</div>`;
    return;
  }

  const e = report.summary?.error ?? 0;
  const w = report.summary?.warn ?? 0;
  const inf = report.summary?.info ?? 0;
  summaryEl.innerHTML = `
    <div class="summary-box err"><span class="num">${e}</span><span class="lbl">Errors</span></div>
    <div class="summary-box wrn"><span class="num">${w}</span><span class="lbl">Warnings</span></div>
    <div class="summary-box inf"><span class="num">${inf}</span><span class="lbl">Info</span></div>
  `;

  if (Array.isArray(report.modules) && report.modules.length > 0) {
    const mrows = report.modules
      .map(
        (m) => `<tr><td>${escapeHtml(m.module)}</td><td>${m.link_count}</td><td>${fmt(m.mass, 2)}</td></tr>`
      )
      .join("");
    modEl.innerHTML = `
      <div class="mini-title">Module Mass Summary</div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Module</th><th>Links</th><th>Mass (kg)</th></tr></thead>
          <tbody>${mrows}</tbody>
        </table>
      </div>
    `;
  } else {
    modEl.innerHTML = "";
  }

  const issues = report.issues || [];
  if (issues.length === 0) {
    issuesEl.innerHTML = `<div class="empty-state clean">All static model health checks passed (0 issues).</div>`;
    return;
  }

  issuesEl.innerHTML = issues
    .map(
      (iss, idx) => `
      <div class="issue-card sev-${escapeHtml(iss.severity)}" data-issue-idx="${idx}">
        <div class="issue-head">
          <span class="issue-rule">${escapeHtml(iss.rule_id)}</span>
          <span class="pill pill-${iss.severity === "error" ? "error" : iss.severity === "warn" ? "warn" : "accent"}">${escapeHtml(iss.severity)}</span>
        </div>
        ${iss.target ? `<div class="issue-target">${escapeHtml(iss.target)}</div>` : ""}
        <div class="issue-msg">${escapeHtml(iss.message)}</div>
        ${iss.suggestion ? `<div class="issue-hint">${escapeHtml(iss.suggestion)}</div>` : ""}
      </div>
    `
    )
    .join("");

  issuesEl.querySelectorAll(".issue-card").forEach((card) => {
    card.addEventListener("click", () => {
      const iss = issues[Number(card.getAttribute("data-issue-idx"))];
      if (!iss) return;
      const ttype = iss.target_type === "joint" || iss.target_type === "motor" ? "joint" : "link";
      selectIssueTarget(iss, ttype);
    });
  });
}

function renderSim2RealTab() {
  const report = state.bootstrap.sim2real_report;
  const summaryEl = $("sim2real-summary-card");
  const issuesEl = $("sim2real-issues");
  const alignEl = $("sim2real-alignment");

  if (!report) {
    summaryEl.innerHTML = "";
    alignEl.innerHTML = "";
    issuesEl.innerHTML = `<div class="empty-state">No MJCF, RL policy, or CAN mapping loaded for Sim2Real audit.</div>`;
    return;
  }

  const e = report.summary?.error ?? 0;
  const w = report.summary?.warn ?? 0;
  const inf = report.summary?.info ?? 0;
  summaryEl.innerHTML = `
    <div class="summary-box err"><span class="num">${e}</span><span class="lbl">Errors</span></div>
    <div class="summary-box wrn"><span class="num">${w}</span><span class="lbl">Warnings</span></div>
    <div class="summary-box inf"><span class="num">${inf}</span><span class="lbl">Info</span></div>
  `;

  const issues = report.issues || [];
  if (issues.length === 0) {
    issuesEl.innerHTML = `<div class="empty-state clean">Sim2Real audit passed across [${escapeHtml((report.sources_present || []).join(", "))}].</div>`;
  } else {
    issuesEl.innerHTML = issues
      .map(
        (iss, idx) => `
        <div class="issue-card sev-${escapeHtml(iss.severity)}" data-s2r-idx="${idx}">
          <div class="issue-head">
            <span class="issue-rule">${escapeHtml(iss.rule_id)}</span>
            <span class="pill pill-${iss.severity === "error" ? "error" : iss.severity === "warn" ? "warn" : "accent"}">${escapeHtml(iss.severity)}</span>
          </div>
          ${iss.target ? `<div class="issue-target">${escapeHtml(iss.target)}</div>` : ""}
          <div class="issue-msg">${escapeHtml(iss.message)}</div>
          ${iss.suggestion ? `<div class="issue-hint">${escapeHtml(iss.suggestion)}</div>` : ""}
        </div>
      `
      )
      .join("");

    issuesEl.querySelectorAll(".issue-card").forEach((card) => {
      card.addEventListener("click", () => {
        const iss = issues[Number(card.getAttribute("data-s2r-idx"))];
        if (!iss) return;
        selectIssueTarget(iss, "joint");
      });
    });
  }

  const rows = report.alignment_table || [];
  if (rows.length > 0) {
    const body = rows
      .map(
        (r) => `
        <tr>
          <td class="cell-link" data-align-joint="${escapeHtml(r.joint)}">${escapeHtml(r.joint)}</td>
          <td>${r.urdf_idx ?? "—"}</td>
          <td>${r.mjcf_idx ?? "—"}</td>
          <td>${r.rl_idx ?? "—"}</td>
          <td>${r.can_id !== null && r.can_id !== undefined ? `${escapeHtml(r.can_bus || "")}:${r.can_id}` : "—"}</td>
          <td class="${r.status === "error" ? "norm-err" : r.status === "warn" ? "norm-warn" : "norm-ok"}">${escapeHtml(r.status)}</td>
        </tr>
      `
      )
      .join("");
    alignEl.innerHTML = `
      <div class="mini-title">Alignment (${escapeHtml((report.sources_present || []).join(" · "))})</div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Joint</th><th>U</th><th>M</th><th>R</th><th>CAN</th><th>St</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    `;
    alignEl.querySelectorAll("[data-align-joint]").forEach((td) => {
      td.addEventListener("click", () => selectTarget("joint", td.getAttribute("data-align-joint")));
    });
  } else {
    alignEl.innerHTML = "";
  }
}

function renderPosePresets() {
  const bar = $("pose-presets-bar");
  const presets = Object.keys(state.bootstrap.poses || {});
  bar.innerHTML = presets
    .map(
      (name) =>
        `<button class="preset-btn ${name === state.activePoseName ? "active" : ""}" data-pose="${escapeHtml(name)}" type="button">${escapeHtml(name)}</button>`
    )
    .join("");
  bar.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pname = btn.getAttribute("data-pose");
      applyPosePreset(pname);
    });
  });
  $("active-pose-label").textContent = state.activePoseName;
}

function applyPosePreset(poseName) {
  const preset = state.bootstrap.poses?.[poseName];
  if (!preset) return;
  state.activePoseName = poseName;
  for (const jname of state.bootstrap.joint_order) {
    const val = Number(preset[jname] ?? 0);
    state.jointPositions[jname] = val;
    updateJointInputUI(jname, val);
  }
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-pose") === poseName);
  });
  $("active-pose-label").textContent = poseName;
  applyLocalFkImmediate();
  scheduleKinematics(true);
}

function groupMovableJoints() {
  const { joint_order, joints, module_groups, wheel_joints } = state.bootstrap;
  const groups = new Map();
  const assigned = new Set();

  // Prefer explicit module_groups if they map joint names
  for (const [gname, members] of Object.entries(module_groups || {})) {
    const jMembers = members.filter((m) => joints[m] && joint_order.includes(m));
    if (jMembers.length > 0) {
      groups.set(gname, jMembers);
      jMembers.forEach((m) => assigned.add(m));
    }
  }

  // Group remaining wheel joints together
  const remainingWheels = (wheel_joints || []).filter((j) => !assigned.has(j) && joint_order.includes(j));
  if (remainingWheels.length > 0) {
    groups.set("wheels", remainingWheels);
    remainingWheels.forEach((m) => assigned.add(m));
  }

  // Group remaining joints by prefix (FL/FR/RL/RR/arm/etc.)
  for (const jname of joint_order) {
    if (assigned.has(jname)) continue;
    let bucket = "joints";
    const prefixMatch = jname.match(/^(FL|FR|RL|RR|BL|BR|left|right)_/i);
    if (prefixMatch) {
      bucket = prefixMatch[1].toUpperCase();
    } else if (/wheel/i.test(jname)) {
      bucket = "wheels";
    } else if (/leg|hip|thigh|calf|knee/i.test(jname)) {
      bucket = "legs";
    } else if (/arm|shoulder|elbow|wrist|joint\d/i.test(jname)) {
      bucket = "arm";
    }
    if (!groups.has(bucket)) groups.set(bucket, []);
    groups.get(bucket).push(jname);
  }
  return groups;
}

function getLimitStatus(joint, value) {
  if (joint.joint_type !== "revolute" && joint.joint_type !== "prismatic") return "";
  const lo = joint.limit?.lower;
  const hi = joint.limit?.upper;
  if (lo === null || lo === undefined || hi === null || hi === undefined) return "";
  const span = hi - lo;
  if (span <= 0) return "";
  if (value <= lo + 1e-4 || value >= hi - 1e-4) return "at-limit";
  const margin = Math.min(0.05, span * 0.06);
  if (value <= lo + margin || value >= hi - margin) return "near-limit";
  return "";
}

function renderJointControls() {
  const container = $("joint-groups-container");
  const { joint_order, joints } = state.bootstrap;
  $("joint-count-meta").textContent = `${joint_order.length} joints`;

  const groups = groupMovableJoints();
  const html = [];

  for (const [gname, jlist] of groups.entries()) {
    const rows = jlist
      .map((jname) => {
        const j = joints[jname];
        const val = Number(state.jointPositions[jname] ?? 0);
        const isBounded = (j.joint_type === "revolute" || j.joint_type === "prismatic") && j.limit?.lower !== null && j.limit?.lower !== undefined && j.limit?.upper !== null && j.limit?.upper !== undefined;
        const lo = isBounded ? Number(j.limit.lower) : -Math.PI;
        const hi = isBounded ? Number(j.limit.upper) : Math.PI;
        const step = j.joint_type === "prismatic" ? "0.005" : "0.01";
        const limitClass = getLimitStatus(j, val);
        const unit = j.joint_type === "prismatic" ? "m" : "°";
        const secondaryVal = j.joint_type === "prismatic" ? `${fmt(val, 3)}m` : `${fmt((val * 180) / Math.PI, 1)}°`;
        const limText = isBounded ? `[${fmt(lo, 2)}, ${fmt(hi, 2)}]` : "continuous (−∞, +∞)";

        return `
          <div class="joint-row ${limitClass}" id="jrow-${escapeHtml(jname)}" data-select-name="${escapeHtml(jname)}">
            <div class="joint-row-top">
              <span class="joint-name" data-pick-joint="${escapeHtml(jname)}" title="${escapeHtml(jname)}">${escapeHtml(jname)}</span>
              <div class="joint-badges">
                <span class="joint-deg" id="jdeg-${escapeHtml(jname)}">${secondaryVal}</span>
                <span class="joint-type">${escapeHtml(j.joint_type.slice(0, 4))}</span>
              </div>
            </div>
            <div class="joint-row-ctrl">
              <input
                type="range"
                class="joint-slider"
                id="jslider-${escapeHtml(jname)}"
                data-joint="${escapeHtml(jname)}"
                min="${lo}"
                max="${hi}"
                step="${step}"
                value="${clamp(val, lo, hi)}"
              >
              <input
                type="number"
                class="joint-num"
                id="jnum-${escapeHtml(jname)}"
                data-joint="${escapeHtml(jname)}"
                step="${step}"
                value="${val.toFixed(3)}"
              >
            </div>
            <div class="joint-limits">
              <span>${limText}</span>
              <span>${j.mimic_joint ? `mimic: ${escapeHtml(j.mimic_joint)}` : `axis [${j.axis.map((v) => fmt(v, 0)).join(",")}]`}</span>
            </div>
          </div>
        `;
      })
      .join("");

    html.push(`
      <div class="joint-group">
        <div class="joint-group-header">
          <span>${escapeHtml(gname)}</span>
          <span>${jlist.length}</span>
        </div>
        <div class="joint-group-body">${rows}</div>
      </div>
    `);
  }

  container.innerHTML = html.join("") || `<div class="empty-state">No movable joints</div>`;

  container.querySelectorAll(".joint-group-header").forEach((hdr) => {
    hdr.addEventListener("click", () => hdr.parentElement.classList.toggle("collapsed"));
  });

  container.querySelectorAll("[data-pick-joint]").forEach((el) => {
    el.addEventListener("click", () => selectTarget("joint", el.getAttribute("data-pick-joint")));
  });

  const handleJointChange = (jname, rawVal) => {
    const num = Number(rawVal);
    if (!Number.isFinite(num)) return;
    state.jointPositions[jname] = num;
    state.activePoseName = "custom";
    $("active-pose-label").textContent = "custom";
    document.querySelectorAll(".preset-btn").forEach((btn) => btn.classList.remove("active"));
    updateJointInputUI(jname, num);
    applyLocalFkImmediate();
    scheduleKinematics(false);
  };

  container.querySelectorAll(".joint-slider").forEach((slider) => {
    slider.addEventListener("input", () => handleJointChange(slider.getAttribute("data-joint"), slider.value));
  });
  container.querySelectorAll(".joint-num").forEach((input) => {
    input.addEventListener("input", () => handleJointChange(input.getAttribute("data-joint"), input.value));
    input.addEventListener("change", () => handleJointChange(input.getAttribute("data-joint"), input.value));
  });
}

function updateJointInputUI(jname, val) {
  const j = state.bootstrap.joints[jname];
  if (!j) return;
  const slider = $(`jslider-${jname}`);
  const num = $(`jnum-${jname}`);
  const deg = $(`jdeg-${jname}`);
  const row = $(`jrow-${jname}`);

  if (slider) {
    const lo = Number(slider.min);
    const hi = Number(slider.max);
    slider.value = String(clamp(val, lo, hi));
  }
  if (num && document.activeElement !== num) {
    num.value = val.toFixed(3);
  }
  if (deg) {
    deg.textContent = j.joint_type === "prismatic" ? `${fmt(val, 3)}m` : `${fmt((val * 180) / Math.PI, 1)}°`;
  }
  if (row) {
    row.classList.remove("near-limit", "at-limit");
    const cls = getLimitStatus(j, val);
    if (cls) row.classList.add(cls);
  }
}

function renderEndEffectorSelector() {
  const container = $("ee-selector");
  const links = Object.keys(state.bootstrap.links);
  const candidates = new Set(state.bootstrap.end_effectors || []);
  // Also include leaf links so users can pick any relevant frame cleanly
  const parents = new Set(Object.values(state.bootstrap.joints).map((j) => j.parent));
  for (const lname of links) {
    if (!parents.has(lname)) candidates.add(lname);
  }
  if (candidates.size === 0 && state.bootstrap.root_link) candidates.add(state.bootstrap.root_link);

  container.innerHTML = Array.from(candidates)
    .map(
      (lname) => `
      <label class="ee-chip">
        <input type="checkbox" data-ee="${escapeHtml(lname)}" ${state.selectedEndEffectors.has(lname) ? "checked" : ""}>
        <span>${escapeHtml(lname)}</span>
      </label>
    `
    )
    .join("");

  container.querySelectorAll("input[data-ee]").forEach((cb) => {
    cb.addEventListener("change", () => {
      const lname = cb.getAttribute("data-ee");
      if (cb.checked) state.selectedEndEffectors.add(lname);
      else state.selectedEndEffectors.delete(lname);
      if (state.snapshot) renderFkTable(state.snapshot);
    });
  });
}

function renderFkTable(snapshot) {
  const tbody = $("fk-table-body");
  const selected = Array.from(state.selectedEndEffectors);
  if (selected.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align:center;color:var(--text-muted)">Select one or more end-effectors</td></tr>`;
    return;
  }
  tbody.innerHTML = selected
    .map((lname) => {
      const fk = snapshot.links?.[lname];
      if (!fk) return "";
      const xyz = fk.xyz.map((v) => fmt(v, 3)).join(", ");
      const rpy = fk.rpy_deg.map((v) => fmt(v, 1)).join(", ");
      const q = fk.quat_xyzw.map((v) => fmt(v, 3)).join(", ");
      return `
        <tr>
          <td class="cell-link" data-fk-link="${escapeHtml(lname)}">${escapeHtml(lname)}</td>
          <td>${xyz}</td>
          <td>${rpy}</td>
          <td>${q}</td>
        </tr>
      `;
    })
    .join("");
  tbody.querySelectorAll("[data-fk-link]").forEach((td) => {
    td.addEventListener("click", () => selectTarget("link", td.getAttribute("data-fk-link")));
  });
}

function renderSymmetryTable(snapshot) {
  const tbody = $("symmetry-table-body");
  const deltas = snapshot.symmetry_deltas || [];
  $("symmetry-meta").textContent = `${deltas.length} pairs`;
  if (deltas.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align:center;color:var(--text-muted)">No symmetry pairs configured</td></tr>`;
    return;
  }
  tbody.innerHTML = deltas
    .map((d) => {
      const cls = d.norm < 0.005 ? "norm-ok" : d.norm < 0.02 ? "norm-warn" : "norm-err";
      const dxyz = d.delta_xyz.map((v) => fmt(v, 3)).join(" / ");
      return `
        <tr>
          <td class="cell-link" data-sym-link="${escapeHtml(d.left)}">${escapeHtml(d.left)} ↔ ${escapeHtml(d.right)}</td>
          <td>${escapeHtml(d.mirror_axis.toUpperCase())}</td>
          <td class="${cls}">${fmt(d.norm, 4)}</td>
          <td>${dxyz}</td>
        </tr>
      `;
    })
    .join("");
  tbody.querySelectorAll("[data-sym-link]").forEach((td) => {
    td.addEventListener("click", () => selectTarget("link", td.getAttribute("data-sym-link")));
  });
}

/* ---------------- Export Modal ---------------- */

async function loadExportSnippet() {
  const out = $("export-code-output");
  const toast = $("export-toast");
  toast.textContent = "";
  out.textContent = "Generating snippet…";
  const poseName = ($("export-pose-name").value || "tuned").trim() || "tuned";
  try {
    const resp = await fetch("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        format: state.exportFormat,
        pose_name: poseName,
        joint_positions: state.jointPositions,
      }),
    });
    if (!resp.ok) {
      const text = await resp.text();
      out.textContent = `Export failed (${resp.status}): ${text}`;
      return;
    }
    const data = await resp.json();
    out.textContent = data.code || "";
  } catch (err) {
    out.textContent = `Export error: ${String(err?.message || err)}`;
  }
}

function openExportModal() {
  const modal = $("export-modal");
  $("export-pose-name").value = state.activePoseName === "custom" ? "tuned" : state.activePoseName;
  modal.classList.remove("hidden");
  loadExportSnippet();
}

function closeExportModal() {
  $("export-modal").classList.add("hidden");
}

async function copyExportCode() {
  const text = $("export-code-output").textContent || "";
  const toast = $("export-toast");
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      throw new Error("clipboard fallback");
    }
    toast.textContent = "Copied to clipboard.";
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    toast.textContent = "Copied to clipboard.";
  }
}

/* ---------------- Event Wiring ---------------- */

function bindControls() {
  // Left panel tabs
  document.querySelectorAll("[data-left-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.getAttribute("data-left-tab");
      document.querySelectorAll("[data-left-tab]").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      $(`tab-${tab}`).classList.add("active");
    });
  });

  $("tree-filter").addEventListener("input", renderTree);
  $("btn-clear-selection").addEventListener("click", () => selectTarget(null, null));

  // Camera buttons
  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => setCameraView(btn.getAttribute("data-cam")));
  });

  // Display toggles
  const toggleMap = [
    ["toggle-visual", "visual"],
    ["toggle-collision", "collision"],
    ["toggle-collision-overlay", "collisionOverlay"],
    ["toggle-tf-axes", "tfAxes"],
    ["toggle-joint-axes", "jointAxes"],
    ["toggle-com", "com"],
    ["toggle-wheel-spin", "wheelSpin"],
  ];
  for (const [id, key] of toggleMap) {
    $(id).addEventListener("click", () => {
      const wasSpinning = state.toggles.wheelSpin;
      state.toggles[key] = !state.toggles[key];
      applyDisplayToggles();
      if (key === "wheelSpin" && wasSpinning && !state.toggles.wheelSpin) {
        scheduleKinematics(true);
      }
    });
  }

  // Export modal
  $("btn-export-open").addEventListener("click", openExportModal);
  $("btn-export-close").addEventListener("click", closeExportModal);
  $("btn-export-copy").addEventListener("click", copyExportCode);
  $("export-modal").addEventListener("click", (ev) => {
    if (ev.target === $("export-modal")) closeExportModal();
  });
  $("export-pose-name").addEventListener("change", loadExportSnippet);
  document.querySelectorAll(".fmt-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.exportFormat = tab.getAttribute("data-format");
      document.querySelectorAll(".fmt-tab").forEach((t) => t.classList.toggle("active", t === tab));
      loadExportSnippet();
    });
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !$("export-modal").classList.contains("hidden")) {
      closeExportModal();
    }
  });
}

async function bootstrap() {
  bindControls();
  const hasWebgl = initThree();

  const resp = await fetch("/api/bootstrap");
  if (!resp.ok) {
    $("robot-name").textContent = "Failed to load model";
    return;
  }
  const data = await resp.json();
  state.bootstrap = data;
  state.activePoseName = data.default_pose_name || "zero";
  state.jointPositions = { ...(data.initial_kinematics?.joint_positions || {}) };
  for (const jname of data.joint_order || []) {
    if (!(jname in state.jointPositions)) state.jointPositions[jname] = 0;
  }
  state.selectedEndEffectors = new Set(data.end_effectors || []);

  renderHeader();
  renderTree();
  renderDoctorTab();
  renderSim2RealTab();
  renderPosePresets();
  renderJointControls();
  renderEndEffectorSelector();

  if (hasWebgl) {
    const meshesDone = buildRobotScene();
    applyDisplayToggles();
    if (data.initial_kinematics) applySnapshot(data.initial_kinematics);
    await meshesDone;
    if (data.initial_kinematics) applySnapshot(data.initial_kinematics);
    fitCameraToRobot();
  } else if (data.initial_kinematics) {
    applySnapshot(data.initial_kinematics);
  }
}

bootstrap().catch((err) => {
  console.warn("[RoboKit Studio] Initialization error:", err);
});
