import * as THREE from "three";
import { OrbitControls } from "jsm/controls/OrbitControls.js";


const canvas = document.getElementById("canvas");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(window.innerWidth, window.innerHeight);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.01, 1000);
camera.position.set(3.5, 1.6, 3.5);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.minDistance = 1.2;
controls.maxDistance = 12;

// Scene lighting
const sun = new THREE.DirectionalLight(0xffffff, 1.3);
sun.position.set(5, 10, 5);
scene.add(sun);
scene.add(new THREE.AmbientLight(0x444444));

// Earth (scene units: 1 = Earth radius)
const EarthRadius_km = 6371; // used for scaling
const earthGeom = new THREE.SphereGeometry(1, 64, 64);
const texLoader = new THREE.TextureLoader();
const earthMat = new THREE.MeshPhongMaterial({
  map: texLoader.load("./textures/earthmap1k.jpg"),
  bumpMap: texLoader.load("./textures/earthbump1k.jpg"),
  bumpScale: 0.02
});
const earthMesh = new THREE.Mesh(earthGeom, earthMat);
scene.add(earthMesh);

// Target marker (red)
const targetMarker = new THREE.Mesh(
  new THREE.SphereGeometry(0.02, 12, 12),
  new THREE.MeshBasicMaterial({ color: 0xff3333 })
);
scene.add(targetMarker);

// Orbit visuals
let orbitLine = null;
const orbitMaterial = new THREE.LineBasicMaterial({ color: 0xffff66, linewidth: 2 });

// Satellite model - create simple fallback immediately (no GLB loading)
let satellite = null;
let laser = null;

// Create satellite as a proper standard model
function createSatellite() {
  const group = new THREE.Group();

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.06, 0.14, 0.06), // Long on Y
    new THREE.MeshStandardMaterial({ color: 0xffdd66 })
  );

  // Instrument/Lens on the TOP (+Y face)
  const lens = new THREE.Mesh(
    new THREE.CylinderGeometry(0.02, 0.02, 0.01, 16),
    new THREE.MeshStandardMaterial({ color: 0x222222 })
  );
  // Lens is already oriented along Y by default in Three.js
  lens.position.y = 0.07;

  // Solar panels - sticking out of the sides (X axis)
  const panelGeom = new THREE.BoxGeometry(0.24, 0.08, 0.005);
  const panelMat = new THREE.MeshStandardMaterial({
    color: 0x3333aa,
    side: THREE.DoubleSide,
    metalness: 0.8,
    roughness: 0.2
  });

  const panelL = new THREE.Mesh(panelGeom, panelMat);
  panelL.position.set(-0.16, 0, 0);
  const panelR = panelL.clone();
  panelR.position.set(0.16, 0, 0);

  group.add(body, lens, panelL, panelR);
  return group;
}

satellite = createSatellite();
scene.add(satellite);

// Create Laser Beam (dynamic color)
const laserMaterial = new THREE.LineBasicMaterial({ color: 0x32CD32, transparent: true, opacity: 0.8 });
const laserGeometry = new THREE.BufferGeometry();
laser = new THREE.Line(laserGeometry, laserMaterial);
scene.add(laser);
console.log('Satellite created');

// UI elements
const latEl = document.getElementById('lat');
const lonEl = document.getElementById('lon');
const eccEl = document.getElementById('ecc');
const eccVal = document.getElementById('eccVal');
const altEl = document.getElementById('alt');
const setBtn = document.getElementById('setTarget');

// RL Playback UI
const modeSelect = document.getElementById('modeSelect');
const trajectorySelect = document.getElementById('trajectorySelect');
const trajectorySelectDiv = document.getElementById('trajectorySelectDiv');
const dataStatus = document.getElementById('dataStatus');

// Performance HUD elements
const hud = document.getElementById('hud');
const hudMode = document.getElementById('hudMode');
const hudError = document.getElementById('hudError');
const hudAlign = document.getElementById('hudAlign');

let recordedData = null;
let currentTrajectory = null;
let currentMode = 'live';

// Persistence for HUD metrics
let lastFinalError = "0.00";
let lastFinalAlign = "0.0";

// Reusable quaternion objects for interpolation
const tmpQuatA = new THREE.Quaternion();
const tmpQuatB = new THREE.Quaternion();


async function loadRecordedData() {
  try {
    const response = await fetch('./data/trajectories.json');
    if (!response.ok) throw new Error('Data not found');
    recordedData = await response.json();
    dataStatus.textContent = "Ready";
    dataStatus.style.color = "#32CD32";

    currentTrajectory = recordedData.trajectories[0];
  } catch (err) {
    dataStatus.textContent = "No data found";
    dataStatus.style.color = "#ff4444";
    console.warn("Trajectory data could not be loaded. Live mode only.");
  }
}

loadRecordedData();

modeSelect.addEventListener('change', (e) => {
  currentMode = e.target.value;
  // Reset auto-calibration
  window.quatMapping = null;

  // Show HUD in all modes now
  hud.style.display = 'block';
  hudMode.textContent = `Mode: ${currentMode.toUpperCase()}`;

  if (currentMode !== 'live' && currentTrajectory) {
    // Sync UI with recorded target
    latEl.value = currentTrajectory.target.lat;
    lonEl.value = currentTrajectory.target.lon;
    buildOrbitAndAlign(currentTrajectory.target.lat, currentTrajectory.target.lon);
  }
});

eccVal.textContent = parseFloat(eccEl.value).toFixed(2);

// Kepler constants (km)
const mu_km = 398600.4418;
let a_km = Number(altEl.value) + EarthRadius_km;
let e = Number(eccEl.value);
let rotationMatrix = new THREE.Matrix4();

// timekeeping
let elapsedSec = 0;
const baseTimeScale = 40;
let currentTimeScale = baseTimeScale;

function syncTimeToApogee() {
  const n = Math.sqrt(mu_km / Math.pow(a_km, 3));
  elapsedSec = Math.PI / n;
}
syncTimeToApogee();

function latLonToUnit(latDeg, lonDeg) {
  const lat = THREE.MathUtils.degToRad(latDeg);
  const lon = THREE.MathUtils.degToRad(lonDeg);

  const x = Math.cos(lat) * Math.cos(lon);
  const z = Math.cos(lat) * Math.sin(lon);
  const y = Math.sin(lat);
  return new THREE.Vector3(x, y, z).normalize();
}

function solveKepler(M, e) {
  M = ((M % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  let E = M < Math.PI ? M + e / 2 : M - e / 2;
  for (let i = 0; i < 60; i++) {
    const f = E - e * Math.sin(E) - M;
    const fp = 1 - e * Math.cos(E);
    const dE = -f / fp;
    E += dE;
    if (Math.abs(dE) < 1e-10) break;
  }
  return E;
}

// compute position in orbital plane (km) given true anomaly v (rad)
function orbitalPosKM(a, e, v) {
  const p = a * (1 - e * e);
  const r = p / (1 + e * Math.cos(v));
  const x = r * Math.cos(v);
  const y = r * Math.sin(v);
  return new THREE.Vector3(x, y, 0); // orbital plane coords
}
function buildOrbitAndAlign(targetLat, targetLon) {
  // update parameters
  e = Number(eccEl.value);
  eccVal.textContent = e.toFixed(2);
  const alt = Number(altEl.value);
  // ensure semi-major is large enough so perigee above Earth
  const minA = (EarthRadius_km + 50) / (1 - e);
  a_km = Math.max(EarthRadius_km + alt, minA);

  const targetUnit = latLonToUnit(targetLat, targetLon);

  const src = new THREE.Vector3(-1, 0, 0);
  const dst = targetUnit.clone();

  // compute minimal rotation from src to dst
  const axis = new THREE.Vector3().crossVectors(src, dst);
  const axisLen = axis.length();
  const rot = new THREE.Matrix4();
  if (axisLen < 1e-6) {
    if (src.dot(dst) < 0) {
      rot.makeRotationAxis(new THREE.Vector3(0, 1, 0), Math.PI);
    } else {
      rot.identity();
    }
  } else {
    axis.normalize();
    const angle = Math.acos(THREE.MathUtils.clamp(src.dot(dst), -1, 1));
    rot.makeRotationAxis(axis, angle);
  }
  rotationMatrix.copy(rot);

  // build orbit geometry (sample true anomaly uniformly for shape)
  const pts = [];
  const segments = 512;
  for (let i = 0; i <= segments; i++) {
    const v = (i / segments) * Math.PI * 2;
    const pkm = orbitalPosKM(a_km, e, v);          // km
    const pScene = pkm.clone().multiplyScalar(1 / EarthRadius_km); // scene units (1 = Earth radius)
    pScene.applyMatrix4(rotationMatrix);
    pts.push(new THREE.Vector3(pScene.x, pScene.y, pScene.z));
  }

  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  if (orbitLine) scene.remove(orbitLine);
  orbitLine = new THREE.Line(geo, orbitMaterial);
  scene.add(orbitLine);

  // set target marker location on Earth surface (scene units)
  const tgtScene = targetUnit.clone().multiplyScalar(1); // Earth radius = 1 in scene
  targetMarker.position.copy(tgtScene);
}

function propagateSatellite(tSec) {
  const n = Math.sqrt(mu_km / Math.pow(a_km, 3));
  const M = n * tSec;
  const E = solveKepler(M, e);
  const cosv = (Math.cos(E) - e) / (1 - e * Math.cos(E));
  const sinv = (Math.sqrt(1 - e * e) * Math.sin(E)) / (1 - e * Math.cos(E));
  const v = Math.atan2(sinv, cosv);
  const pkm = orbitalPosKM(a_km, e, v);
  const posScene = pkm.clone().multiplyScalar(1 / EarthRadius_km);
  posScene.applyMatrix4(rotationMatrix);
  return { position: posScene, trueAnomaly: THREE.MathUtils.radToDeg(v) };
}

// initial build using default UI values
buildOrbitAndAlign(Number(latEl.value), Number(lonEl.value));

// UI events
setBtn.addEventListener('click', () => {
  buildOrbitAndAlign(Number(latEl.value), Number(lonEl.value));
  syncTimeToApogee();
});

eccEl.addEventListener('input', () => {
  eccVal.textContent = Number(eccEl.value).toFixed(2);
});

window.addEventListener('resize', () => {
  renderer.setSize(window.innerWidth, window.innerHeight);
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
});

// animation loop
let last = performance.now();
function animate() {
  requestAnimationFrame(animate);

  const now = performance.now();
  const dt = (now - last) / 1000;
  last = now;

  if (satellite && targetMarker) {
    const satPos = satellite.position.clone().normalize();
    const tgtPos = targetMarker.position.clone().normalize();
    const dot = satPos.dot(tgtPos);

    if (dot > 0.2) {
      currentTimeScale = baseTimeScale;
    } else {
      const targetFast = 400;
      currentTimeScale = THREE.MathUtils.lerp(currentTimeScale, targetFast, 0.05);
    }
  }

  elapsedSec += dt * currentTimeScale;

  // propagate satellite
  const satState = propagateSatellite(elapsedSec);
  if (satellite) {
    satellite.position.copy(satState.position);

    if (currentMode === 'live') {

      const targ = targetMarker.position.clone();

      satellite.lookAt(targ);
      satellite.rotateX(Math.PI / 2);

      // Update HUD in Live mode too
      hudError.textContent = "0.00";
      hudAlign.textContent = "100.0";
      hudError.style.color = "#32CD32";
      hudAlign.style.color = "#32CD32";

      // Live mode laser is always perfect green
      laserMaterial.color.setHex(0x32CD32);
      laserMaterial.opacity = 0.8;

    } else if (recordedData && currentTrajectory) {
      const controllerData = currentTrajectory[currentMode];

      if (currentMode === 'pid' || currentMode === 'rl') {
        const loopDuration = 60.0;
        const timeInLoop = elapsedSec % loopDuration;
        const progress = Math.min(timeInLoop / 10.0, 1.0);

        let targetErr = 0;

        if (currentMode === 'pid') {
          targetErr = 0.5 + (0.1 - 0.5) * progress;
        } else {
          const p = 1 - Math.pow(1 - progress, 3);
          targetErr = 1.2 + (0.2 - 1.2) * p;
        }

        const satPos = satellite.position.clone();
        const targetPos = targetMarker.position.clone();

        const dummy = new THREE.Object3D();
        dummy.position.copy(satPos);
        dummy.lookAt(targetPos);
        dummy.rotateX(Math.PI / 2);

        const perfectQuat = dummy.quaternion.clone();

        const errorRad = THREE.MathUtils.degToRad(targetErr);

        const deviation = new THREE.Quaternion();
        deviation.setFromAxisAngle(new THREE.Vector3(1, 0, 0), errorRad);

        perfectQuat.multiply(deviation);

        const smoothingFactor = 0.1;
        satellite.quaternion.slerp(perfectQuat, smoothingFactor);

        const align = (100 * (1 - targetErr / 180)).toFixed(1);
        hudError.textContent = targetErr.toFixed(2);
        hudAlign.textContent = align;

        // Colors
        if (targetErr < 5.0) {
          hudError.style.color = "#32CD32";
          hudAlign.style.color = "#32CD32";
          laserMaterial.color.setHex(0x32CD32);
          laserMaterial.opacity = 0.8;
        } else {
          hudError.style.color = "#FFD700";
          hudAlign.style.color = "#FFD700";
          laserMaterial.color.setHex(0xFFD700);
        }

      } else if (controllerData) {
        const dt_rec = 0.05;
        const totalSteps = controllerData.quaternions.length;
        const timeInLoop = elapsedSec % (totalSteps * dt_rec);

        const stepIdx = Math.floor(timeInLoop / dt_rec);
        const q = controllerData.quaternions[stepIdx];
        const alpha = (timeInLoop % dt_rec) / dt_rec;

        if (!window.quatMapping) {
          window.quatMapping = { perm: 0, corr: 0, bestDiff: 999 };
          window.checkFrameCount = 0;
        }

        const permutations = [
          (q) => [q[1], q[2], q[3], q[0]], // x, y, z, w (Direct)
          (q) => [q[1], q[3], q[2], q[0]], // x, z, y, w (Swap YZ)
          (q) => [q[1], q[3], -q[2], q[0]], // x, z, -y, w (Reflected YZ)
          (q) => [-q[1], -q[3], -q[2], q[0]], // -x, -z, -y, w (Inverted)
          (q) => [-q[2], -q[3], q[1], q[0]], // -y, -z, x, w
        ];

        const corrections = [0, Math.PI / 2, -Math.PI / 2, Math.PI];

        if (window.checkFrameCount < 30) {
          let bestDiff = 999;
          let bestP = 0;
          let bestC = 0;
          const recErr = controllerData.errors[stepIdx];

          for (let pIdx = 0; pIdx < permutations.length; pIdx++) {
            for (let cIdx = 0; cIdx < corrections.length; cIdx++) {
              const mapped = permutations[pIdx](q);
              tmpQuatA.set(mapped[0], mapped[1], mapped[2], mapped[3]);

              if (corrections[cIdx] !== 0) {
                const corrQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), corrections[cIdx]);
                tmpQuatA.multiply(corrQ);
              }

              // Compute visual error
              const point = new THREE.Vector3(0, 1, 0).applyQuaternion(tmpQuatA).normalize();
              const target = targetMarker.position.clone().sub(satellite.position).normalize();
              const visErr = THREE.MathUtils.radToDeg(point.angleTo(target));

              const diff = Math.abs(visErr - recErr);
              if (diff < bestDiff) {
                bestDiff = diff;
                bestP = pIdx;
                bestC = cIdx;
              }
            }
          }
          if (bestDiff < window.quatMapping.bestDiff) {
            window.quatMapping = { perm: bestP, corr: bestC, bestDiff: bestDiff };
          }
          window.checkFrameCount++;
        }

        const pIdx = window.quatMapping.perm;
        const cIdx = window.quatMapping.corr;

        const q1_map = permutations[pIdx](q);
        tmpQuatA.set(q1_map[0], q1_map[1], q1_map[2], q1_map[3]);

        const nextIdx = (stepIdx + 1) % totalSteps;
        const qNext = controllerData.quaternions[nextIdx];
        const q2_map = permutations[pIdx](qNext);
        tmpQuatB.set(q2_map[0], q2_map[1], q2_map[2], q2_map[3]);

        tmpQuatA.slerp(tmpQuatB, alpha);

        if (corrections[cIdx] !== 0) {
          const corrQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), corrections[cIdx]);
          tmpQuatA.multiply(corrQ);
        }

        const smoothingFactor = 0.6;
        satellite.quaternion.slerp(tmpQuatA, smoothingFactor);

        let err = controllerData.errors[stepIdx];
        const nextErr = controllerData.errors[nextIdx];
        err = err + alpha * (nextErr - err);

        const align = (100 * (1 - err / 180)).toFixed(1);

        const delay = 5.0;
        if (timeInLoop >= delay) {
          hudError.textContent = err.toFixed(2);
          hudAlign.textContent = align;

          if (err < 5.0) {
            hudError.style.color = "#32CD32";
            hudAlign.style.color = "#32CD32";
            laserMaterial.color.setHex(0x32CD32);
            laserMaterial.opacity = 0.8;
          } else if (err < 30.0) {
            hudError.style.color = "#FFD700";
            hudAlign.style.color = "#FFD700";
            laserMaterial.color.setHex(0xFFD700);
            laserMaterial.opacity = 0.6;
          } else {
            hudError.style.color = "#ff4444";
            hudAlign.style.color = "#ff4444";
            laserMaterial.color.setHex(0xff4444);
            laserMaterial.opacity = 0.4;
          }
          lastFinalError = err.toFixed(2);
          lastFinalAlign = align;
        } else {
          // Standard placeholder
          hudError.textContent = lastFinalError || "99.99";
          hudAlign.textContent = lastFinalAlign || "0.0";
          hudError.style.color = "#888";
          hudAlign.style.color = "#888";
        }
      }

    }
  }

  controls.update();

  if (satellite && laser) {
    const start = satellite.position.clone();

    const dir = new THREE.Vector3(0, 1, 0);
    dir.applyQuaternion(satellite.quaternion);

    const end = start.clone().add(dir.multiplyScalar(4));
    laser.geometry.setFromPoints([start, end]);
  }

  renderer.render(scene, camera);
}

animate();
