// Entry point: the 3D underwater scene, the snapshot stream, and picking.
// The panels live in their own modules (layout.js, panel.js, inspector.js, settings.js).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { $, control, getJSON } from './api.js';
import * as panel from './panel.js';
import * as inspector from './inspector.js';
import * as settings from './settings.js';
import * as layout from './layout.js';

const BG = 0x071722;
const RAY_COLORS = [0x5bd18b, 0xf59e3f, 0xe05d5d, 0x9aa3b0];
const STRIDE = 11; // agent row: slot x y z yaw pitch energy(0-1 of own capacity) r g b size(relative)

// ---------------------------------------------------------------- panels
layout.onOpen(id => { if (id === 'swimmer') inspector.redraw(); });

// ---------------------------------------------------------------- scene
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
$('view').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(BG);
scene.fog = new THREE.Fog(BG, 110, 290);

const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 1000);
camera.position.set(0, 80, 115);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 4;
controls.maxDistance = 260;

scene.add(new THREE.HemisphereLight(0x9fd6ff, 0x1d2a2a, 1.0));
const sun = new THREE.DirectionalLight(0xe6f6ff, 1.5);
sun.position.set(30, 120, 20);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -65, right: 65, top: 65, bottom: -65, near: 10, far: 260 });
scene.add(sun);

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- world build
let W = null;           // static world info from /init
let worldGroup = null;
let agentMesh, foodMesh, animalMesh, rayLines, ring, dropLine, nRays = 0;
let idMap = [];
let loading = false;
const dummy = new THREE.Object3D();
dummy.rotation.order = 'YZX'; // yaw about world up, then pitch about the body's side axis
const tmpColor = new THREE.Color();

function disposeGroup(g) {
  g.traverse(o => { o.geometry?.dispose(); if (o.material) [].concat(o.material).forEach(m => m.dispose()); });
  scene.remove(g);
}

async function loadWorld() {
  if (loading) return;
  loading = true;
  try {
    W = await getJSON('/init');
    buildWorld(W);
    inspector.setWorld(W);
    await settings.load();
  } finally { loading = false; }
}

function fishGeometry(r) {
  const body = new THREE.SphereGeometry(r, 14, 10);
  body.scale(1.7, 0.75, 0.85);              // long along +x (forward)
  const tail = new THREE.ConeGeometry(r * 0.75, r * 1.1, 4);
  tail.rotateZ(-Math.PI / 2);               // apex toward the body
  tail.scale(1, 1, 0.25);                   // flat vertical fin
  tail.translate(-r * 2.1, 0, 0);
  const fin = new THREE.ConeGeometry(r * 0.35, r * 0.8, 4);
  fin.scale(1.4, 1, 0.2);
  fin.translate(-r * 0.2, r * 0.85, 0);     // dorsal fin shows which way is up
  return mergeGeometries([body.toNonIndexed(), tail.toNonIndexed(), fin.toNonIndexed()]);
}

function buildWorld(w) {
  if (worldGroup) disposeGroup(worldGroup);
  worldGroup = new THREE.Group();
  scene.add(worldGroup);
  controls.target.set(0, w.surface * 0.4, 0);
  nRays = w.senses.rays_h * w.senses.rays_v;

  // seafloor
  const geo = new THREE.PlaneGeometry(w.size, w.size, w.res, w.res);
  geo.rotateX(-Math.PI / 2); // rows now run z = -L..L, columns x = -L..L
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  let lo = Infinity, hi = -Infinity;
  for (const h of w.heights) { lo = Math.min(lo, h); hi = Math.max(hi, h); }
  const deep = new THREE.Color(0x1f3a3c), shallow = new THREE.Color(0xb3a57a);
  for (let i = 0; i < pos.count; i++) {
    const h = w.heights[i];
    pos.setY(i, h);
    tmpColor.copy(deep).lerp(shallow, (h - lo) / (hi - lo + 1e-9));
    colors.set([tmpColor.r, tmpColor.g, tmpColor.b], i * 3);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  const floor = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1 }));
  floor.receiveShadow = true;
  worldGroup.add(floor);

  // water surface + the edges of the water volume
  const surf = new THREE.Mesh(new THREE.PlaneGeometry(w.size, w.size),
    new THREE.MeshStandardMaterial({ color: 0x4aa3d8, transparent: true, opacity: 0.12, side: THREE.DoubleSide,
                                     depthWrite: false, roughness: 0.2, metalness: 0.1 }));
  surf.rotation.x = -Math.PI / 2;
  surf.position.y = w.surface;
  worldGroup.add(surf);
  const boxH = w.surface - lo;
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w.size, boxH, w.size)),
    new THREE.LineBasicMaterial({ color: 0x5fb6e6, transparent: true, opacity: 0.35 }));
  edges.position.y = lo + boxH / 2;
  worldGroup.add(edges);

  // boulders
  const rockMat = new THREE.MeshStandardMaterial({ color: 0x5d6a80, roughness: 0.9, flatShading: true });
  for (const [x, y, z, r] of w.obstacles) {
    const m = new THREE.Mesh(new THREE.IcosahedronGeometry(r, 1), rockMat);
    m.position.set(x, y, z);
    m.rotation.set(x, z, y);
    m.castShadow = m.receiveShadow = true;
    worldGroup.add(m);
  }

  agentMesh = new THREE.InstancedMesh(fishGeometry(w.agent_radius),
    new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0.15 }), w.capacity);
  agentMesh.castShadow = true;
  agentMesh.frustumCulled = false;
  agentMesh.count = 0;
  worldGroup.add(agentMesh);

  foodMesh = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(w.food_radius, 0),
    new THREE.MeshStandardMaterial({ color: 0x7dffb0, emissive: 0x2bbf6a, emissiveIntensity: 1.0, roughness: 0.4 }),
    w.n_food);
  foodMesh.frustumCulled = false;
  foodMesh.count = 0;
  worldGroup.add(foodMesh);
  animalMesh = new THREE.InstancedMesh(foodMesh.geometry,      // algae are green, animals orange
    new THREE.MeshStandardMaterial({ color: 0xffb27d, emissive: 0xc4622b, emissiveIntensity: 1.0, roughness: 0.4 }), w.n_food);
  animalMesh.frustumCulled = false;
  animalMesh.count = 0;
  worldGroup.add(animalMesh);

  const rg = new THREE.BufferGeometry();
  rg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nRays * 6), 3));
  rg.setAttribute('color', new THREE.BufferAttribute(new Float32Array(nRays * 6), 3));
  rayLines = new THREE.LineSegments(rg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 }));
  rayLines.frustumCulled = false;
  rayLines.visible = false;
  worldGroup.add(rayLines);

  ring = new THREE.Mesh(new THREE.TorusGeometry(2.2, 0.08, 6, 40),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.8 }));
  ring.visible = false;
  worldGroup.add(ring);

  const dg = new THREE.BufferGeometry();
  dg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  dropLine = new THREE.Line(dg, new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: 0.6, gapSize: 0.6, transparent: true, opacity: 0.5 }));
  dropLine.frustumCulled = false;
  dropLine.visible = false;
  worldGroup.add(dropLine);
}

// floor height under (x, z), bilinear on the heightmap grid
function floorAt(x, z) {
  const n = W.res, L = W.size / 2, s = W.size / n;
  const fx = Math.min(Math.max((x + L) / s, 0), n - 1e-6), fz = Math.min(Math.max((z + L) / s, 0), n - 1e-6);
  const ix = Math.floor(fx), iz = Math.floor(fz), tx = fx - ix, tz = fz - iz;
  const h = (i, j) => W.heights[j * (n + 1) + i];
  return (h(ix, iz) * (1 - tx) + h(ix + 1, iz) * tx) * (1 - tz) + (h(ix, iz + 1) * (1 - tx) + h(ix + 1, iz + 1) * tx) * tz;
}

// ---------------------------------------------------------------- frames
function applyFrame(d) {
  if (!W || d.wv !== W.wv) { loadWorld(); return; }

  const A = d.agents, n = A.length / STRIDE;
  agentMesh.count = n;
  idMap = new Array(n);
  let selPos = null;
  for (let k = 0; k < n; k++) {
    const o = k * STRIDE;
    const slot = A[o], x = A[o + 1], y = A[o + 2], z = A[o + 3], yaw = A[o + 4], pitch = A[o + 5], e = A[o + 6];
    const s = A[o + 10];                    // true body size; energy shows as brightness
    dummy.position.set(x, y, z);
    dummy.rotation.set(0, -yaw, pitch);
    dummy.scale.set(s, s, s);
    dummy.updateMatrix();
    agentMesh.setMatrixAt(k, dummy.matrix);
    const lit = 0.55 + 0.45 * Math.min(Math.max(e, 0), 1);
    agentMesh.setColorAt(k, tmpColor.setRGB(A[o + 7] * lit, A[o + 8] * lit, A[o + 9] * lit, THREE.SRGBColorSpace));
    idMap[k] = slot;
    if (d.sel && slot === d.sel.slot) selPos = new THREE.Vector3(x, y, z);
  }
  agentMesh.instanceMatrix.needsUpdate = true;
  if (agentMesh.instanceColor) agentMesh.instanceColor.needsUpdate = true;

  const F = d.food, nf = F.length / 3, na = d.animals;    // animal plankton comes first
  animalMesh.count = na;
  foodMesh.count = nf - na;
  const day = d.light;                                    // nights are darker, but never too dark to watch
  sun.intensity = 0.3 + 1.2 * day;
  dummy.rotation.set(0, 0, 0);
  for (let k = 0; k < nf; k++) {
    // richer plankton is drawn bigger (by volume)
    dummy.scale.setScalar(Math.cbrt(Math.max(d.food_value[k], 0.05)));
    dummy.position.set(F[k * 3], F[k * 3 + 1], F[k * 3 + 2]);
    dummy.updateMatrix();
    if (k < na) animalMesh.setMatrixAt(k, dummy.matrix); else foodMesh.setMatrixAt(k - na, dummy.matrix);
  }
  foodMesh.instanceMatrix.needsUpdate = animalMesh.instanceMatrix.needsUpdate = true;

  updateSelection(d.sel, selPos);
  panel.update(d);
  inspector.update(d);
}

const followTarget = new THREE.Vector3();
let following = false;

function updateSelection(sel, p) {
  if (!sel || !p) { rayLines.visible = ring.visible = dropLine.visible = false; following = false; return; }
  ring.visible = rayLines.visible = dropLine.visible = true;
  ring.position.copy(p);
  ring.lookAt(camera.position);
  const pos = rayLines.geometry.attributes.position, col = rayLines.geometry.attributes.color;
  for (let j = 0; j < nRays; j++) {
    const c = tmpColor.setHex(RAY_COLORS[sel.rays_type[j] >= 0 ? sel.rays_type[j] : 3]);
    pos.setXYZ(j * 2, p.x, p.y, p.z);
    pos.setXYZ(j * 2 + 1, sel.rays_end[j * 3], sel.rays_end[j * 3 + 1], sel.rays_end[j * 3 + 2]);
    col.setXYZ(j * 2, c.r, c.g, c.b);
    col.setXYZ(j * 2 + 1, c.r, c.g, c.b);
  }
  pos.needsUpdate = col.needsUpdate = true;
  const dp = dropLine.geometry.attributes.position;
  dp.setXYZ(0, p.x, p.y, p.z);
  dp.setXYZ(1, p.x, floorAt(p.x, p.z), p.z);
  dp.needsUpdate = true;
  dropLine.computeLineDistances();
  followTarget.copy(p);
  following = panel.following();
}

// ---------------------------------------------------------------- picking
const raycaster = new THREE.Raycaster();
let downAt = null;
renderer.domElement.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5 || !agentMesh) return;
  const ndc = new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  agentMesh.computeBoundingSphere();
  const hit = raycaster.intersectObject(agentMesh)[0];
  control({ cmd: 'select', slot: hit ? idMap[hit.instanceId] : null });
  if (hit) layout.open('swimmer');
});

// ---------------------------------------------------------------- stream
function connect() {
  const es = new EventSource('/stream');
  es.onopen = () => { $('conn').textContent = '· live'; };
  es.onmessage = ev => applyFrame(JSON.parse(ev.data));
  es.onerror = () => { $('conn').textContent = '· reconnecting…'; };
}
loadWorld().then(connect);

const lastTarget = new THREE.Vector3();
function animate() {
  requestAnimationFrame(animate);
  if (following) {
    lastTarget.copy(controls.target);
    controls.target.lerp(followTarget, 0.12);
    camera.position.add(controls.target.clone().sub(lastTarget));
  }
  controls.update();
  renderer.render(scene, camera);
}
animate();
