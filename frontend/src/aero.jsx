// Interactive aerodynamic visualisation of the landing-page car.
// ILLUSTRATIVE ONLY: streamlines are traced around the model outline offline
// (tools/bake_aero_streamlines.py) and the pressure map is derived from surface
// orientation relative to the oncoming flow. Neither is a CFD solution.
import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const CAR_URL = '/models/f1-car-optimised.glb';
const LINES_URL = '/models/aero-streamlines.json';
const CENTER_X = 1.398;                       // model spans -1.299 m .. 4.095 m along the flow axis
const GROUND_Y = -0.031;

let assetsPromise = null;
function loadAssets() {
  if (!assetsPromise) {
    const loader = new GLTFLoader();
    loader.setMeshoptDecoder(MeshoptDecoder);
    assetsPromise = Promise.all([
      loader.loadAsync(CAR_URL),
      fetch(LINES_URL).then(r => { if (!r.ok) throw new Error('Streamline data missing'); return r.json(); }),
    ]).catch(err => { assetsPromise = null; throw err; });
  }
  return assetsPromise;
}

// model mm, z-up  ->  scene metres, y-up, car centred on the origin
const toScene = ([x, y, z]) => new THREE.Vector3(x / 1000 - CENTER_X, z / 1000, -y / 1000);

const SPEED_GLSL = `
vec3 speedColour(float s) {            // slower (blue) -> cyan -> lime -> yellow -> orange (faster)
  vec3 c0 = vec3(0.12, 0.36, 1.00);
  vec3 c1 = vec3(0.10, 0.85, 0.95);
  vec3 c2 = vec3(0.45, 0.95, 0.18);
  vec3 c3 = vec3(1.00, 0.86, 0.10);
  vec3 c4 = vec3(1.00, 0.50, 0.08);
  float t = clamp((s - 0.45) / 1.2, 0.0, 1.0) * 4.0;
  if (t < 1.0) return mix(c0, c1, t);
  if (t < 2.0) return mix(c1, c2, t - 1.0);
  if (t < 3.0) return mix(c2, c3, t - 2.0);
  return mix(c3, c4, t - 3.0);
}`;

// Continuous coloured strands with travelling highlights (one draw call for all strands).
function strandMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.NormalBlending,
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      attribute float aSpeed; attribute float aU; attribute float aSeed;
      varying float vSpeed; varying float vU; varying float vSeed;
      void main() { vSpeed = aSpeed; vU = aU; vSeed = aSeed; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `
      uniform float uTime;
      varying float vSpeed; varying float vU; varying float vSeed;
      ${SPEED_GLSL}
      void main() {
        float phase = fract(vU * 2.2 - uTime * (0.05 + 0.06 * vSpeed) + vSeed);
        float pulse = smoothstep(0.0, 0.02, phase) * (1.0 - smoothstep(0.02, 0.22, phase));
        float ends = smoothstep(0.0, 0.05, vU) * (1.0 - smoothstep(0.86, 1.0, vU));
        float wakeFade = 1.0 - 0.45 * smoothstep(0.62, 0.95, vU);
        vec3 col = speedColour(vSpeed);
        if (vSeed < 0.12) col = mix(col, vec3(0.62, 0.66, 0.71), 0.7);   // some neutral strands, as in reference renders
        gl_FragColor = vec4(col * (1.0 + 0.2 * pulse), (0.32 + 0.3 * pulse) * ends * wakeFade);
      }`,
  });
}

// A subset of strands as thin tubes so the flow has visible volume and depth.
function tubeMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.NormalBlending,
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      attribute float aSpeed; attribute float aSeed;
      varying float vSpeed; varying float vU; varying float vSeed; varying vec3 vNormal; varying vec3 vView;
      void main() {
        vSpeed = aSpeed; vU = uv.x; vSeed = aSeed;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal); vView = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform float uTime;
      varying float vSpeed; varying float vU; varying float vSeed; varying vec3 vNormal; varying vec3 vView;
      ${SPEED_GLSL}
      void main() {
        float core = pow(abs(dot(vNormal, vView)), 1.5);
        float phase = fract(vU * 3.0 - uTime * (0.06 + 0.07 * vSpeed) + vSeed);
        float head = smoothstep(0.0, 0.02, phase) * (1.0 - smoothstep(0.02, 0.3, phase));
        float ends = smoothstep(0.0, 0.05, vU) * (1.0 - smoothstep(0.86, 1.0, vU));
        float wakeFade = 1.0 - 0.4 * smoothstep(0.62, 0.95, vU);
        gl_FragColor = vec4(speedColour(vSpeed) * (0.8 + 0.35 * core + 0.25 * head), (0.75 + 0.25 * head) * ends * wakeFade);
      }`,
  });
}

function particleMaterial(pixelRatio) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uScale: { value: 300 * pixelRatio } },
    vertexShader: `
      uniform float uScale; attribute float aSpeed; varying float vSpeed;
      void main() {
        vSpeed = aSpeed;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = clamp(uScale * 0.011 / -mv.z, 1.2, 5.0);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      varying float vSpeed;
      ${SPEED_GLSL}
      void main() {
        float d = length(gl_PointCoord - 0.5);
        float a = smoothstep(0.5, 0.0, d);
        gl_FragColor = vec4(mix(speedColour(vSpeed), vec3(1.0), 0.3), a * 0.55);
      }`,
  });
}

// Illustrative surface pressure: derived from how directly each surface faces the oncoming flow.
function pressureMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uLight: { value: new THREE.Vector3(-0.5, 0.8, 0.45).normalize() } },
    vertexShader: `
      varying vec3 vWorldNormal; varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }`,
    fragmentShader: `
      uniform vec3 uLight;
      varying vec3 vWorldNormal; varying vec3 vWorldPos;
      vec3 scale(float v) {               // blue -> cyan -> green -> yellow -> red
        vec3 c0 = vec3(0.07, 0.22, 0.92); vec3 c1 = vec3(0.08, 0.78, 0.95); vec3 c2 = vec3(0.22, 0.82, 0.28);
        vec3 c3 = vec3(0.98, 0.84, 0.10); vec3 c4 = vec3(0.90, 0.10, 0.08);
        float t = clamp(v, 0.0, 1.0) * 4.0;
        if (t < 1.0) return mix(c0, c1, t);
        if (t < 2.0) return mix(c1, c2, t - 1.0);
        if (t < 3.0) return mix(c2, c3, t - 2.0);
        return mix(c3, c4, t - 3.0);
      }
      void main() {
        vec3 n = normalize(vWorldNormal);
        if (!gl_FrontFacing) n = -n;
        float facing = dot(n, vec3(-1.0, 0.0, 0.0));          // 1 = faces the oncoming flow
        float down = clamp(-n.y, 0.0, 1.0);
        float stagnation = pow(max(facing, 0.0), 1.6);
        float underfloor = 1.0 - smoothstep(0.02, 0.16, vWorldPos.y);
        float cp = 1.05 * stagnation - 0.8 * down * (1.0 - stagnation) - 0.18 * (1.0 - abs(facing))
                 - 0.3 * underfloor * down + min(facing, 0.0) * 0.3;
        float v = clamp((cp + 1.0) * 0.5, 0.0, 1.0);
        vec3 col = scale(v);
        float bands = v * 8.0;                                 // contour lines between pressure levels
        float f = abs(fract(bands) - 0.5);
        float contour = smoothstep(0.5 - fwidth(bands) * 1.4, 0.5, f);
        float light = 0.6 + 0.4 * max(dot(n, uLight), 0.0);
        col *= light;
        col = mix(col, col * 0.4, contour * 0.55);
        gl_FragColor = vec4(col, 1.0);
      }`,
  });
}

function buildFlow(data, pixelRatio) {
  const group = new THREE.Group();
  const lines = data.lines.map(line => ({ pts: line.points.map(toScene), speed: line.speed, family: line.family }));
  const rng = (() => { let x = 0.137; return () => { x = (x * 9301 + 49297) % 233280 / 233280; return x; }; })();
  const strands = [];
  lines.forEach((line, i) => {
    const copies = line.family === 'top' ? 1 : 3;       // keep the body readable: fewer strands over the car
    for (let k = 0; k < copies; k += 1) {
      const oy = (rng() - 0.5) * 0.05; const oz = (rng() - 0.5) * 0.05;
      const pts = line.pts.map((p, j) => {
        const wake = Math.max(0, p.x - 2.6) * 0.6;          // strands fan out behind the car
        return new THREE.Vector3(p.x, p.y + oy * (1 + wake) * (line.family === 'floor' ? 0.4 : 1), p.z + oz * (1 + wake));
      });
      strands.push({ pts, speed: line.speed, seed: rng(), tube: k === 0 && i % 2 === 0, family: line.family });
    }
  });

  // 1) all strands as one LineSegments draw call
  const positions = []; const speeds = []; const us = []; const seeds = [];
  strands.forEach(s => {
    const n = s.pts.length;
    for (let j = 0; j < n - 1; j += 1) {
      [j, j + 1].forEach(q => { const p = s.pts[q]; positions.push(p.x, p.y, p.z); speeds.push(s.speed[q]); us.push(q / (n - 1)); seeds.push(s.seed); });
    }
  });
  const lineGeom = new THREE.BufferGeometry();
  lineGeom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  lineGeom.setAttribute('aSpeed', new THREE.Float32BufferAttribute(speeds, 1));
  lineGeom.setAttribute('aU', new THREE.Float32BufferAttribute(us, 1));
  lineGeom.setAttribute('aSeed', new THREE.Float32BufferAttribute(seeds, 1));
  const strandMat = strandMaterial();
  const segments = new THREE.LineSegments(lineGeom, strandMat);
  segments.renderOrder = 2;
  group.add(segments);

  // 2) thin tubes for volume
  const tubeMat = tubeMaterial();
  strands.filter(s => s.tube).forEach(s => {
    const curve = new THREE.CatmullRomCurve3(s.pts, false, 'centripetal');
    const geom = new THREE.TubeGeometry(curve, s.pts.length * 2, 0.0034, 4, false);
    const uv = geom.attributes.uv;
    const speed = new Float32Array(uv.count); const seed = new Float32Array(uv.count).fill(s.seed);
    for (let v = 0; v < uv.count; v += 1) {
      const f = uv.getX(v) * (s.speed.length - 1); const a = Math.floor(f); const b = Math.min(a + 1, s.speed.length - 1);
      speed[v] = s.speed[a] + (s.speed[b] - s.speed[a]) * (f - a);
    }
    geom.setAttribute('aSpeed', new THREE.BufferAttribute(speed, 1));
    geom.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    const mesh = new THREE.Mesh(geom, tubeMat); mesh.renderOrder = 3; group.add(mesh);
  });

  // 3) particles drifting along the strands (positions updated on the CPU each frame)
  const COUNT = 320;
  const pGeom = new THREE.BufferGeometry();
  const pPos = new Float32Array(COUNT * 3); const pSpeed = new Float32Array(COUNT);
  const particles = Array.from({ length: COUNT }, (_, i) => ({ strand: strands[Math.floor(rng() * strands.length)], u: rng(), rate: 0.05 + rng() * 0.04 }));
  pGeom.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeom.setAttribute('aSpeed', new THREE.BufferAttribute(pSpeed, 1));
  const pMat = particleMaterial(pixelRatio);
  const points = new THREE.Points(pGeom, pMat); points.renderOrder = 4; points.frustumCulled = false;
  group.add(points);
  const updateParticles = dt => {
    particles.forEach((p, i) => {
      const n = p.strand.pts.length;
      const local = p.strand.speed[Math.min(n - 1, Math.floor(p.u * (n - 1)))];
      p.u = (p.u + dt * p.rate * (0.6 + 0.4 * local)) % 1;
      const f = p.u * (n - 1); const a = Math.floor(f); const b = Math.min(a + 1, n - 1); const t = f - a;
      const pa = p.strand.pts[a]; const pb = p.strand.pts[b];
      pPos[i * 3] = pa.x + (pb.x - pa.x) * t; pPos[i * 3 + 1] = pa.y + (pb.y - pa.y) * t; pPos[i * 3 + 2] = pa.z + (pb.z - pa.z) * t;
      pSpeed[i] = local;
    });
    pGeom.attributes.position.needsUpdate = true; pGeom.attributes.aSpeed.needsUpdate = true;
  };
  updateParticles(0);
  return { group, materials: [strandMat, tubeMat, pMat], updateParticles };
}

function contactShadow() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const g = ctx.createRadialGradient(128, 128, 10, 128, 128, 128);
  g.addColorStop(0, 'rgba(0,0,0,0.85)'); g.addColorStop(0.55, 'rgba(0,0,0,0.35)'); g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 256, 256);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(7.2, 2.9),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas), transparent: true, depthWrite: false }));
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.y = GROUND_Y + 0.002;
  return mesh;
}

const VIEWS = {
  hero: { azimuth: -2.42, elevation: 0.27, radius: 10.2, target: [-0.15, 0.30, 0], fov: 30 },
  side: { azimuth: -1.95, elevation: 0.22, radius: 9.2, target: [0.3, 0.34, 0], fov: 28 },
};

export default function AeroScene({ mode = 'flow', view = 'hero', className = '', label }) {
  const mountRef = useRef(null);
  const stateRef = useRef(null);
  const [status, setStatus] = useState('loading');

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return undefined;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch {
      setStatus('unsupported');
      return undefined;
    }
    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTexture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTexture;
    const cfg = VIEWS[view] || VIEWS.hero;
    const camera = new THREE.PerspectiveCamera(cfg.fov, 1, 0.1, 60);
    const target = new THREE.Vector3(...cfg.target);

    scene.add(new THREE.HemisphereLight(0x9fb3c8, 0x0b0c10, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(-4, 6, 5); scene.add(key);
    const rim = new THREE.DirectionalLight(0xe10600, 0.8); rim.position.set(5, 2.5, -4); scene.add(rim);
    const fill = new THREE.DirectionalLight(0x38bdf8, 0.6); fill.position.set(-5, 1, -3); scene.add(fill);
    scene.add(contactShadow());

    const bodyMaterial = new THREE.MeshPhysicalMaterial({ color: 0x9aa0a7, metalness: 0.2, roughness: 0.48, clearcoat: 0.35, clearcoatRoughness: 0.35 });
    const pressureMat = pressureMaterial();
    const state = { mode, carMeshes: [], lines: null, flowMaterials: null, azimuth: cfg.azimuth, elevation: cfg.elevation,
      drag: null, visible: true, disposed: false, bodyMaterial, pressureMaterial: pressureMat };
    stateRef.current = state;

    loadAssets().then(([gltf, data]) => {
      if (state.disposed) return;
      const car = gltf.scene.clone(true);
      const holder = new THREE.Group();
      holder.scale.setScalar(0.001);
      holder.add(car);
      const wrap = new THREE.Group();
      wrap.position.x = -CENTER_X;
      wrap.add(holder);
      car.traverse(obj => { if (obj.isMesh) { obj.material = state.mode === 'pressure' ? pressureMat : bodyMaterial; state.carMeshes.push(obj); } });
      scene.add(wrap);
      const flow = buildFlow(data, renderer.getPixelRatio());
      state.lines = flow.group; state.flowMaterials = flow.materials; state.updateParticles = flow.updateParticles;
      flow.group.visible = state.mode === 'flow';
      scene.add(flow.group);
      setStatus('ready');
    }).catch(() => setStatus('error'));

    const resize = () => {
      const w = mount.clientWidth || 1; const h = mount.clientHeight || 1;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize); ro.observe(mount);
    const io = new IntersectionObserver(([entry]) => { state.visible = entry.isIntersecting; }, { threshold: 0.02 });
    io.observe(mount);

    const onDown = e => { state.drag = { x: e.clientX, y: e.clientY, az: state.azimuth, el: state.elevation }; mount.setPointerCapture?.(e.pointerId); };
    const onMove = e => {
      if (!state.drag) return;
      state.azimuth = state.drag.az - (e.clientX - state.drag.x) * 0.006;
      state.elevation = Math.min(0.85, Math.max(0.05, state.drag.el + (e.clientY - state.drag.y) * 0.004));
    };
    const onUp = () => { state.drag = null; };
    mount.addEventListener('pointerdown', onDown);
    mount.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);

    const clock = new THREE.Clock();
    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      if (!state.visible || document.hidden) return;
      const t = clock.getElapsedTime();
      const sway = reducedMotion || state.drag ? 0 : Math.sin(t * 0.16) * 0.22;
      const bob = reducedMotion || state.drag ? 0 : Math.sin(t * 0.23) * 0.035;
      const az = state.azimuth + sway; const el = state.elevation + bob;
      camera.position.set(target.x + cfg.radius * Math.cos(el) * Math.cos(az), target.y + cfg.radius * Math.sin(el), target.z + cfg.radius * Math.cos(el) * Math.sin(az));
      camera.lookAt(target);
      const dt = Math.min(0.05, t - (state.lastT ?? t)); state.lastT = t;
      if (state.flowMaterials && state.mode === 'flow') {
        state.flowMaterials.forEach(m => { if (m.uniforms.uTime) m.uniforms.uTime.value = reducedMotion ? 0.35 : t; });
        if (!reducedMotion) state.updateParticles(dt);
      }
      renderer.render(scene, camera);
    };
    tick();

    return () => {
      state.disposed = true;
      cancelAnimationFrame(frame);
      ro.disconnect(); io.disconnect();
      mount.removeEventListener('pointerdown', onDown);
      mount.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      scene.traverse(obj => {
        if (obj.isMesh && obj.geometry && !state.carMeshes.includes(obj)) obj.geometry.dispose();
      });
      state.flowMaterials?.forEach(m => m.dispose()); bodyMaterial.dispose(); pressureMat.dispose();
      envTexture.dispose(); pmrem.dispose(); renderer.dispose();
      renderer.domElement.remove();
    };
  }, [view]);

  useEffect(() => {
    const state = stateRef.current;
    if (!state) return;
    state.mode = mode;
    if (state.lines) state.lines.visible = mode === 'flow';
    state.carMeshes.forEach(mesh => { mesh.material = mode === 'pressure' ? state.pressureMaterial : state.bodyMaterial; });
  }, [mode]);

  return <div className={`aero-scene ${className}`} ref={mountRef} role="img" aria-label={label || (mode === 'flow' ? 'Illustrative animated airflow streamlines around a Formula One car' : 'Illustrative pressure map on the surfaces of a Formula One car')}>
    {status === 'loading' && <span className="aero-scene-status">Loading the car model…</span>}
    {status === 'error' && <span className="aero-scene-status">The 3D car could not be loaded.</span>}
    {status === 'unsupported' && <span className="aero-scene-status">3D view needs WebGL, which this browser has disabled.</span>}
  </div>;
}
