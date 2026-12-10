// Section 03: illustrative airflow drawn directly over the reference photograph
// (George Russell's Mercedes, 2023 Austrian GP, travelling right-to-left).
// Paths are authored in normalised image coordinates (0..1 of the photo) and
// re-projected through the same object-fit: cover maths the <img> uses, so the
// streamlines stay locked to the car at every container size. Far-side strands
// are masked by an approximate car silhouette so they appear to pass behind it.
// This is an illustration of airflow ideas, not a CFD solution.
import React, { useEffect, useRef } from 'react';

const PHOTO_ASPECT = 1280 / 720;

// [x, y, speed] — speed is an illustrative proxy (1 = free stream) that drives colour.
const GUIDES = [
  // Near side: under the front wing, outwash below the near front wheel, along the floor edge, under the rear wheel.
  { pts: [[-0.04, .745, 1], [.08, .745, 1.1], [.2, .757, 1.3], [.31, .772, 1.42], [.39, .8, 1.2], [.47, .817, .95], [.545, .792, 1.1], [.62, .725, 1.38], [.72, .692, 1.55], [.815, .69, 1.42], [.88, .712, 1.15], [.96, .725, .9], [1.06, .705, .72]], n: 11, spread: .03, layer: 'near' },
  // Near side: over the nose, over the near front wheel, along the sidepod shoulder, over the rear wheel.
  { pts: [[-0.04, .6, 1], [.07, .598, 1], [.15, .6, .82], [.24, .56, 1.18], [.33, .505, 1.38], [.41, .49, 1.3], [.475, .49, 1.22], [.56, .458, 1.42], [.66, .432, 1.52], [.76, .41, 1.4], [.84, .385, 1.2], [.93, .392, .98], [1, .43, .8], [1.06, .48, .7]], n: 10, spread: .024, layer: 'near' },
  // Wake of the near front wheel feeding the sidepod undercut and floor.
  { pts: [[.505, .565, .78], [.565, .578, 1], [.64, .577, 1.32], [.72, .586, 1.6], [.79, .603, 1.42], [.83, .648, 1.18], [.885, .676, 1], [.96, .684, .8], [1.06, .664, .62]], n: 7, spread: .018, layer: 'near', fadeIn: true },
  // Over the cockpit and halo, along the engine cover, under the rear wing, downwash behind it.
  { pts: [[-0.04, .55, 1], [.08, .546, 1], [.17, .505, 1.1], [.28, .47, 1.22], [.36, .442, 1.3], [.43, .405, 1.18], [.47, .372, 1.35], [.54, .352, 1.42], [.64, .358, 1.46], [.72, .355, 1.3], [.8, .37, 1.02], [.93, .45, .86], [1.06, .52, .68]], n: 8, spread: .02, layer: 'near' },
  // Over the airbox and camera fin, upwash over the rear wing, wake.
  { pts: [[-0.04, .465, 1], [.12, .462, 1], [.26, .432, 1.1], [.38, .392, 1.25], [.46, .352, 1.35], [.53, .282, 1.5], [.6, .25, 1.6], [.7, .238, 1.52], [.8, .222, 1.42], [.9, .215, 1.22], [.98, .25, .9], [1.06, .31, .68]], n: 10, spread: .026, layer: 'near', wake: true },
  // Higher free stream, gently lifted by the car.
  { pts: [[-0.04, .365, 1], [.2, .358, 1], [.4, .322, 1.05], [.55, .232, 1.14], [.7, .185, 1.18], [.85, .165, 1.12], [1.06, .195, .95]], n: 6, spread: .032, layer: 'near', faint: true },
  // Far side: over the far front wheel and along the far sidepod (mostly hidden by the car).
  { pts: [[-0.04, .52, 1], [.12, .52, 1], [.2, .44, 1.12], [.3, .438, 1.22], [.45, .43, 1.32], [.62, .42, 1.42], [.8, .42, 1.3], [.95, .382, 1], [1.06, .36, .78]], n: 7, spread: .02, layer: 'far' },
  // Far side: under the floor, accelerated, visible between the wheels.
  { pts: [[-0.04, .645, 1], [.12, .635, 1.1], [.25, .668, 1.3], [.4, .672, 1.45], [.6, .665, 1.68], [.8, .655, 1.52], [.95, .622, 1.1], [1.06, .6, .8]], n: 8, spread: .018, layer: 'far' },
];

// Approximate outline of the car in the photo (normalised), used to hide far-side strands behind it.
const SILHOUETTE = [[.07, .69], [.1, .55], [.15, .55], [.155, .5], [.19, .455], [.24, .45], [.27, .49], [.33, .47], [.37, .44], [.42, .42], [.44, .4], [.47, .395], [.52, .37], [.525, .34], [.54, .31], [.58, .3], [.6, .33], [.68, .33], [.72, .32], [.72, .27], [.9, .28], [.91, .33], [.91, .4], [.92, .44], [.93, .5], [.93, .58], [.91, .63], [.87, .65], [.82, .64], [.8, .62], [.7, .64], [.62, .66], [.52, .68], [.51, .72], [.47, .76], [.42, .755], [.39, .72], [.38, .745], [.32, .735], [.2, .71], [.1, .7]];

const STOPS = [[.7, [31, 92, 255]], [.95, [34, 211, 238]], [1.25, [163, 230, 53]], [1.55, [250, 204, 21]]];
function speedColour(s, a) {
  if (s <= STOPS[0][0]) return `rgba(${STOPS[0][1].join(',')},${a})`;
  for (let i = 1; i < STOPS.length; i += 1) {
    if (s <= STOPS[i][0]) {
      const [s0, c0] = STOPS[i - 1]; const [s1, c1] = STOPS[i]; const t = (s - s0) / (s1 - s0);
      return `rgba(${c0.map((c, k) => Math.round(c + (c1[k] - c) * t)).join(',')},${a})`;
    }
  }
  return `rgba(${STOPS[STOPS.length - 1][1].join(',')},${a})`;
}

function catmull(points, samples = 90) {
  const out = [];
  const p = [points[0], ...points, points[points.length - 1]];
  for (let i = 1; i < p.length - 2; i += 1) {
    for (let k = 0; k < samples / (points.length - 1); k += 1) {
      const t = k / (samples / (points.length - 1));
      const t2 = t * t; const t3 = t2 * t;
      const f = j => 0.5 * ((2 * p[i][j]) + (-p[i - 1][j] + p[i + 1][j]) * t + (2 * p[i - 1][j] - 5 * p[i][j] + 4 * p[i + 1][j] - p[i + 2][j]) * t2 + (-p[i - 1][j] + 3 * p[i][j] - 3 * p[i + 1][j] + p[i + 2][j]) * t3);
      out.push([f(0), f(1), f(2)]);
    }
  }
  out.push(points[points.length - 1]);
  return out;
}

// Deterministic pseudo-random so the strands never jump between renders.
const rand = seed => { const x = Math.sin(seed * 127.1) * 43758.5453; return x - Math.floor(x); };

function buildStrands() {
  const strands = [];
  GUIDES.forEach((guide, g) => {
    const curve = catmull(guide.pts);
    for (let i = 0; i < guide.n; i += 1) {
      const base = (guide.n === 1 ? 0 : i / (guide.n - 1) - 0.5) * guide.spread + (rand(g * 31 + i) - 0.5) * guide.spread * 0.35;
      const pts = curve.map(([x, y, s], j) => {
        const prev = curve[Math.max(0, j - 1)]; const next = curve[Math.min(curve.length - 1, j + 1)];
        let dx = (next[0] - prev[0]) * PHOTO_ASPECT; let dy = next[1] - prev[1];
        const len = Math.hypot(dx, dy) || 1; dx /= len; dy /= len;
        const squeeze = base / Math.pow(Math.max(s, 0.5), 0.9);          // faster air = strands bunch together
        let ny = y + dx * squeeze; let nx = x - (dy * squeeze) / PHOTO_ASPECT;
        if (guide.wake && x > 0.9) ny += Math.sin((x - 0.9) * 60 + i * 1.7) * 0.012 * ((x - 0.9) / 0.16);
        return [nx, ny, s];
      });
      strands.push({ pts, layer: guide.layer, faint: guide.faint, fadeIn: guide.fadeIn, speed: 0.75 + rand(g * 7 + i * 3) * 0.5, phase: rand(g * 13 + i) });
    }
  });
  return strands;
}
const STRANDS = buildStrands();

export default function PhotoAirflow({ imgRef }) {
  const canvasRef = useRef(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    const host = canvas?.parentElement;
    if (!canvas || !host) return undefined;
    const ctx = canvas.getContext('2d');
    const far = document.createElement('canvas');
    const farCtx = far.getContext('2d');
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    let geometry = null; let raf = 0; let visible = true;

    const layout = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = host.clientWidth; const h = host.clientHeight;
      canvas.width = far.width = Math.round(w * dpr); canvas.height = far.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`; canvas.style.height = `${h}px`;
      const img = imgRef?.current;
      const aspect = img?.naturalWidth ? img.naturalWidth / img.naturalHeight : PHOTO_ASPECT;
      // object-fit: cover, object-position: 50% 50%
      const scale = Math.max(w / aspect, h);                // rendered photo height in CSS px
      const dw = scale * aspect; const dh = scale;
      const ox = (w - dw) / 2; const oy = (h - dh) / 2;
      const map = ([x, y]) => [(ox + x * dw) * dpr, (oy + y * dh) * dpr];
      const unit = Math.max(0.75, dh / 520);                // stroke widths follow the photo's scale
      geometry = {
        dpr, unit,
        silhouette: (() => { const p = new Path2D(); SILHOUETTE.forEach((pt, i) => { const [x, y] = map(pt); if (i) p.lineTo(x, y); else p.moveTo(x, y); }); p.closePath(); return p; })(),
        strands: STRANDS.map(strand => {
          const pts = strand.pts.map(map);
          const path = new Path2D(); pts.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
          let length = 0; for (let i = 1; i < pts.length; i += 1) length += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
          const x0 = pts[0][0]; const x1 = pts[pts.length - 1][0];
          const gradient = (target, alpha) => {
            const gr = target.createLinearGradient(x0, 0, x1, 0);
            strand.pts.forEach((p, i) => {
              if (i % 6 && i !== strand.pts.length - 1) return;
              const t = Math.min(1, Math.max(0, (pts[i][0] - x0) / ((x1 - x0) || 1)));
              const fade = strand.fadeIn ? Math.min(1, i / 18) : 1;
              const edge = Math.min(1, i / 8, (strand.pts.length - 1 - i) / 8);
              gr.addColorStop(t, speedColour(p[2], alpha * fade * edge));
            });
            return gr;
          };
          return { ...strand, path, length, gradient };
        }),
      };
      if (reduced) draw(0.6);
    };

    const strokeStrand = (target, s, t) => {
      const { unit, dpr } = geometry;
      const near = s.layer === 'near';
      const width = (near ? 0.85 : 0.7) * unit * dpr * (s.faint ? 0.75 : 1);
      const base = near ? (s.faint ? 0.1 : 0.2) : 0.15;
      target.lineCap = 'round';
      target.setLineDash([]);
      target.lineWidth = width;
      target.strokeStyle = s.gradBase || (s.gradBase = s.gradient(target, base));
      target.stroke(s.path);
      // travelling light pulses: front-to-rear, faster for faster strands
      const dash = Math.max(14, s.length * 0.07); const gap = s.length * 0.38;
      target.setLineDash([dash, gap]);
      target.lineDashOffset = -((t * 140 * s.speed * dpr * unit) + s.phase * (dash + gap));
      target.lineWidth = width * 2.2;
      target.strokeStyle = s.gradGlow || (s.gradGlow = s.gradient(target, near ? 0.08 : 0.05));
      target.stroke(s.path);
      target.lineWidth = width * 1.1;
      target.strokeStyle = s.gradHot || (s.gradHot = s.gradient(target, near ? 0.6 : 0.38));
      target.stroke(s.path);
    };

    const draw = t => {
      if (!geometry) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      farCtx.clearRect(0, 0, far.width, far.height);
      farCtx.globalCompositeOperation = 'lighter';
      geometry.strands.forEach(s => { if (s.layer === 'far') strokeStrand(farCtx, s, t); });
      farCtx.globalCompositeOperation = 'destination-out';       // hide the parts behind the car
      farCtx.fill(geometry.silhouette);
      ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(far, 0, 0);
      ctx.globalCompositeOperation = 'lighter';
      geometry.strands.forEach(s => { if (s.layer === 'near') strokeStrand(ctx, s, t); });
    };

    layout();
    const ro = new ResizeObserver(() => { layout(); });
    ro.observe(host);
    const img = imgRef?.current;
    const onLoad = () => layout();
    img?.addEventListener('load', onLoad);
    const io = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }, { threshold: 0.01 });
    io.observe(host);
    const start = performance.now();
    const tick = now => {
      raf = requestAnimationFrame(tick);
      if (!visible || document.hidden || reduced) return;
      draw((now - start) / 1000);
    };
    if (!reduced) raf = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); img?.removeEventListener('load', onLoad); };
  }, [imgRef]);

  return <canvas ref={canvasRef} className="photo-airflow" aria-hidden="true"/>;
}
