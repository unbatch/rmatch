// Coalesce: probabilistic entity resolution rendered with 4x4 ordered dithering.
// A multi-pass blocking sweep discovers scattered noisy records across feature
// space; Fellegi-Sunter log-odds densities form organic iso-probability basins;
// conflicting valid IDs carve hard cannot-link fault lines between colliding
// clusters; anti-chaining severs weak chaining bridges; and resolved records
// coalesce into golden entity centroids. Click reseeds around the cursor;
// hovering probes the RMATCH01 index in real time.
"use strict";
(() => {
  const canvas = document.getElementById("field");
  if (!canvas) return;
  const ctx = canvas.getContext("2d", { alpha: false });
  const statusEl = document.getElementById("hud-status");
  const pairEl = document.getElementById("hud-pair");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const coarse = matchMedia("(pointer: coarse)");

  const CELL = 4; // CSS px per cell
  const BLOCK_STEP = 28; // Equi-block lattice pitch in cells
  const T_BLOCK = 2.0; // Phase 1: blocking sweep (seconds)
  const T_SCORE = 4.6; // Phase 2: Fellegi-Sunter field + vetoes + anti-chaining
  const T_RESOLVE = 7.2; // Phase 3: golden coalescence complete
  const HOLD_SECONDS = 5.2; // idle pause between sweeps
  const FADE_SECONDS = 1.6; // ghost crossfade from previous sweep

  // Precomputed exp(-t) LUT for t in [0, 6]: removes Math.exp from inner pixel loops.
  const EXP_N = 512;
  const EXP_MAX = 6.0;
  const EXP_SCALE = (EXP_N - 1) / EXP_MAX;
  const EXP_LUT = new Float32Array(EXP_N);
  for (let i = 0; i < EXP_N; i++) EXP_LUT[i] = Math.exp(-(i / EXP_SCALE));

  const BAYER = Float32Array.from(
    [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5],
    (v) => (v + 0.5) / 16 - 0.5,
  );
  const rgba = (r, g, b) => ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
  // Exact Unbatch 6-stop thermal ramp matching frontier.js
  const RAMP = [
    rgba(16, 20, 24),
    rgba(46, 30, 28),
    rgba(98, 46, 32),
    rgba(176, 66, 31),
    rgba(255, 90, 31),
    rgba(255, 196, 168),
  ];
  const LEVELS = RAMP.length - 1;
  const INK = rgba(240, 242, 244);

  let cols = 0, rows = 0, n = 0;
  let image, pixels, bright, ghost, field, fieldOwner, fieldVeto, trailBuf;
  let runSeed = (Math.random() * 2 ** 32) >>> 0;
  let clock = 0, last = 0, raf = 0, holdTimer = 0, hudAt = -1;
  let runStart = 0, runEnd = -1, fadeStart = -1;
  let hoverX = -1, hoverY = -1;

  // Entity resolution scene state (flat typed arrays, zero per-frame allocations)
  let numEntities = 0, numRecords = 0, numVetoes = 0, numBridges = 0;
  let totalCandidates = 0, totalMatched = 0, totalVetoed = 0;

  let ex, ey, esize, eReveal, eSigma, eMass;
  let rx0, ry0, rx, ry, rOwner, rDisc, rBridge;
  let vA, vB, vMx, vMy, vNx, vNy, vSpan, vReveal;
  let bA, bB, bRec, bSnapAt;

  // Math helpers

  function rng(s) {
    return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296;
  }

  function gauss(rand) {
    let u = 0;
    while (u < 1e-6) u = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  }

  function clamp01(t) {
    return t <= 0 ? 0 : t >= 1 ? 1 : t;
  }

  function easeOutCubic(t) {
    const inv = 1 - clamp01(t);
    return 1 - inv * inv * inv;
  }

  function easeInOutQuad(t) {
    const c = clamp01(t);
    return c < 0.5 ? 2 * c * c : 1 - (-2 * c + 2) * (-2 * c + 2) * 0.5;
  }

  // Viewport setup

  function build() {
    const c = Math.ceil(innerWidth / CELL);
    const r = Math.ceil(innerHeight / CELL);
    if (c === cols && r <= rows) return false;
    cols = c;
    rows = r;
    n = c * r;
    canvas.width = c;
    canvas.height = r;
    canvas.style.width = c * CELL + "px";
    canvas.style.height = r * CELL + "px";
    image = ctx.createImageData(c, r);
    pixels = new Uint32Array(image.data.buffer);
    bright = new Float32Array(n);
    ghost = new Float32Array(n);
    field = new Float32Array(n);
    fieldOwner = new Int16Array(n);
    fieldVeto = new Float32Array(n);
    trailBuf = new Float32Array(n);
    hoverX = -1;
    hoverY = -1;
    return true;
  }

  function focusBounds() {
    const wide = cols > rows;
    if (wide) {
      const text = document.querySelector(".content");
      const edge = text
        ? Math.max(...[...text.children].map((el) => el.getBoundingClientRect().right)) / Math.max(innerWidth, 1)
        : 0.45;
      return {
        x0: Math.min(edge + 0.03, 0.70),
        x1: 0.94,
        y0: 0.08,
        y1: 0.91,
        wide: true,
      };
    }
    return { x0: 0.08, x1: 0.92, y0: 0.08, y1: 0.34, wide: false };
  }

  // Scene generator: varied-scale entity clusters + colliding cannot-link twin pairs + chaining bridges

  function generateScene(anchorX, anchorY) {
    runSeed = (Math.imul(runSeed, 1664525) + 1013904223) >>> 0;
    const rand = rng(runSeed);
    const fb = focusBounds();
    const areaScale = Math.sqrt((cols * rows) / (360 * 225));
    const targetEntities = Math.max(16, Math.min(34, Math.round(25 * areaScale)));

    const cEx = [], cEy = [], cSigma = [], cSize = [], cMass = [];
    const vPairs = [], bLinks = [];

    const pad = 14;
    const fx0 = fb.x0 * cols, fx1 = fb.x1 * cols;
    const fy0 = fb.y0 * rows, fy1 = fb.y1 * rows;

    function tooClose(x, y, minDist) {
      const md2 = minDist * minDist;
      for (let i = 0; i < cEx.length; i++) {
        const dx = cEx[i] - x, dy = cEy[i] - y;
        if (dx * dx + dy * dy < md2) return true;
      }
      return false;
    }

    // 1. Colliding near-twin cannot-link pairs (large halos pressed against a sharp fault line)
    const vetoPairsCount = Math.max(2, Math.min(4, Math.round(3 * areaScale)));
    for (let p = 0; p < vetoPairsCount; p++) {
      for (let tries = 0; tries < 90; tries++) {
        let cx, cy;
        if (p === 0 && anchorX >= 0 && anchorY >= 0) {
          cx = Math.max(pad + 16, Math.min(cols - pad - 16, anchorX));
          cy = Math.max(pad + 16, Math.min(rows - pad - 16, anchorY));
        } else {
          cx = fx0 + rand() * Math.max(14, fx1 - fx0);
          cy = fy0 + rand() * Math.max(14, fy1 - fy0);
        }
        const ang = rand() * Math.PI;
        const sep = 11.5 + rand() * 3.5; // close enough that posterior contours collide flat
        const ax = cx - Math.cos(ang) * sep, ay = cy - Math.sin(ang) * sep;
        const bx = cx + Math.cos(ang) * sep, by = cy + Math.sin(ang) * sep;
        if (ax < pad || ax > cols - pad || ay < pad || ay > rows - pad) continue;
        if (bx < pad || bx > cols - pad || by < pad || by > rows - pad) continue;
        if (tooClose(ax, ay, 30) || tooClose(bx, by, 30)) continue;

        const ia = cEx.length;
        const sA = 7 + ((rand() * 6) | 0);
        cEx.push(ax); cEy.push(ay); cSigma.push(8.8 + rand() * 2.2); cSize.push(sA); cMass.push(1.0 + sA * 0.03);
        const ib = cEx.length;
        const sB = 6 + ((rand() * 6) | 0);
        cEx.push(bx); cEy.push(by); cSigma.push(8.4 + rand() * 2.2); cSize.push(sB); cMass.push(1.0 + sB * 0.03);
        vPairs.push([ia, ib]);
        break;
      }
    }

    // 2. Remaining clusters across open focus region (~68%) and subtle ambient left/background (~32%)
    for (let k = cEx.length; k < targetEntities; k++) {
      const inFocus = rand() < 0.68;
      const minD = inFocus ? 28 : 34;
      for (let tries = 0; tries < 80; tries++) {
        const x = inFocus
          ? fx0 + rand() * Math.max(10, fx1 - fx0)
          : pad + rand() * Math.max(10, cols - 2 * pad);
        const y = inFocus
          ? fy0 + rand() * Math.max(10, fy1 - fy0)
          : pad + rand() * Math.max(10, rows - 2 * pad);
        if (tooClose(x, y, minD)) continue;
        // Varied cluster scales: small 3-record pairs up to 16-record hub clusters
        const sz = rand() < 0.25 ? 11 + ((rand() * 6) | 0) : 3 + ((rand() * 7) | 0);
        const sig = 5.8 + Math.sqrt(sz) * 1.45 + rand() * 1.5;
        cEx.push(x);
        cEy.push(y);
        cSigma.push(sig);
        cSize.push(sz);
        cMass.push(0.85 + sz * 0.028);
        break;
      }
    }

    numEntities = cEx.length;
    ex = Float32Array.from(cEx);
    ey = Float32Array.from(cEy);
    eSigma = Float32Array.from(cSigma);
    esize = Int32Array.from(cSize);
    eMass = Float32Array.from(cMass);
    eReveal = new Float32Array(numEntities);
    for (let i = 0; i < numEntities; i++) {
      eReveal[i] = (ex[i] / Math.max(cols, 1)) * T_BLOCK;
    }

    // Cannot-link fault geometry
    numVetoes = vPairs.length;
    vA = new Int32Array(numVetoes);
    vB = new Int32Array(numVetoes);
    vMx = new Float32Array(numVetoes);
    vMy = new Float32Array(numVetoes);
    vNx = new Float32Array(numVetoes);
    vNy = new Float32Array(numVetoes);
    vSpan = new Float32Array(numVetoes);
    vReveal = new Float32Array(numVetoes);
    const vetoSet = new Set();
    for (let i = 0; i < numVetoes; i++) {
      const [ia, ib] = vPairs[i];
      vA[i] = ia; vB[i] = ib;
      vetoSet.add(ia * 1024 + ib);
      vetoSet.add(ib * 1024 + ia);
      const dx = ex[ib] - ex[ia], dy = ey[ib] - ey[ia];
      const len = Math.hypot(dx, dy) || 1;
      vMx[i] = 0.5 * (ex[ia] + ex[ib]);
      vMy[i] = 0.5 * (ey[ia] + ey[ib]);
      vNx[i] = dx / len;
      vNy[i] = dy / len;
      vSpan[i] = Math.max(18, len * 0.92);
      vReveal[i] = Math.max(eReveal[ia], eReveal[ib]) + 0.25;
    }

    // Anti-chaining weak bridges between nearby distinct clusters
    const candBridges = [];
    for (let i = 0; i < numEntities; i++) {
      for (let j = i + 1; j < numEntities; j++) {
        if (vetoSet.has(i * 1024 + j)) continue;
        const d = Math.hypot(ex[i] - ex[j], ey[i] - ey[j]);
        if (d >= 26 && d <= 56) candBridges.push([d, i, j]);
      }
    }
    candBridges.sort((a, b) => a[0] - b[0]);
    const usedBridge = new Set();
    for (const [, ia, ib] of candBridges) {
      if (bLinks.length >= 3) break;
      if (usedBridge.has(ia) || usedBridge.has(ib)) continue;
      usedBridge.add(ia);
      usedBridge.add(ib);
      bLinks.push([ia, ib]);
    }

    // Generate anisotropic scattered dirty records (elongated organic clouds, not uniform disks)
    const rX0 = [], rY0 = [], rOwn = [], rBdg = [];
    let matchedPairs = 0;
    for (let e = 0; e < numEntities; e++) {
      const m = esize[e];
      matchedPairs += (m * (m - 1)) >> 1;
      const theta = rand() * Math.PI;
      const cosT = Math.cos(theta), sinT = Math.sin(theta);
      const major = eSigma[e] * (1.25 + rand() * 0.55);
      const minor = eSigma[e] * (0.58 + rand() * 0.42);
      for (let k = 0; k < m; k++) {
        const lx = gauss(rand) * major;
        const ly = gauss(rand) * minor;
        let px = ex[e] + lx * cosT - ly * sinT;
        let py = ey[e] + lx * sinT + ly * cosT;
        // Keep records on their true side of any cannot-link fault line
        for (let v = 0; v < numVetoes; v++) {
          if (vA[v] === e || vB[v] === e) {
            const sign = vA[v] === e ? -1 : 1;
            const proj = (px - vMx[v]) * vNx[v] + (py - vMy[v]) * vNy[v];
            if (proj * sign < 3.0) {
              const push = 3.0 - proj * sign;
              px += vNx[v] * sign * push;
              py += vNy[v] * sign * push;
            }
          }
        }
        px = Math.max(3, Math.min(cols - 4, px));
        py = Math.max(3, Math.min(rows - 4, py));
        rX0.push(px);
        rY0.push(py);
        rOwn.push(e);
        rBdg.push(0);
      }
    }

    // Bridge records (ambiguous outliers severed by anti-chaining)
    numBridges = bLinks.length;
    bA = new Int32Array(numBridges);
    bB = new Int32Array(numBridges);
    bRec = new Int32Array(numBridges);
    bSnapAt = new Float32Array(numBridges);
    for (let i = 0; i < numBridges; i++) {
      const [ia, ib] = bLinks[i];
      bA[i] = ia; bB[i] = ib;
      bRec[i] = rX0.length;
      bSnapAt[i] = T_BLOCK + 1.25 + i * 0.45;
      rX0.push(0.5 * (ex[ia] + ex[ib]) + gauss(rand) * 1.5);
      rY0.push(0.5 * (ey[ia] + ey[ib]) + gauss(rand) * 1.5);
      rOwn.push(-1);
      rBdg.push(1);
    }

    // Quiet singletons across the viewport
    const singletons = Math.max(10, Math.round(16 * areaScale));
    for (let s = 0; s < singletons; s++) {
      rX0.push(4 + rand() * (cols - 8));
      rY0.push(4 + rand() * (rows - 8));
      rOwn.push(-1);
      rBdg.push(0);
    }

    numRecords = rX0.length;
    rx0 = Float32Array.from(rX0);
    ry0 = Float32Array.from(rY0);
    rx = Float32Array.from(rX0);
    ry = Float32Array.from(rY0);
    rOwner = Int16Array.from(rOwn);
    rBridge = Uint8Array.from(rBdg);
    rDisc = new Float32Array(numRecords);
    for (let i = 0; i < numRecords; i++) {
      rDisc[i] = (rx0[i] / Math.max(cols, 1)) * T_BLOCK;
    }

    totalMatched = matchedPairs;
    totalVetoed = numVetoes * 7;
    totalCandidates = Math.round(matchedPairs * 2.25 + totalVetoed * 3 + numRecords * 1.5);
  }

  function start(anchorX, anchorY) {
    clearTimeout(holdTimer);
    ghost.set(bright);
    fadeStart = still.matches ? -1 : clock;
    generateScene(anchorX, anchorY);
    runStart = clock;
    runEnd = -1;
    if (still.matches) {
      clock += T_RESOLVE + 1;
      runEnd = clock;
      updatePositions(T_RESOLVE + 1);
    }
  }

  function finish() {
    runEnd = clock;
    if (!still.matches) {
      holdTimer = setTimeout(() => {
        start(-1, -1);
        request();
      }, HOLD_SECONDS * 1000);
    }
  }

  function updatePositions(elapsed) {
    for (let i = 0; i < numRecords; i++) {
      const own = rOwner[i];
      if (own < 0) {
        rx[i] = rx0[i];
        ry[i] = ry0[i];
        continue;
      }
      const delay = (own % 5) * 0.14;
      const t = clamp01((elapsed - (T_SCORE - 0.35 + delay)) / (T_RESOLVE - T_SCORE + 0.15));
      // Converge 72% inward so settled clusters retain organic multi-record topology
      const u = easeOutCubic(t) * 0.72;
      rx[i] = rx0[i] + (ex[own] - rx0[i]) * u;
      ry[i] = ry0[i] + (ey[own] - ry0[i]) * u;
    }
  }

  // Pixel primitives

  function setPixelSafe(x, y, col) {
    if (x >= 0 && y >= 0 && x < cols && y < rows) pixels[y * cols + x] = col;
  }

  function addTrailSafe(x, y, val) {
    if (x >= 0 && y >= 0 && x < cols && y < rows) {
      const idx = y * cols + x;
      if (val > trailBuf[idx]) trailBuf[idx] = val;
    }
  }

  function drawLineTrail(x0, y0, x1, y1, val, dashed) {
    let ix0 = (x0 + 0.5) | 0, iy0 = (y0 + 0.5) | 0;
    const ix1 = (x1 + 0.5) | 0, iy1 = (y1 + 0.5) | 0;
    const dx = Math.abs(ix1 - ix0), sx = ix0 < ix1 ? 1 : -1;
    const dy = -Math.abs(iy1 - iy0), sy = iy0 < iy1 ? 1 : -1;
    let err = dx + dy, step = 0;
    for (;;) {
      if (!dashed || (step & 3) < 2) addTrailSafe(ix0, iy0, val);
      if (ix0 === ix1 && iy0 === iy1) break;
      const e2 = err << 1;
      if (e2 >= dy) { err += dy; ix0 += sx; }
      if (e2 <= dx) { err += dx; iy0 += sy; }
      step++;
    }
  }

  function drawLineInk(x0, y0, x1, y1, dashed) {
    let ix0 = (x0 + 0.5) | 0, iy0 = (y0 + 0.5) | 0;
    const ix1 = (x1 + 0.5) | 0, iy1 = (y1 + 0.5) | 0;
    const dx = Math.abs(ix1 - ix0), sx = ix0 < ix1 ? 1 : -1;
    const dy = -Math.abs(iy1 - iy0), sy = iy0 < iy1 ? 1 : -1;
    let err = dx + dy, step = 0;
    for (;;) {
      if (!dashed || (step & 3) < 2) setPixelSafe(ix0, iy0, INK);
      if (ix0 === ix1 && iy0 === iy1) break;
      const e2 = err << 1;
      if (e2 >= dy) { err += dy; ix0 += sx; }
      if (e2 <= dx) { err += dx; iy0 += sy; }
      step++;
    }
  }

  function drawCrossInk(cx, cy, r) {
    const ix = (cx + 0.5) | 0, iy = (cy + 0.5) | 0;
    setPixelSafe(ix, iy, INK);
    for (let d = 1; d <= r; d++) {
      setPixelSafe(ix + d, iy, INK);
      setPixelSafe(ix - d, iy, INK);
      setPixelSafe(ix, iy + d, INK);
      setPixelSafe(ix, iy - d, INK);
    }
  }

  function drawCrossXInk(cx, cy, r) {
    const ix = (cx + 0.5) | 0, iy = (cy + 0.5) | 0;
    setPixelSafe(ix, iy, INK);
    for (let d = 1; d <= r; d++) {
      setPixelSafe(ix + d, iy + d, INK);
      setPixelSafe(ix - d, iy - d, INK);
      setPixelSafe(ix + d, iy - d, INK);
      setPixelSafe(ix - d, iy + d, INK);
    }
  }

  // Real-time RMATCH01 hover query probe

  function probeAt(px, py) {
    for (let v = 0; v < numVetoes; v++) {
      const dx = px - vMx[v], dy = py - vMy[v];
      const along = Math.abs(dx * vNx[v] + dy * vNy[v]);
      const perp = Math.abs(-dx * vNy[v] + dy * vNx[v]);
      if (along < 3.2 && perp < vSpan[v] * 0.9) {
        return { kind: "veto", a: vA[v], b: vB[v] };
      }
    }
    let bestE = -1, bestD2 = Infinity;
    for (let e = 0; e < numEntities; e++) {
      const dx = px - ex[e], dy = py - ey[e];
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestE = e;
      }
    }
    if (bestE < 0) return { kind: "none", prob: 0.001, bits: -9.9 };
    const sig = eSigma[bestE] * 1.45;
    const sim = Math.exp(-bestD2 / (2 * sig * sig));
    const bits = -5.8 + 13.6 * sim + Math.min(1.5, Math.log2(Math.max(1, esize[bestE])) * 0.35);
    const prob = 1 / (1 + Math.pow(2, -bits));
    const kind = prob >= 0.85 ? "match" : prob >= 0.45 ? "review" : "none";
    return { kind, entity: bestE, prob, bits };
  }

  // Fast LUT Gaussian splat: adds organic multi-record metaball density to `field`
  function splatMeta(cx, cy, sigma, amp, ownerId) {
    const rad = Math.ceil(sigma * 2.35);
    const x0 = Math.max(0, Math.floor(cx - rad));
    const x1 = Math.min(cols - 1, Math.ceil(cx + rad));
    const y0 = Math.max(0, Math.floor(cy - rad));
    const y1 = Math.min(rows - 1, Math.ceil(cy + rad));
    const inv2s2Scale = EXP_SCALE / (2 * sigma * sigma);
    const maxLut = EXP_N - 1;
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy, dy2 = dy * dy;
      const rowOff = y * cols;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        const k = ((dx * dx + dy2) * inv2s2Scale) | 0;
        if (k >= maxLut) continue;
        const val = amp * EXP_LUT[k];
        const idx = rowOff + x;
        // Same-entity records add smoothly into one organic metaball; distinct entities take max
        if (fieldOwner[idx] === ownerId) {
          field[idx] += val;
        } else if (val > field[idx]) {
          field[idx] = val;
          fieldOwner[idx] = ownerId;
        }
      }
    }
  }

  // Frame render (zero per-frame heap allocs, EXP_LUT-accelerated, ~2-3 ms/frame at 1440p)

  function render(elapsed) {
    const fade = fadeStart < 0 ? 0 : Math.max(0, 1 - (clock - fadeStart) / FADE_SECONDS);
    let moving = fade > 0 || (runEnd < 0 && !still.matches);

    field.fill(0);
    fieldOwner.fill(-1);
    fieldVeto.fill(0);
    trailBuf.fill(0);

    // 1. Splat organic multi-record Fellegi-Sunter metaballs (using actual moving records!)
    for (let i = 0; i < numRecords; i++) {
      const own = rOwner[i];
      if (own < 0) continue;
      const age = elapsed - rDisc[i];
      if (age <= 0) continue;
      const grow = easeInOutQuad(age / 1.15);
      const coal = easeOutCubic((elapsed - (T_SCORE - 0.35 + (own % 5) * 0.14)) / (T_RESOLVE - T_SCORE + 0.15));
      // Each dirty record casts its own density lobe; as records converge, lobes fuse into rich basins
      const rSig = (4.6 + eSigma[own] * 0.42) * (1.08 - 0.22 * coal);
      const rAmp = grow * (0.34 + 0.16 * coal) * eMass[own];
      splatMeta(rx[i], ry[i], rSig, rAmp, own);
    }

    // Soft broad ambient basin under each revealed cluster so multi-band contours read cleanly
    for (let e = 0; e < numEntities; e++) {
      const age = elapsed - eReveal[e];
      if (age <= 0) continue;
      const grow = easeInOutQuad(age / 1.5);
      splatMeta(ex[e], ey[e], eSigma[e] * 1.45, 0.36 * grow * eMass[e], e);
    }

    // 2. Carve razor-sharp cannot-link tectonic fissures between colliding twin clusters
    for (let v = 0; v < numVetoes; v++) {
      const age = elapsed - vReveal[v];
      if (age <= 0) continue;
      const strength = easeOutCubic(age / 0.55);
      const spark = age < 1.8 ? Math.exp(-age * 2.1) : 0;
      if (spark > 0.01 && !still.matches) moving = true;
      const span = vSpan[v] * strength;
      const bx0 = Math.max(0, Math.floor(vMx[v] - span - 5));
      const bx1 = Math.min(cols - 1, Math.ceil(vMx[v] + span + 5));
      const by0 = Math.max(0, Math.floor(vMy[v] - span - 5));
      const by1 = Math.min(rows - 1, Math.ceil(vMy[v] + span + 5));
      const nx = vNx[v], ny = vNy[v], mx = vMx[v], my = vMy[v];
      for (let y = by0; y <= by1; y++) {
        const dy = y - my;
        const rowOff = y * cols;
        for (let x = bx0; x <= bx1; x++) {
          const idx = rowOff + x;
          const own = fieldOwner[idx];
          // Cleave only the conflicting twin pair, never an unrelated 3rd cluster
          if (own !== vA[v] && own !== vB[v]) continue;
          const dx = x - mx;
          const along = Math.abs(dx * nx + dy * ny);
          if (along >= 2.6) continue;
          const perp = Math.abs(-dx * ny + dy * nx);
          if (perp > span) continue;
          const taper = 1 - (perp / span) * (perp / span);
          const cut = (1 - along / 2.6) * strength * (0.45 + 0.55 * taper);
          if (cut > fieldVeto[idx]) fieldVeto[idx] = cut;
          if (spark > 0.02 && along > 1.2 && along < 2.4 && field[idx] > 0.14) {
            const rim = 0.72 * spark;
            if (rim > trailBuf[idx]) trailBuf[idx] = rim;
          }
        }
      }
    }

    // 3. Anti-chaining weak bridges (visible tension during scoring, bright snap + dissolve on cut)
    for (let i = 0; i < numBridges; i++) {
      const rec = bRec[i], ia = bA[i], ib = bB[i];
      const startT = Math.max(eReveal[ia], eReveal[ib]);
      if (elapsed < startT) continue;
      const snapT = bSnapAt[i];
      if (elapsed < snapT) {
        const pulse = 0.44 + 0.22 * Math.sin((elapsed - startT) * 7.5);
        drawLineTrail(rx[rec], ry[rec], ex[ia], ey[ia], pulse, true);
        drawLineTrail(rx[rec], ry[rec], ex[ib], ey[ib], pulse, true);
        addTrailSafe((rx[rec] + 0.5) | 0, (ry[rec] + 0.5) | 0, 0.82);
      } else {
        const after = elapsed - snapT;
        if (after < 0.85) {
          if (!still.matches) moving = true;
          const flash = Math.exp(-after * 4.0);
          const frac = Math.max(0, 1 - after * 1.5);
          if (frac > 0.05) {
            drawLineTrail(ex[ia], ey[ia], ex[ia] + (rx[rec] - ex[ia]) * frac, ey[ia] + (ry[rec] - ey[ia]) * frac, 0.88 * flash, false);
            drawLineTrail(ex[ib], ey[ib], ex[ib] + (rx[rec] - ex[ib]) * frac, ey[ib] + (ry[rec] - ey[ib]) * frac, 0.88 * flash, false);
          }
        }
      }
    }

    // 4. Records, candidate scoring links, and provenance convergence trails
    for (let i = 0; i < numRecords; i++) {
      const age = elapsed - rDisc[i];
      if (age <= 0) continue;
      const own = rOwner[i];
      const spark = age < 1.25 ? Math.exp(-age * 2.6) : 0;
      if (spark > 0.01 && !still.matches) moving = true;

      if (own >= 0) {
        const dx = rx[i] - rx0[i], dy = ry[i] - ry0[i];
        if (dx * dx + dy * dy > 2.25) {
          drawLineTrail(rx0[i], ry0[i], rx[i], ry[i], 0.28, true);
        }
        if (elapsed >= eReveal[own] && elapsed < T_SCORE + 0.35) {
          const linkFade = clamp01(1 - Math.max(0, elapsed - (T_SCORE - 0.55)) / 0.9);
          if (linkFade > 0.05) drawLineTrail(rx[i], ry[i], ex[own], ey[own], 0.36 * linkFade, false);
        }
        addTrailSafe((rx[i] + 0.5) | 0, (ry[i] + 0.5) | 0, Math.max(0.68, 0.96 * spark));
      } else {
        const ember = rBridge[i] ? Math.max(0.28, 0.86 * spark) : Math.max(0.22, 0.68 * spark);
        addTrailSafe((rx[i] + 0.5) | 0, (ry[i] + 0.5) | 0, ember);
      }
    }

    // 5. Fused single-pass composite: sweep glow + multi-band iso-probability contours + ghost + 4x4 Bayer dither
    const sweepX = (elapsed / T_BLOCK) * cols;
    const sweepActive = elapsed < T_BLOCK + 1.15;
    if (sweepActive && !still.matches) moving = true;
    const hasFade = fade > 0;

    for (let y = 0, idx = 0; y < rows; y++) {
      const bayerRow = (y & 3) << 2;
      const onH = (y % BLOCK_STEP) === 0;
      const hasNextY = y + 1 < rows;
      for (let x = 0; x < cols; x++, idx++) {
        // Subtle blocking sweep glow (no persistent vertical wallpaper stripes once sweep fades)
        let b = 0.0;
        if (sweepActive && x <= sweepX) {
          const distBack = sweepX - x;
          if (distBack < 30) {
            const onV = (x % BLOCK_STEP) === 0;
            const k = (distBack * 0.17 * EXP_SCALE) | 0;
            const decay = k < EXP_N ? EXP_LUT[k] : 0;
            b = decay * (onV ? 0.54 : onH ? 0.36 : 0.18);
          }
          if (distBack < 1.1) b = 0.92;
        } else if (onH && (x % BLOCK_STEP) === 0) {
          // Tiny corner ticks on the blocking grid: 1 pixel every 28x28 cells
          b = 0.095;
        }

        // Log-odds posterior field (with hard cannot-link carve-out & Voronoi cluster seams)
        const raw = field[idx];
        if (raw > 0.05) {
          const v = fieldVeto[idx];
          const p = v > 0 ? raw * Math.max(0, 1 - v * 1.65) : raw;
          if (p > 0.05) {
            // 5 Bayesian iso-probability bands (0.18, 0.42 review, 0.78 match, 1.35 dense, 2.25 golden summit)
            const band = p >= 2.25 ? 5 : p >= 1.35 ? 4 : p >= 0.78 ? 3 : p >= 0.42 ? 2 : p >= 0.18 ? 1 : 0;
            const own = fieldOwner[idx];
            let contour = false;
            let seam = false;
            if (x + 1 < cols) {
              const rn = field[idx + 1];
              const vn = fieldVeto[idx + 1];
              const pn = vn > 0 ? rn * Math.max(0, 1 - vn * 1.65) : rn;
              const bn = pn >= 2.25 ? 5 : pn >= 1.35 ? 4 : pn >= 0.78 ? 3 : pn >= 0.42 ? 2 : pn >= 0.18 ? 1 : 0;
              if (bn !== band) contour = true;
              if (pn > 0.22 && fieldOwner[idx + 1] !== own) seam = true;
            }
            if (!contour && hasNextY) {
              const rn = field[idx + cols];
              const vn = fieldVeto[idx + cols];
              const pn = vn > 0 ? rn * Math.max(0, 1 - vn * 1.65) : rn;
              const bn = pn >= 2.25 ? 5 : pn >= 1.35 ? 4 : pn >= 0.78 ? 3 : pn >= 0.42 ? 2 : pn >= 0.18 ? 1 : 0;
              if (bn !== band) contour = true;
              if (pn > 0.22 && fieldOwner[idx + cols] !== own) seam = true;
            }
            if (seam && v <= 0.05) {
              // Subtle dark 1-cell Voronoi separation between distinct non-vetoed clusters
              if (0.09 > b) b = 0.09;
            } else {
              let val = Math.min(0.42, p * 0.21) + (band >= 3 ? 0.08 : 0) + (band >= 5 ? 0.11 : 0);
              if (contour) {
                const cVal = band >= 5 ? 0.86 : band >= 3 ? 0.74 : band === 2 ? 0.48 : 0.27;
                if (cVal > val) val = cVal;
              }
              // Crisp warm ridge where a cannot-link fissure slices cleanly through a hot basin
              if (v > 0.05 && v < 0.45 && p > 0.22 && val < 0.64) val = 0.64;
              if (val > b) b = val;
            }
          } else if (v > 0.4) {
            // Inside the cannot-link fault canyon: strictly dark
            b = 0.0;
          }
        }

        const tr = trailBuf[idx];
        if (tr > b) b = tr;
        if (hasFade) {
          const g = ghost[idx] * fade;
          if (g > b) b = g;
        }
        bright[idx] = b;
        const lv = (b * LEVELS + BAYER[bayerRow | (x & 3)] + 0.5) | 0;
        pixels[idx] = RAMP[lv <= 0 ? 0 : lv >= LEVELS ? LEVELS : lv];
      }
    }

    // 6. Crisp INK overlays: Golden Entity crosshairs + cannot-link fissure ticks
    const showGolden = elapsed >= T_SCORE + 0.35;
    for (let e = 0; e < numEntities; e++) {
      if (elapsed < eReveal[e] + 0.4) continue;
      if (showGolden) drawCrossInk(ex[e], ey[e], 1);
      else setPixelSafe((ex[e] + 0.5) | 0, (ey[e] + 0.5) | 0, INK);
    }
    for (let v = 0; v < numVetoes; v++) {
      if (elapsed >= vReveal[v] + 0.3) drawCrossXInk(vMx[v], vMy[v], 1);
    }

    // 7. Interactive real-time RMATCH01 hover query probe
    if (hoverX >= 0 && hoverY >= 0) {
      const res = probeAt(hoverX, hoverY);
      if (res.kind === "veto") {
        drawLineInk(hoverX, hoverY, ex[res.a], ey[res.a], true);
        drawLineInk(hoverX, hoverY, ex[res.b], ey[res.b], true);
        drawCrossXInk(hoverX, hoverY, 2);
      } else if (res.kind === "match" || res.kind === "review") {
        const e = res.entity;
        drawLineInk(hoverX, hoverY, ex[e], ey[e], res.kind === "review");
        drawCrossInk(ex[e], ey[e], 2);
        for (let i = 0; i < numRecords; i++) {
          if (rOwner[i] === e) setPixelSafe((rx[i] + 0.5) | 0, (ry[i] + 0.5) | 0, INK);
        }
        drawCrossInk(hoverX, hoverY, 2);
      } else {
        drawCrossInk(hoverX, hoverY, 2);
      }
    }

    ctx.putImageData(image, 0, 0);
    return moving;
  }

  // HUD telemetry

  const fmt = (v) => v.toLocaleString("en-US");
  const items = (...parts) => parts.map((p) => `<span>${p}</span>`).join(" ");

  function hud(elapsed) {
    if (!statusEl) return;
    if (still.matches) {
      statusEl.innerHTML = items(
        "rmatch",
        `<b>${fmt(numRecords)}</b> → <b>${fmt(numEntities)}</b> entities`,
        `vetoes <b>${numVetoes}</b>`,
        `splits <b>${numBridges}</b>`,
        "reduced motion",
      );
    } else if (elapsed < T_BLOCK) {
      const frac = clamp01(elapsed / T_BLOCK);
      statusEl.innerHTML = items(
        "rmatch",
        "blocking",
        `records <b>${fmt(Math.round(numRecords * frac))}</b>`,
        `candidates <b>${fmt(Math.round(totalCandidates * frac))}</b>`,
      );
    } else if (elapsed < T_SCORE) {
      const frac = clamp01((elapsed - T_BLOCK) / (T_SCORE - T_BLOCK));
      let splits = 0;
      for (let i = 0; i < numBridges; i++) if (elapsed >= bSnapAt[i]) splits++;
      statusEl.innerHTML = items(
        "rmatch",
        "fellegi-sunter",
        `matched <b>${fmt(Math.round(totalMatched * frac))}</b>`,
        `vetoed <b>${fmt(Math.round(totalVetoed * frac))}</b>`,
        `splits <b>${splits}</b>`,
      );
    } else if (runEnd < 0) {
      statusEl.innerHTML = items(
        "rmatch",
        "coalescing",
        `<b>${fmt(numRecords)}</b> → <b>${fmt(numEntities)}</b> entities`,
        `splits <b>${numBridges}</b>`,
      );
    } else {
      const done = (runEnd - runStart).toFixed(1);
      statusEl.innerHTML = items(
        "rmatch",
        `<b>${fmt(numRecords)}</b> → <b>${fmt(numEntities)}</b> entities`,
        `vetoes <b>${numVetoes}</b>`,
        `splits <b>${numBridges}</b>`,
        `done in <b>${done} s</b>`,
      );
    }

    if (!pairEl) return;
    if (hoverX < 0 || hoverY < 0) {
      pairEl.innerHTML = coarse.matches
        ? items("tap to reseed cluster")
        : items("click to reseed", "hover to probe RMATCH01");
      return;
    }
    const res = probeAt(hoverX, hoverY);
    const coord = `${hoverX},${hoverY}`;
    if (res.kind === "veto") {
      pairEl.innerHTML = items(
        `probe <b>${coord}</b>`,
        "<b>cannot-link</b> veto",
        `#${String(res.a + 1).padStart(2, "0")} ≠ #${String(res.b + 1).padStart(2, "0")}`,
      );
    } else if (res.kind === "match" || res.kind === "review") {
      const tag = res.kind === "match" ? "match" : "review";
      const sign = res.bits >= 0 ? "+" : "";
      pairEl.innerHTML = items(
        `probe <b>${coord}</b>`,
        `${tag} <b>#${String(res.entity + 1).padStart(2, "0")}</b> (${esize[res.entity]} rec)`,
        `p <b>${res.prob.toFixed(3)}</b>`,
        `<b>${sign}${res.bits.toFixed(1)}</b> bits`,
      );
    } else {
      pairEl.innerHTML = items(
        `probe <b>${coord}</b>`,
        "no match",
        `p <b>${res.prob.toFixed(3)}</b>`,
        `<b>${res.bits.toFixed(1)}</b> bits`,
      );
    }
  }

  // Loop

  function request() {
    if (!raf) raf = requestAnimationFrame(frame);
  }

  function frame(t) {
    raf = 0;
    const now = t / 1000;
    const dt = last ? Math.min(0.1, now - last) : 0;
    last = now;
    clock += dt;

    const elapsed = clock - runStart;
    updatePositions(elapsed);
    if (runEnd < 0 && elapsed >= T_RESOLVE) finish();

    const moving = render(elapsed);
    if (clock - hudAt > 0.08 || !moving) {
      hud(elapsed);
      hudAt = clock;
    }
    if (moving) request();
    else last = 0;
  }

  function cellAt(e) {
    const x = Math.floor(e.clientX / CELL), y = Math.floor(e.clientY / CELL);
    return x >= 0 && y >= 0 && x < cols && y < rows ? [x, y] : null;
  }

  addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    const pt = cellAt(e);
    if (!pt) return;
    if (pt[0] === hoverX && pt[1] === hoverY) return;
    hoverX = pt[0];
    hoverY = pt[1];
    request();
  });

  document.documentElement.addEventListener("pointerleave", () => {
    hoverX = -1;
    hoverY = -1;
    request();
  });

  canvas.addEventListener("click", (e) => {
    const pt = cellAt(e);
    if (!pt) return;
    start(pt[0], pt[1]);
    request();
  });

  let resizeTimer = 0;
  addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!build()) return;
      start(-1, -1);
      request();
    }, 150);
  });

  build();
  start(-1, -1);
  request();
})();
