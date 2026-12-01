// scanner.js v3 — pixel-isolated team-code reader + Tesseract for odds/layout + star reader + margin checksum
//
// Why v3: Tesseract was reading each crest + code + "vs" as one merged word and reading the
// star icons as letters ("kkk"). v3 finds the white code letters by pixels, crops ONLY those
// letters, reads them 3 ways and votes. The server then snaps to the real team list.
import { createWorker } from 'https://esm.sh/tesseract.js@5.1.1';

export const CFG = {
  MAX_W: 1000,
  BIN: 110,            // ink threshold for the page-level pass
  CROP_SCALE: 3,       // zoom used when re-reading odds
  ODDS_TOL: 0.012,     // allowed distance of a row's margin from the screenshot median
  CODE_WHITE: 215,     // min(r,g,b) above this = white code letter pixel
  // three reads per code; the most common answer wins
  CODE_VARIANTS: [
    { scale: 4, ink: 175, psm: '7' },
    { scale: 6, ink: 130, psm: '7' },
    { scale: 5, ink: 150, psm: '8' },
  ],
  STAR_DY: 2.07,       // star row centre = code centre + STAR_DY * capHeight
  STAR_HALF: 0.45,     // star band half-height (x capHeight)
  STAR_PITCH: 1.19,    // star slot width (x capHeight), fallback only
  AMBER_MIN_PX: 4,
  CHECK_TAB: true,
};

const LEAGUE_WORDS = {
  england: 'England',
  spain: 'Spain',
  germany: 'Germany',
  italy: 'Italy',
  france: 'France',
  champions: 'Champions',
};
const ODDS_RE = /^\d{1,2}[.,]\d{2}$/;
const PAGE_WHITELIST = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:+>-';
const CODE_WHITELIST = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
};
const freeCanvas = (c) => {
  if (c) {
    c.width = 0;
    c.height = 0;
  }
};

// ---------------------------------------------------------------- image loading
async function toImageSource(input) {
  if (!input) throw new Error('No screenshot image selected.');
  if (
    typeof input === 'object' &&
    !(input instanceof Blob) &&
    !(input instanceof HTMLCanvasElement) &&
    !(input instanceof HTMLImageElement) &&
    !(input instanceof ImageBitmap)
  ) {
    if (input.file) input = input.file;
    else if (input.blob) input = input.blob;
    else if (input.files && input.files[0]) input = input.files[0];
  }
  if (typeof input === 'string') {
    if (input.startsWith('data:')) {
      const res = await fetch(input);
      return await res.blob();
    }
    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error('Could not load screenshot image URL.'));
      img.src = input;
    });
    return img;
  }
  return input;
}

async function loadCanvas(file) {
  const source = await toImageSource(file);
  const bmp = await createImageBitmap(source);
  const s = Math.min(1, CFG.MAX_W / bmp.width);
  const c = document.createElement('canvas');
  c.width = Math.round(bmp.width * s);
  c.height = Math.round(bmp.height * s);
  c.getContext('2d', { willReadFrequently: true }).drawImage(bmp, 0, 0, c.width, c.height);
  if (bmp.close) bmp.close();
  return c;
}

// ---------------------------------------------------------------- page-level OCR (layout + odds only)
function inkify(img) {
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const v = Math.max(d[i], d[i + 1], d[i + 2]) > CFG.BIN ? 0 : 255;
    d[i] = d[i + 1] = d[i + 2] = v;
    d[i + 3] = 255;
  }
  return img;
}

function binarize(src) {
  const c = document.createElement('canvas');
  c.width = src.width;
  c.height = src.height;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.putImageData(inkify(src.getContext('2d').getImageData(0, 0, src.width, src.height)), 0, 0);
  return c;
}

function flattenWords(data) {
  if (Array.isArray(data.words) && data.words.length) return data.words;
  const out = [];
  for (const b of data.blocks || [])
    for (const p of b.paragraphs || [])
      for (const l of p.lines || [])
        for (const w of l.words || []) out.push(w);
  return out;
}

async function readPage(worker, canvas) {
  await worker.setParameters({
    tessedit_pageseg_mode: '11',
    tessedit_char_whitelist: PAGE_WHITELIST,
  });
  const { data } = await worker.recognize(canvas, {}, { blocks: true });
  return flattenWords(data)
    .map((k) => {
      const b = k.bbox || {};
      return { t: String(k.text || '').trim(), x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1 };
    })
    .filter((k) => k.t && Number.isFinite(k.x0) && Number.isFinite(k.y1))
    .map((k) => ({ ...k, cx: (k.x0 + k.x1) / 2, cy: (k.y0 + k.y1) / 2, h: k.y1 - k.y0, w: k.x1 - k.x0 }));
}

// zoomed re-read of odds boxes (only used for rows that fail the margin check)
async function readOddsCrops(worker, color, boxes) {
  await worker.setParameters({
    tessedit_pageseg_mode: '7',
    tessedit_char_whitelist: '0123456789.',
  });
  const S = CFG.CROP_SCALE,
    M = 12,
    pad = 4;
  const out = [];
  for (const b of boxes) {
    const x0 = Math.max(0, Math.floor(b.x0 - pad));
    const y0 = Math.max(0, Math.floor(b.y0 - pad));
    const x1 = Math.min(color.width, Math.ceil(b.x1 + pad));
    const y1 = Math.min(color.height, Math.ceil(b.y1 + pad));
    const w = x1 - x0,
      h = y1 - y0;
    if (w < 4 || h < 4) {
      out.push(null);
      continue;
    }
    const tmp = document.createElement('canvas');
    tmp.width = w * S;
    tmp.height = h * S;
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    tctx.imageSmoothingEnabled = false;
    tctx.drawImage(color, x0, y0, w, h, 0, 0, w * S, h * S);
    tctx.putImageData(inkify(tctx.getImageData(0, 0, tmp.width, tmp.height)), 0, 0);
    const c = document.createElement('canvas');
    c.width = tmp.width + M * 2;
    c.height = tmp.height + M * 2;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.drawImage(tmp, M, M);
    try {
      const { data } = await worker.recognize(c);
      out.push(String(data.text || '').replace(/\s+/g, '').trim());
    } catch (_) {
      out.push(null);
    }
    freeCanvas(tmp);
    freeCanvas(c);
  }
  return out;
}

function tabInfo(ctx, words, W, H) {
  const t = words
    .filter((k) => /^1X2$/i.test(k.t) && k.cy < H * 0.25)
    .sort((a, b) => a.x0 - b.x0)[0];
  if (!t) return { y: H * 0.12, selected: null };
  const x0 = Math.max(0, Math.floor(t.x0 - t.w * 0.6));
  const x1 = Math.min(W, Math.floor(t.x1 + t.w * 0.6));
  const y0 = Math.max(0, Math.floor(t.y1 + t.h * 0.4));
  const y1 = Math.min(H, Math.floor(t.y1 + t.h * 3));
  if (x1 - x0 < 4 || y1 - y0 < 2) return { y: t.cy, selected: null };
  const d = ctx.getImageData(x0, y0, x1 - x0, y1 - y0).data;
  let n = 0;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 1] > 130 && d[i] < 90 && d[i + 2] < 130 && d[i + 1] - d[i] > 70) n++;
  }
  return { y: t.cy, selected: n >= 40 };
}

// ---------------------------------------------------------------- pixel tools (pure, no canvas)
// img = ImageData-like { data: RGBA, width, height }

// Groups white-ish pixel columns inside a row band into clusters (crest, code, code, crest...)
function findClusters(img, y0, y1, xEnd, gap, white) {
  const { data, width, height } = img;
  y0 = Math.max(0, Math.floor(y0));
  y1 = Math.min(height, Math.floor(y1));
  const xe = Math.max(0, Math.min(width, Math.floor(xEnd)));
  const has = new Uint8Array(xe);
  const cy0 = new Int32Array(xe).fill(1e9);
  const cy1 = new Int32Array(xe).fill(-1);
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < xe; x++) {
      const i = (y * width + x) * 4;
      if (Math.min(data[i], data[i + 1], data[i + 2]) > white) {
        has[x] = 1;
        if (y < cy0[x]) cy0[x] = y;
        if (y > cy1[x]) cy1[x] = y;
      }
    }
  }
  const out = [];
  for (let x = 0; x < xe; x++) {
    if (!has[x]) continue;
    const last = out[out.length - 1];
    if (last && x - last.x1 <= gap) {
      last.x1 = x;
      last.y0 = Math.min(last.y0, cy0[x]);
      last.y1 = Math.max(last.y1, cy1[x]);
    } else out.push({ x0: x, x1: x, y0: cy0[x], y1: cy1[x] });
  }
  return out;
}

// Picks the home/away code letter clusters: code-sized, nearest to the "vs" on each side
function pickCodeClusters(clusters, oh, vsX0, vsX1) {
  const cand = clusters.filter((c) => {
    const h = c.y1 - c.y0 + 1,
      w = c.x1 - c.x0 + 1;
    return h >= 0.6 * oh && h <= 1.4 * oh && w >= 1.2 * oh;
  });
  if (vsX0 == null) {
    return { hc: cand[0] || null, ac: cand.length > 1 ? cand[cand.length - 1] : null };
  }
  const L = cand.filter((c) => c.x1 < vsX0);
  const R = cand.filter((c) => c.x0 > vsX1);
  return {
    hc: L.length ? L.reduce((a, b) => (b.x1 > a.x1 ? b : a)) : null,
    ac: R.length ? R.reduce((a, b) => (b.x0 < a.x0 ? b : a)) : null,
  };
}

// Crops one code cluster, zooms it (bilinear), makes black-on-white, adds a white margin
function renderCodeVariant(img, c, v) {
  const xa = Math.max(0, c.x0 - 3),
    xb = Math.min(img.width, c.x1 + 4),
    ya = Math.max(0, c.y0 - 3),
    yb = Math.min(img.height, c.y1 + 4);
  const sw = xb - xa,
    sh = yb - ya,
    S = v.scale,
    dw = sw * S,
    dh = sh * S,
    M = 16;
  const W2 = dw + 2 * M,
    H2 = dh + 2 * M;
  const bin = new Uint8Array(W2 * H2).fill(255);
  const d = img.data;
  const clampI = (n, hi) => (n < 0 ? 0 : n > hi ? hi : n);
  for (let dy = 0; dy < dh; dy++) {
    const sy = (dy + 0.5) / S - 0.5;
    const yi = Math.floor(sy),
      fy = sy - yi;
    const ya0 = clampI(yi, sh - 1),
      ya1 = clampI(yi + 1, sh - 1);
    for (let dx = 0; dx < dw; dx++) {
      const sx = (dx + 0.5) / S - 0.5;
      const xi = Math.floor(sx),
        fx = sx - xi;
      const xa0 = clampI(xi, sw - 1),
        xa1 = clampI(xi + 1, sw - 1);
      let mn = 1e9;
      for (let ch = 0; ch < 3; ch++) {
        const p00 = d[((ya + ya0) * img.width + xa + xa0) * 4 + ch];
        const p01 = d[((ya + ya0) * img.width + xa + xa1) * 4 + ch];
        const p10 = d[((ya + ya1) * img.width + xa + xa0) * 4 + ch];
        const p11 = d[((ya + ya1) * img.width + xa + xa1) * 4 + ch];
        const val = (p00 * (1 - fx) + p01 * fx) * (1 - fy) + (p10 * (1 - fx) + p11 * fx) * fy;
        if (val < mn) mn = val;
      }
      if (mn > v.ink) bin[(dy + M) * W2 + dx + M] = 0; // bright letter -> black ink
    }
  }
  return { w: W2, h: H2, bin };
}

function binToCanvas(r) {
  const c = document.createElement('canvas');
  c.width = r.w;
  c.height = r.h;
  const ctx = c.getContext('2d');
  const id = ctx.createImageData(r.w, r.h);
  for (let i = 0; i < r.bin.length; i++) {
    id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = r.bin[i];
    id.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  return c;
}

// Majority vote over the variant reads; returns ranked unique candidates
function voteCodes(reads) {
  const counts = new Map();
  reads.forEach((s, idx) => {
    const t = String(s || '').toUpperCase().replace(/[^A-Z]/g, '');
    if (!t) return;
    const cur = counts.get(t) || { n: 0, first: idx };
    cur.n++;
    counts.set(t, cur);
  });
  return [...counts.entries()]
    .sort((a, b) => b[1].n - a[1].n || a[1].first - b[1].first)
    .map(([t]) => t);
}

// Counts lit (amber) stars out of 5 in a rectangle
function starCountPx(img, x0, y0, x1, y1, capH) {
  const { data, width, height } = img;
  x0 = Math.max(0, Math.trunc(x0));
  y0 = Math.max(0, Math.trunc(y0));
  let w = Math.trunc(x1) - x0;
  let h = Math.trunc(y1) - y0;
  w = Math.min(w, width - x0);
  h = Math.min(h, height - y0);
  if (w < 10 || h < 4) return null;
  const amber = new Array(w).fill(0);
  const any = new Array(w).fill(0);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = ((y0 + y) * width + x0 + x) * 4;
      const r = data[i],
        g = data[i + 1],
        b = data[i + 2];
      const mx = Math.max(r, g, b),
        mn = Math.min(r, g, b);
      const isA = r > 170 && g > 100 && b < 110 && r - b > 90;
      const isG = !isA && mx - mn < 35 && mx > 70 && mx < 200;
      if (isA) {
        amber[x]++;
        any[x]++;
      } else if (isG) any[x]++;
    }
  }
  let lo = -1,
    hi = -1;
  for (let x = 0; x < w; x++) {
    if (any[x] >= 2) {
      if (lo < 0) lo = x;
      hi = x;
    }
  }
  if (lo < 0) return null;
  let span = hi - lo + 1;
  const pitch = capH * CFG.STAR_PITCH;
  if (span < pitch * 5 * 0.75) {
    const firstA = amber.findIndex((v) => v >= 1);
    if (firstA < 0) return 0;
    lo = firstA;
    span = pitch * 5;
  }
  const slot = span / 5;
  let n = 0;
  for (let i = 0; i < 5; i++) {
    const a = Math.max(0, Math.floor(lo + i * slot + slot * 0.2));
    const b = Math.min(w, Math.floor(lo + (i + 1) * slot - slot * 0.2));
    let sum = 0;
    for (let x = a; x < b; x++) sum += amber[x];
    if (sum >= CFG.AMBER_MIN_PX) n++;
  }
  return n;
}

// exported only so the logic can be unit-tested outside the browser
export const _px = { findClusters, pickCodeClusters, renderCodeVariant, voteCodes, starCountPx };

// ---------------------------------------------------------------- layout (rows come from the odds)
function parseLayout(words, color) {
  const W = color.width,
    H = color.height;
  const ctx = color.getContext('2d', { willReadFrequently: true });
  const tab = tabInfo(ctx, words, W, H);
  if (CFG.CHECK_TAB && tab.selected === false) {
    throw new Error(
      'Open the 1X2 market in the lobby and take the screenshot again. Other markets are not supported.'
    );
  }

  const odds = words
    .filter((k) => ODDS_RE.test(k.t) && k.cy > tab.y)
    .map((k) => ({ ...k, v: parseFloat(k.t.replace(',', '.')) }))
    .filter((k) => k.v > 1 && k.v < 100)
    .sort((a, b) => a.cy - b.cy);
  const tol = Math.max(6, median(odds.map((k) => k.h)) * 0.65);
  const clusters = [];
  for (const k of odds) {
    const c = clusters[clusters.length - 1];
    if (c && Math.abs(k.cy - c.cy) <= tol) {
      c.items.push(k);
      c.cy = c.items.reduce((s, i) => s + i.cy, 0) / c.items.length;
    } else clusters.push({ cy: k.cy, items: [k] });
  }
  const rows = clusters
    .filter((c) => c.items.length >= 3)
    .map((c) => ({ cy: c.cy, items: c.items.sort((a, b) => a.cx - b.cx).slice(-3) }));
  if (!rows.length) {
    throw new Error('Could not read any 1X2 odds. Use a sharper, uncropped screenshot of the 1X2 view.');
  }
  const diffs = [];
  for (let i = 1; i < rows.length; i++) diffs.push(rows[i].cy - rows[i - 1].cy);
  const rowH = diffs.length ? median(diffs) : W * 0.16;
  const oh = median(rows.flatMap((r) => r.items.map((k) => k.h)));

  // the "vs" word sits at the same x in every row: use the median position
  const vsWords = words.filter(
    (k) => k.t.toLowerCase() === 'vs' && k.w > 0.5 * oh && k.w < 2.2 * oh && k.cy > tab.y
  );
  const vsX0 = vsWords.length ? median(vsWords.map((k) => k.x0)) : null;
  const vsX1 = vsWords.length ? median(vsWords.map((k) => k.x1)) : null;

  const heads = words
    .filter((k) => k.x0 < W * 0.25 && k.cy > tab.y && LEAGUE_WORDS[k.t.toLowerCase()])
    .map((k) => ({ cy: k.cy, name: LEAGUE_WORDS[k.t.toLowerCase()] }))
    .sort((a, b) => a.cy - b.cy);

  const img = ctx.getImageData(0, 0, W, H);
  const out = [];
  const droppedRows = [];
  for (const row of rows) {
    const fx = row.items[0].x0;
    const found = findClusters(
      img,
      row.cy - rowH * 0.4,
      row.cy + rowH * 0.08,
      fx - 4,
      Math.floor(oh * 0.55),
      CFG.CODE_WHITE
    );
    const { hc, ac } = pickCodeClusters(found, oh, vsX0, vsX1);
    if (!hc || !ac) {
      droppedRows.push({ cy: Math.round(row.cy), odds: row.items.map((k) => k.v), clusters: found.length });
      continue;
    }
    let league = heads.length ? heads[0].name : null;
    for (const hd of heads) if (hd.cy < row.cy) league = hd.name;
    out.push({ league, hc, ac, fx, items: row.items });
  }
  if (!out.length) throw new Error('Found odds but could not read team codes. Try a clearer screenshot.');

  // stars need the letter height and the middle x
  const capH = median(out.flatMap((r) => [r.hc.y1 - r.hc.y0 + 1, r.ac.y1 - r.ac.y0 + 1]));
  const midX = vsX0 != null ? (vsX0 + vsX1) / 2 : median(out.map((r) => (r.hc.x1 + r.ac.x0) / 2));
  for (const r of out) {
    const cy = (r.hc.y0 + r.hc.y1) / 2 + CFG.STAR_DY * capH;
    const y0 = cy - CFG.STAR_HALF * capH;
    const y1 = cy + CFG.STAR_HALF * capH;
    r.hs = starCountPx(img, 0, y0, midX - 3, y1, capH);
    r.as = starCountPx(img, midX + 3, y0, r.fx - 4, y1, capH);
    r.starBoxes = [
      [0, y0, midX - 3, y1],
      [midX + 3, y0, r.fx - 4, y1],
    ];
  }
  return {
    market: tab.selected ? '1X2' : null,
    rows: out,
    rowsFound: rows.length,
    droppedRows,
    img,
    oh,
    capH,
    vs: [vsX0, vsX1],
  };
}

// ---------------------------------------------------------------- odds helpers
const oddsNum = (s) => {
  const t = String(s || '').replace(',', '.');
  if (!/^\d{1,2}\.\d{2}$/.test(t)) return null;
  const v = parseFloat(t);
  return v > 1 && v < 100 ? v : null;
};

function pickOdds(cands, M) {
  let best = null,
    bestDev = Infinity;
  for (const a of cands[0])
    for (const b of cands[1])
      for (const c of cands[2]) {
        const dev = M == null ? 0 : Math.abs(1 / a + 1 / b + 1 / c - M);
        if (dev < bestDev - 0.0005) {
          best = [a, b, c];
          bestDev = dev;
        }
      }
  return { odds: best, dev: bestDev };
}

// ---------------------------------------------------------------- main
export async function scanScreenshot(file, { onProgress, debug = false, log = true } = {}) {
  let color = null,
    ocr = null,
    worker = null;
  try {
    color = await loadCanvas(file);
    ocr = binarize(color);
    worker = await createWorker('eng', 1, {
      logger: (m) => {
        if (onProgress && m.status === 'recognizing text') onProgress(m.progress * 0.4);
      },
    });

    // pass 1: find rows, odds, league headings, the "vs" column
    const words = await readPage(worker, ocr);
    freeCanvas(ocr);
    ocr = null;
    const layout = parseLayout(words, color);
    const rows = layout.rows;
    if (onProgress) onProgress(0.45);

    // pass 2: read ONLY the white code letters, three ways each, then vote
    await worker.setParameters({ tessedit_char_whitelist: CODE_WHITELIST });
    const boxes = rows.flatMap((r) => [r.hc, r.ac]);
    const reads = boxes.map(() => []);
    for (let vi = 0; vi < CFG.CODE_VARIANTS.length; vi++) {
      const v = CFG.CODE_VARIANTS[vi];
      await worker.setParameters({
        tessedit_pageseg_mode: v.psm,
        tessedit_char_whitelist: CODE_WHITELIST,
      });
      for (let bi = 0; bi < boxes.length; bi++) {
        const cv = binToCanvas(renderCodeVariant(layout.img, boxes[bi], v));
        try {
          const { data } = await worker.recognize(cv);
          reads[bi].push(data.text);
        } catch (_) {
          reads[bi].push('');
        }
        freeCanvas(cv);
      }
      if (onProgress) onProgress(0.45 + 0.45 * ((vi + 1) / CFG.CODE_VARIANTS.length));
    }
    const ranked = reads.map(voteCodes);

    // odds checksum: every row shares nearly the same bookmaker margin
    const firstSums = rows.map((r) => r.items.reduce((s, k) => s + 1 / k.v, 0));
    const M = rows.length >= 3 ? median(firstSums) : null;
    const retryIdx = [];
    rows.forEach((r, i) => {
      if (M != null && Math.abs(firstSums[i] - M) > CFG.ODDS_TOL) retryIdx.push(i);
    });
    const retryReads = {};
    if (retryIdx.length) {
      const reread = await readOddsCrops(
        worker,
        color,
        retryIdx.flatMap((i) => rows[i].items)
      );
      retryIdx.forEach((i, n) => {
        retryReads[i] = [0, 1, 2].map((j) => oddsNum(reread[n * 3 + j]));
      });
    }
    if (onProgress) onProgress(0.97);

    const warnings = [];
    const matches = [];
    const rowLogs = [];
    const seen = new Set();

    rows.forEach((r, i) => {
      const hRank = ranked[2 * i];
      const aRank = ranked[2 * i + 1];
      const home = hRank[0] || '';
      const away = aRank[0] || '';

      const cands = r.items.map((k, j) => {
        const second = retryReads[i] ? retryReads[i][j] : null;
        return [...new Set([k.v, second].filter((v) => v !== null))];
      });
      const { odds, dev } = pickOdds(cands, M);
      const oddsOk = M == null ? true : dev <= CFG.ODDS_TOL;
      if (!oddsOk) warnings.push(`${home} vs ${away}: odds failed the margin check, row skipped`);

      const key = `${r.league}|${home}|${away}`;
      const skipped = !home || !away || home === away || seen.has(key);
      rowLogs.push({
        row: i + 1,
        league: r.league,
        home,
        away,
        homeAlts: hRank.slice(1, 3).join(',') || '-',
        awayAlts: aRank.slice(1, 3).join(',') || '-',
        stars: `${r.hs}/${r.as}`,
        odds: odds ? odds.join(' / ') : '-',
        dev: Number(dev.toFixed(4)),
        oddsOk,
        skipped,
      });
      if (skipped) return;
      seen.add(key);
      matches.push({
        league: r.league,
        home,
        away,
        home_cands: hRank.slice(0, 3),
        away_cands: aRank.slice(0, 3),
        home_stars: r.hs,
        away_stars: r.as,
        odds: { home: odds[0], draw: odds[1], away: odds[2] },
        odds_ok: oddsOk,
        over_under: null,
      });
    });

    if (log) {
      console.group('[VOP OCR Diagnostics v3]');
      console.log(
        'Canvas:', color.width, 'x', color.height,
        'Market:', layout.market,
        'oh:', layout.oh, 'capH:', layout.capH, 'vs x:', layout.vs
      );
      console.log('Median margin M:', M == null ? null : Number(M.toFixed(4)), 'Tol:', CFG.ODDS_TOL);
      console.table(rowLogs);
      if (layout.droppedRows.length) console.log('Dropped rows in parseLayout:', layout.droppedRows);
      if (warnings.length) console.log('Warnings:', warnings);
      console.groupEnd();
    }

    if (!matches.length) throw new Error('Could not read any fixtures. Try a clearer screenshot.');

    const res = {
      market: layout.market,
      matches,
      rows_found: layout.rowsFound,
      rows_ok: matches.length,
      warnings,
      diag: {
        width: color.width,
        height: color.height,
        medianMargin: M,
        rows: rowLogs,
        droppedRows: layout.droppedRows,
      },
    };

    if (debug) {
      const ctx = color.getContext('2d');
      ctx.lineWidth = 2;
      ctx.font = 'bold 16px sans-serif';
      rows.forEach((r, i) => {
        ctx.strokeStyle = '#00ff66';
        for (const c of [r.hc, r.ac]) ctx.strokeRect(c.x0 - 2, c.y0 - 2, c.x1 - c.x0 + 4, c.y1 - c.y0 + 4);
        ctx.strokeStyle = '#ff00ff';
        ctx.fillStyle = '#ff00ff';
        for (const [a, b, c, d] of r.starBoxes) ctx.strokeRect(a, b, c - a, d - b);
        ctx.fillText(`${r.hs}/${r.as}`, 4, r.starBoxes[0][1] - 2);
      });
      res.debugCanvas = color;
    }
    if (onProgress) onProgress(1);
    return res;
  } finally {
    if (worker) await worker.terminate();
    freeCanvas(ocr);
    if (!debug) freeCanvas(color);
  }
}

export async function sendToScanOdds(supabase, tier, scan) {
  const { data, error } = await supabase.functions.invoke('scan-odds', {
    body: { action: 'scan', tier, market: scan.market, matches: scan.matches },
  });
  if (error) {
    let msg = error.message || 'Scan failed.';
    try {
      const j = await error.context.json();
      if (j && j.error) msg = j.error;
    } catch (_) {
      /* keep default */
    }
    throw new Error(msg);
  }
  return data;
}

export async function scanAndRead(supabase, file, tier, opts) {
  const scan = await scanScreenshot(file, opts);
  return sendToScanOdds(supabase, tier, scan);
}

export function showDebug(canvas) {
  canvas.style.cssText =
    'position:fixed;inset:0;width:100%;height:100%;object-fit:contain;background:#000;z-index:99999';
  canvas.onclick = () => canvas.remove();
  document.body.appendChild(canvas);
}
