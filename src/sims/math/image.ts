/**
 * Pure grayscale image operations used by the Image Processing lessons.
 * Every function here is checked against numpy/scipy in tests/unit/pilot-sims.test.ts.
 * Conventions follow the textbook (Lê Thanh Hà, tr. 61-62): the window is applied by
 * correlation g(x,y) = sum w(s,t) f(x+s, y+t); convolution flips the window first.
 */

export type BorderMode = 'replicate' | 'zero' | 'valid';

export interface GrayImage {
  width: number;
  height: number;
  /** Row-major intensities, usually 0..255. */
  data: Float64Array;
}

export function fromMatrix(m: number[][]): GrayImage {
  const height = m.length;
  const width = m[0]?.length ?? 0;
  const data = new Float64Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) data[y * width + x] = m[y][x];
  return { width, height, data };
}

export function toMatrix(img: GrayImage): number[][] {
  const out: number[][] = [];
  for (let y = 0; y < img.height; y++) {
    out.push(Array.from(img.data.subarray(y * img.width, (y + 1) * img.width)));
  }
  return out;
}

/** Value at (row, col) with the chosen border rule; null when outside in 'valid' mode. */
export function pixelAt(img: GrayImage, row: number, col: number, border: BorderMode): number | null {
  if (row >= 0 && row < img.height && col >= 0 && col < img.width) return img.data[row * img.width + col];
  if (border === 'zero') return 0;
  if (border === 'valid') return null;
  const r = Math.min(img.height - 1, Math.max(0, row));
  const c = Math.min(img.width - 1, Math.max(0, col));
  return img.data[r * img.width + c];
}

/** The k x k neighbourhood around (row, col), as the learner would copy it onto paper. */
export function neighbourhood(
  img: GrayImage,
  row: number,
  col: number,
  size: number,
  border: BorderMode,
): (number | null)[][] {
  const a = Math.floor(size / 2);
  const out: (number | null)[][] = [];
  for (let s = -a; s <= a; s++) {
    const line: (number | null)[] = [];
    for (let t = -a; t <= a; t++) line.push(pixelAt(img, row + s, col + t, border));
    out.push(line);
  }
  return out;
}

export function flipKernel(kernel: number[][]): number[][] {
  return kernel.map((r) => [...r].reverse()).reverse();
}

/**
 * Apply a linear window. In 'valid' mode border pixels that lack neighbours become NaN
 * (the textbook's "không tính ở biên" option).
 */
export function applyWindow(
  img: GrayImage,
  kernel: number[][],
  border: BorderMode,
  convolve = false,
): GrayImage {
  const k = convolve ? flipKernel(kernel) : kernel;
  const kh = k.length;
  const kw = k[0].length;
  const a = Math.floor(kh / 2);
  const b = Math.floor(kw / 2);
  const out = new Float64Array(img.width * img.height);
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) {
      let sum = 0;
      let ok = true;
      for (let s = -a; s <= a && ok; s++) {
        for (let t = -b; t <= b; t++) {
          const v = pixelAt(img, y + s, x + t, border);
          if (v === null) {
            ok = false;
            break;
          }
          sum += k[s + a][t + b] * v;
        }
      }
      out[y * img.width + x] = ok ? sum : Number.NaN;
    }
  }
  return { width: img.width, height: img.height, data: out };
}

export function gaussianKernel(size: number, sigma: number): number[][] {
  const a = Math.floor(size / 2);
  const k: number[][] = [];
  let total = 0;
  for (let s = -a; s <= a; s++) {
    const row: number[] = [];
    for (let t = -a; t <= a; t++) {
      const v = Math.exp(-(s * s + t * t) / (2 * sigma * sigma));
      row.push(v);
      total += v;
    }
    k.push(row);
  }
  return k.map((r) => r.map((v) => v / total));
}

/* ---------- Histogram ---------- */

export function histogram(values: ArrayLike<number>, levels: number): number[] {
  const counts = new Array<number>(levels).fill(0);
  for (let i = 0; i < values.length; i++) {
    const v = Math.min(levels - 1, Math.max(0, Math.round(values[i])));
    counts[v] += 1;
  }
  return counts;
}

export function cumulative(counts: number[]): number[] {
  const total = counts.reduce((s, c) => s + c, 0) || 1;
  const out: number[] = [];
  let acc = 0;
  for (const c of counts) {
    acc += c;
    out.push(acc / total);
  }
  return out;
}

/** Round half up, the rule used when computing by hand. */
export function roundHalfUp(x: number): number {
  return Math.floor(x + 0.5 + 1e-12);
}

/**
 * Histogram equalisation map r_k -> s_k.
 * 'L-1': s_k = round((L-1) * T(r_k)) keeps outputs inside [0, L-1] (common in textbooks).
 * 'L'  : s_k = round(L * T(r_k)), as written in Hình 3.16 tr. 79; can produce L.
 */
export function equalizationMap(counts: number[], scale: 'L-1' | 'L'): number[] {
  const L = counts.length;
  const factor = scale === 'L' ? L : L - 1;
  return cumulative(counts).map((c) => roundHalfUp(c * factor));
}

export function mapLevels(img: GrayImage, map: number[]): GrayImage {
  const out = new Float64Array(img.data.length);
  for (let i = 0; i < out.length; i++) out[i] = map[Math.min(map.length - 1, Math.max(0, Math.round(img.data[i])))];
  return { width: img.width, height: img.height, data: out };
}

/* ---------- Noise (seeded, so the lesson shows the same picture every time) ---------- */

export function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function addSaltPepper(img: GrayImage, pSalt: number, pPepper: number, seed = 7): GrayImage {
  const rnd = mulberry32(seed);
  const out = Float64Array.from(img.data);
  for (let i = 0; i < out.length; i++) {
    const u = rnd();
    if (u < pPepper) out[i] = 0;
    else if (u < pPepper + pSalt) out[i] = 255;
  }
  return { width: img.width, height: img.height, data: out };
}

export function addGaussianNoise(img: GrayImage, sigma: number, seed = 11): GrayImage {
  const rnd = mulberry32(seed);
  const out = new Float64Array(img.data.length);
  for (let i = 0; i < out.length; i++) {
    // Box-Muller
    const u1 = Math.max(rnd(), 1e-12);
    const u2 = rnd();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    out[i] = Math.min(255, Math.max(0, img.data[i] + sigma * z));
  }
  return { width: img.width, height: img.height, data: out };
}

/* ---------- Restoration filters (tr. 124-129), replicate border ---------- */

export type OrderFilter =
  | 'arithmetic'
  | 'geometric'
  | 'harmonic'
  | 'contraharmonic'
  | 'median'
  | 'max'
  | 'min'
  | 'midpoint'
  | 'alpha';

export interface FilterOptions {
  /** Order Q of the contraharmonic filter (4.42). */
  q?: number;
  /** Number of values d removed by the alpha-trimmed mean (d/2 at each end). */
  d?: number;
}

/** Reduce one window of values to a single output, exactly as written on paper. */
export function reduceWindow(values: number[], kind: OrderFilter, opts: FilterOptions = {}): number {
  const n = values.length;
  switch (kind) {
    case 'arithmetic':
      return values.reduce((s, v) => s + v, 0) / n;
    case 'geometric': {
      // A single 0 makes the product 0.
      if (values.some((v) => v <= 0)) return 0;
      return Math.exp(values.reduce((s, v) => s + Math.log(v), 0) / n);
    }
    case 'harmonic': {
      // 1/0 diverges, the limit of the formula is 0.
      if (values.some((v) => v <= 0)) return 0;
      return n / values.reduce((s, v) => s + 1 / v, 0);
    }
    case 'contraharmonic': {
      const q = opts.q ?? 1.5;
      // With Q < 0 any zero pixel drives the denominator to infinity, so the output tends to 0.
      if (q < 0 && values.some((v) => v <= 0)) return 0;
      let num = 0;
      let den = 0;
      for (const v of values) {
        num += Math.pow(v, q + 1);
        den += Math.pow(v, q);
      }
      return den === 0 ? 0 : num / den;
    }
    case 'median': {
      const s = [...values].sort((a, b) => a - b);
      return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
    }
    case 'max':
      return Math.max(...values);
    case 'min':
      return Math.min(...values);
    case 'midpoint':
      return (Math.max(...values) + Math.min(...values)) / 2;
    case 'alpha': {
      const d = Math.max(0, Math.min(n - 1, opts.d ?? 2));
      const half = Math.floor(d / 2);
      const s = [...values].sort((a, b) => a - b).slice(half, n - (d - half));
      return s.reduce((acc, v) => acc + v, 0) / s.length;
    }
    default:
      return Number.NaN;
  }
}

export function applyOrderFilter(img: GrayImage, size: number, kind: OrderFilter, opts: FilterOptions = {}): GrayImage {
  const a = Math.floor(size / 2);
  const out = new Float64Array(img.data.length);
  const buf: number[] = new Array(size * size);
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) {
      let i = 0;
      for (let s = -a; s <= a; s++) {
        const r = Math.min(img.height - 1, Math.max(0, y + s));
        for (let t = -a; t <= a; t++) {
          const c = Math.min(img.width - 1, Math.max(0, x + t));
          buf[i++] = img.data[r * img.width + c];
        }
      }
      out[y * img.width + x] = reduceWindow(buf, kind, opts);
    }
  }
  return { width: img.width, height: img.height, data: out };
}

export function mse(a: GrayImage, b: GrayImage): number {
  let s = 0;
  for (let i = 0; i < a.data.length; i++) {
    const d = a.data[i] - b.data[i];
    s += d * d;
  }
  return s / a.data.length;
}

/** Root mean square error, formula (7.9) tr.209. */
export function rmse(a: GrayImage, b: GrayImage): number {
  return Math.sqrt(mse(a, b));
}

export function psnr(a: GrayImage, b: GrayImage): number {
  const m = mse(a, b);
  return m === 0 ? Number.POSITIVE_INFINITY : 10 * Math.log10((255 * 255) / m);
}

/** Black background with white vertical bars, as described in BT 4.1 (tr. 148). */
export function stripesImage(size = 256, barWidth = 7, gap = 15, barHeight = 160, bars = 8): GrayImage {
  const data = new Float64Array(size * size);
  const total = bars * barWidth + (bars - 1) * gap;
  const x0 = Math.floor((size - total) / 2);
  const y0 = Math.floor((size - barHeight) / 2);
  for (let b = 0; b < bars; b++) {
    const left = x0 + b * (barWidth + gap);
    for (let y = y0; y < y0 + barHeight; y++) {
      for (let x = left; x < left + barWidth; x++) data[y * size + x] = 255;
    }
  }
  return { width: size, height: size, data };
}

/** Map arbitrary values into 0..255 for display: clip, or shift so that 0 becomes mid grey. */
export function toDisplay(img: GrayImage, mode: 'clip' | 'signed' | 'abs' = 'clip'): Uint8ClampedArray {
  const out = new Uint8ClampedArray(img.data.length);
  for (let i = 0; i < out.length; i++) {
    const v = img.data[i];
    if (Number.isNaN(v)) out[i] = 0;
    else if (mode === 'signed') out[i] = 128 + v / 2;
    else if (mode === 'abs') out[i] = Math.abs(v);
    else out[i] = v;
  }
  return out;
}
