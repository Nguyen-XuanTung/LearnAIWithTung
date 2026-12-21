/**
 * Math for the Xử lý ảnh simulations added after the pilot (xla-01, 02, 05, 06, 08 to 14).
 * Every function here is compared with numpy / scipy in tests/unit/xla-sims.test.ts,
 * using tests/fixtures/xla_reference.json from scripts/gen_xla_fixtures.py.
 */
import { applyWindow, gaussianKernel, mulberry32, type GrayImage } from './image';

const mapPixels = (img: GrayImage, fn: (v: number) => number): GrayImage => {
  const data = new Float64Array(img.data.length);
  for (let i = 0; i < data.length; i++) data[i] = fn(img.data[i]);
  return { width: img.width, height: img.height, data };
};

/* ---------- xla-01: sampling and quantization ---------- */

/** Linear quantizer, textbook (2.5)-(2.6): t_k = M(k-1)/L, r_k = Mk/L - M/(2L). */
export function quantizeValue(x: number, levels: number, m = 255): number {
  const k = Math.min(Math.floor((x * levels) / m) + 1, levels);
  return (m * k) / levels - m / (2 * levels);
}

export function quantizeImage(img: GrayImage, levels: number, m = 255): GrayImage {
  return mapPixels(img, (v) => Math.floor(quantizeValue(v, levels, m) + 0.5));
}

/** Keeps one sample every `step` pixels (top-left of each block) and repeats it over the block. */
export function sampleImage(img: GrayImage, step: number): GrayImage {
  const data = new Float64Array(img.data.length);
  for (let r = 0; r < img.height; r++) {
    const sr = r - (r % step);
    for (let c = 0; c < img.width; c++) data[r * img.width + c] = img.data[sr * img.width + (c - (c % step))];
  }
  return { width: img.width, height: img.height, data };
}

/** Lowest frequency that gives the same samples as cos(2 pi f x) sampled every `step`. */
export function aliasFrequency(f: number, step = 1): number {
  const fs = 1 / step;
  return Math.abs(f - fs * Math.round(f / fs));
}

/* ---------- xla-02: point operations (L = 256 levels, 0..255) ---------- */

export type PointOp =
  | { kind: 'negative' }
  | { kind: 'gamma'; gamma: number }
  | { kind: 'stretch'; r1: number; s1: number; r2: number; s2: number }
  | { kind: 'threshold'; t: number }
  | { kind: 'slice'; a: number; b: number; keep: boolean };

/** One level in, one value out, before rounding. Formulas (3.12), (3.13), (4.13), (4.14), (4.15) with L = 256. */
export function pointValue(f: number, op: PointOp): number {
  const L = 256;
  switch (op.kind) {
    case 'negative':
      return L - 1 - f;
    case 'gamma':
      return (L - 1) ** (1 - op.gamma) * f ** op.gamma;
    case 'stretch': {
      const { r1, s1, r2, s2 } = op;
      if (f <= r1) return r1 > 0 ? (s1 * f) / r1 : 0;
      if (f <= r2) return r2 > r1 ? ((f - r1) / (r2 - r1)) * (s2 - s1) + s1 : s2;
      return ((f - r2) / (L - r2)) * (L - s2) + s2;
    }
    case 'threshold':
      return f > op.t ? L - 1 : 0;
    case 'slice':
      return f > op.a && f < op.b ? L - 1 : op.keep ? f : 0;
  }
}

/** Rounds half up and clips to 0..255, as an 8-bit image would store it. */
export const toByte = (v: number) => Math.max(0, Math.min(255, Math.floor(v + 0.5)));

export function pointTable(op: PointOp): number[] {
  return Array.from({ length: 256 }, (_, f) => toByte(pointValue(f, op)));
}

export function applyTable(img: GrayImage, table: number[]): GrayImage {
  return mapPixels(img, (v) => table[v]);
}

/* ---------- xla-05: binary morphology (pixels outside the image count as 0) ---------- */

export interface BinaryImage {
  width: number;
  height: number;
  data: Uint8Array;
}

export type MorphOp = 'erode' | 'dilate' | 'open' | 'close' | 'open-close';

export const STRUCTURES: Record<'square3' | 'cross3' | 'diamond5', number[][]> = {
  square3: [
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
  ],
  // B1 in (4.16)
  cross3: [
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
  ],
  // B2 in (4.17)
  diamond5: [
    [0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0],
    [1, 1, 1, 1, 1],
    [0, 1, 1, 1, 0],
    [0, 0, 1, 0, 0],
  ],
};

function offsets(se: number[][]): [number, number][] {
  const cr = (se.length - 1) / 2;
  const cc = (se[0].length - 1) / 2;
  const out: [number, number][] = [];
  se.forEach((row, r) => row.forEach((v, c) => v && out.push([r - cr, c - cc])));
  return out;
}

/** Erosion (3.16) keeps z when the shifted element fits inside A; dilation (3.17) keeps z when it touches A. */
function erodeOrDilate(img: BinaryImage, se: number[][], erode: boolean): BinaryImage {
  const { width: w, height: h, data } = img;
  const offs = offsets(se);
  const out = new Uint8Array(w * h);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      let hit = erode;
      for (const [dr, dc] of offs) {
        // Dilation uses the reflected element, which matters only for asymmetric elements.
        const rr = erode ? r + dr : r - dr;
        const cc = erode ? c + dc : c - dc;
        const v = rr >= 0 && rr < h && cc >= 0 && cc < w ? data[rr * w + cc] : 0;
        if (erode && !v) {
          hit = false;
          break;
        }
        if (!erode && v) {
          hit = true;
          break;
        }
      }
      out[r * w + c] = hit ? 1 : 0;
    }
  }
  return { width: w, height: h, data: out };
}

export function morph(img: BinaryImage, se: number[][], op: MorphOp): BinaryImage {
  const e = (x: BinaryImage) => erodeOrDilate(x, se, true);
  const d = (x: BinaryImage) => erodeOrDilate(x, se, false);
  switch (op) {
    case 'erode':
      return e(img);
    case 'dilate':
      return d(img);
    case 'open':
      return d(e(img));
    case 'close':
      return e(d(img));
    case 'open-close':
      return e(d(d(e(img))));
  }
}

export function binaryFromMatrix(m: number[][]): BinaryImage {
  return { width: m[0].length, height: m.length, data: Uint8Array.from(m.flat().map((v) => (v ? 1 : 0))) };
}

export function binaryToMatrix(img: BinaryImage): number[][] {
  return Array.from({ length: img.height }, (_, r) => Array.from(img.data.slice(r * img.width, (r + 1) * img.width)));
}

export function thresholdBinary(img: GrayImage, t: number): BinaryImage {
  return { width: img.width, height: img.height, data: Uint8Array.from(img.data, (v) => (v > t ? 1 : 0)) };
}

/**
 * Counts 4-connected white regions, and holes: 4-connected black regions that do not touch the border.
 * Same connectivity as scipy.ndimage.label with its default structure.
 */
export function countRegions(img: BinaryImage): { objects: number; holes: number } {
  const { width: w, height: h, data } = img;
  const seen = new Uint8Array(w * h);
  let objects = 0;
  let holes = 0;
  const stack: number[] = [];
  for (let start = 0; start < w * h; start++) {
    if (seen[start]) continue;
    const value = data[start];
    let touchesBorder = false;
    seen[start] = 1;
    stack.push(start);
    while (stack.length) {
      const i = stack.pop() as number;
      const r = Math.floor(i / w);
      const c = i - r * w;
      if (r === 0 || c === 0 || r === h - 1 || c === w - 1) touchesBorder = true;
      const next = [r > 0 ? i - w : -1, r < h - 1 ? i + w : -1, c > 0 ? i - 1 : -1, c < w - 1 ? i + 1 : -1];
      for (const j of next) {
        if (j >= 0 && !seen[j] && data[j] === value) {
          seen[j] = 1;
          stack.push(j);
        }
      }
    }
    if (value) objects++;
    else if (!touchesBorder) holes++;
  }
  return { objects, holes };
}

/* ---------- xla-06, 08, 09: discrete Fourier transform ---------- */
// Convention of the textbook (A.10)-(A.11), (A.15)-(A.16) and numpy.fft:
// forward transform without scaling, inverse divided by M (or MN).

export interface Complex2D {
  width: number;
  height: number;
  re: Float64Array;
  im: Float64Array;
}

/** Direct DFT (A.10), O(M^2); fine for the short signals in the 1D simulation. */
export function dft1d(f: number[]): { re: number[]; im: number[] } {
  const m = f.length;
  const re: number[] = [];
  const im: number[] = [];
  for (let u = 0; u < m; u++) {
    let sr = 0;
    let si = 0;
    for (let x = 0; x < m; x++) {
      const a = (-2 * Math.PI * u * x) / m;
      sr += f[x] * Math.cos(a);
      si += f[x] * Math.sin(a);
    }
    re.push(sr);
    im.push(si);
  }
  return { re, im };
}

/** Inverse DFT (A.11) keeping only the frequencies u with keep[u] true; returns the real part. */
export function idft1dReal(re: number[], im: number[], keep: boolean[]): number[] {
  const m = re.length;
  return Array.from({ length: m }, (_, x) => {
    let s = 0;
    for (let u = 0; u < m; u++) {
      if (!keep[u]) continue;
      const a = (2 * Math.PI * u * x) / m;
      s += re[u] * Math.cos(a) - im[u] * Math.sin(a);
    }
    return s / m;
  });
}

/** In-place radix-2 FFT of one line; length must be a power of two. */
function fftLine(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

function fft2dInPlace(c: Complex2D, inverse: boolean): Complex2D {
  const { width: w, height: h, re, im } = c;
  const rr = new Float64Array(w);
  const ri = new Float64Array(w);
  for (let r = 0; r < h; r++) {
    rr.set(re.subarray(r * w, (r + 1) * w));
    ri.set(im.subarray(r * w, (r + 1) * w));
    fftLine(rr, ri, inverse);
    re.set(rr, r * w);
    im.set(ri, r * w);
  }
  const cr = new Float64Array(h);
  const ci = new Float64Array(h);
  for (let col = 0; col < w; col++) {
    for (let r = 0; r < h; r++) {
      cr[r] = re[r * w + col];
      ci[r] = im[r * w + col];
    }
    fftLine(cr, ci, inverse);
    for (let r = 0; r < h; r++) {
      re[r * w + col] = cr[r];
      im[r * w + col] = ci[r];
    }
  }
  if (inverse) {
    const s = 1 / (w * h);
    for (let i = 0; i < re.length; i++) {
      re[i] *= s;
      im[i] *= s;
    }
  }
  return c;
}

/** 2D DFT (A.15) of a grey image whose sides are powers of two. */
export function fft2(img: GrayImage): Complex2D {
  return fft2dInPlace({ width: img.width, height: img.height, re: Float64Array.from(img.data), im: new Float64Array(img.data.length) }, false);
}

/** Inverse 2D DFT (A.16); returns the real part as an image (imaginary parts are rounding noise). */
export function ifft2Real(spec: Complex2D): GrayImage {
  const c = fft2dInPlace({ width: spec.width, height: spec.height, re: Float64Array.from(spec.re), im: Float64Array.from(spec.im) }, true);
  return { width: c.width, height: c.height, data: c.re };
}

/** Multiplies a spectrum by a real transfer function H(u, v) given in uncentred coordinates. */
export function multiplySpectrum(spec: Complex2D, h: (u: number, v: number) => number): Complex2D {
  const re = new Float64Array(spec.re.length);
  const im = new Float64Array(spec.im.length);
  for (let u = 0; u < spec.height; u++) {
    for (let v = 0; v < spec.width; v++) {
      const i = u * spec.width + v;
      const k = h(u, v);
      re[i] = spec.re[i] * k;
      im[i] = spec.im[i] * k;
    }
  }
  return { width: spec.width, height: spec.height, re, im };
}

/** Distance from the zero frequency, measured on the centred spectrum (u and M - u are the same frequency). */
export function freqDistance(u: number, v: number, m: number, n: number): number {
  const du = Math.min(u, m - u);
  const dv = Math.min(v, n - v);
  return Math.hypot(du, dv);
}

/** log(1 + |F|) scaled to 0..255 and shifted so that F(0, 0) sits in the middle, for display. */
export function spectrumDisplay(spec: Complex2D): GrayImage {
  const { width: w, height: h } = spec;
  const out = new Float64Array(w * h);
  let max = 0;
  for (let i = 0; i < out.length; i++) {
    const v = Math.log1p(Math.hypot(spec.re[i], spec.im[i]));
    out[i] = v;
    if (v > max) max = v;
  }
  const shifted = new Float64Array(w * h);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      shifted[((r + h / 2) % h) * w + ((c + w / 2) % w)] = (out[r * w + c] / (max || 1)) * 255;
    }
  }
  return { width: w, height: h, data: shifted };
}

/* ---------- xla-08: frequency-domain filters ---------- */

export type FilterShape = 'ideal' | 'butterworth' | 'gaussian';
export type FilterBand = 'lowpass' | 'highpass' | 'bandreject';

export interface FreqFilter {
  band: FilterBand;
  shape: FilterShape;
  d0: number;
  /** Butterworth order. */
  n?: number;
  /** Band width for band reject filters. */
  w?: number;
}

/** Transfer function at distance d: (4.5), (4.10), (4.12); (6.31)-(6.34); (4.48)-(4.50). */
export function transfer(d: number, f: FreqFilter): number {
  const n = f.n ?? 2;
  if (f.band === 'bandreject') {
    const w = f.w ?? 6;
    if (f.shape === 'ideal') return d >= f.d0 - w / 2 && d <= f.d0 + w / 2 ? 0 : 1;
    const ratio = (d * w) / (d * d - f.d0 * f.d0);
    if (f.shape === 'butterworth') return d === f.d0 ? 0 : 1 / (1 + ratio ** (2 * n));
    return d === 0 ? 1 : 1 - Math.exp(-0.5 * ((d * d - f.d0 * f.d0) / (d * w)) ** 2);
  }
  let lp: number;
  if (f.shape === 'ideal') lp = d <= f.d0 ? 1 : 0;
  else if (f.shape === 'butterworth') lp = 1 / (1 + (d / f.d0) ** (2 * n));
  else lp = Math.exp(-(d * d) / (2 * f.d0 * f.d0));
  return f.band === 'lowpass' ? lp : 1 - lp;
}

export function filterSpectrum(spec: Complex2D, f: FreqFilter): Complex2D {
  return multiplySpectrum(spec, (u, v) => transfer(freqDistance(u, v, spec.height, spec.width), f));
}

/** Share of the power |F|^2 kept by the filter, in percent: (4.7)-(4.8) generalised to any H. */
export function keptEnergy(spec: Complex2D, f: FreqFilter): number {
  let total = 0;
  let kept = 0;
  for (let u = 0; u < spec.height; u++) {
    for (let v = 0; v < spec.width; v++) {
      const i = u * spec.width + v;
      const p = spec.re[i] ** 2 + spec.im[i] ** 2;
      const h = transfer(freqDistance(u, v, spec.height, spec.width), f);
      total += p;
      kept += p * h * h;
    }
  }
  return (100 * kept) / total;
}

export function periodicNoise(img: GrayImage, amp = 40, u0 = 36, v0 = 48): GrayImage {
  const data = new Float64Array(img.data.length);
  for (let x = 0; x < img.height; x++) {
    for (let y = 0; y < img.width; y++) {
      const i = x * img.width + y;
      data[i] = img.data[i] + amp * Math.cos((2 * Math.PI * (u0 * x + v0 * y)) / img.width);
    }
  }
  return { width: img.width, height: img.height, data };
}

/* ---------- xla-09: degradation and restoration ---------- */

/** Atmospheric turbulence model (4.66): H = exp(-k (u^2 + v^2)^(5/6)), distances from the centre. */
export function turbulenceH(d: number, k: number): number {
  return Math.exp(-k * (d * d) ** (5 / 6));
}

/** Zero-mean Gaussian noise from the same seeded generator as image.ts (no clipping). */
export function gaussianNoise(count: number, sigma: number, seed = 23): Float64Array {
  const rnd = mulberry32(seed);
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const u1 = Math.max(rnd(), 1e-12);
    const u2 = rnd();
    out[i] = sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
  return out;
}

/** g = h * f + noise, with H given as a real function of the distance to the centre. */
export function degradeImage(img: GrayImage, h: (d: number) => number, noise: Float64Array): GrayImage {
  const spec = fft2(img);
  const blurred = ifft2Real(multiplySpectrum(spec, (u, v) => h(freqDistance(u, v, img.height, img.width))));
  return { ...blurred, data: blurred.data.map((v, i) => v + noise[i]) };
}

/** Inverse filter (4.67) when k is null, otherwise Wiener with constant K (4.71); H real here, so H* = H. */
export function restoreImage(g: GrayImage, h: (d: number) => number, k: number | null): GrayImage {
  const spec = fft2(g);
  return ifft2Real(
    multiplySpectrum(spec, (u, v) => {
      const hv = h(freqDistance(u, v, g.height, g.width));
      return k === null ? 1 / hv : hv / (hv * hv + k);
    }),
  );
}

/* ---------- xla-10: colour models, values in [0, 1] ---------- */

export type Rgb = [number, number, number];

export const rgbToCmy = ([r, g, b]: Rgb): Rgb => [1 - r, 1 - g, 1 - b];

/** (5.2)-(5.4), H in degrees. Grey (R = G = B) has no hue: H = 0. Black has no saturation: S = 0. */
export function rgbToHsi([r, g, b]: Rgb): Rgb {
  const sum = r + g + b;
  const i = sum / 3;
  const s = sum === 0 ? 0 : 1 - (3 * Math.min(r, g, b)) / sum;
  const num = 0.5 * (r - g + (r - b));
  const den = Math.sqrt((r - g) ** 2 + (r - b) * (g - b));
  if (den === 0) return [0, s, i];
  const theta = (Math.acos(Math.max(-1, Math.min(1, num / den))) * 180) / Math.PI;
  return [b <= g ? theta : 360 - theta, s, i];
}

/** HSI back to RGB, sector by sector; each 120 degree sector rotates the roles of R, G and B. */
export function hsiToRgb([h, s, i]: Rgb): Rgb {
  const sector = (hh: number): Rgb => {
    const low = i * (1 - s);
    const high = i * (1 + (s * Math.cos((hh * Math.PI) / 180)) / Math.cos(((60 - hh) * Math.PI) / 180));
    return [low, high, 3 * i - (low + high)];
  };
  if (h < 120) {
    const [b, r, g] = sector(h);
    return [r, g, b];
  }
  if (h < 240) return sector(h - 120);
  const [g, b, r] = sector(h - 240);
  return [r, g, b];
}

const KR = 0.299;
const KB = 0.114;
const KG = 1 - KR - KB;

/** (5.15) with BT.601 weights, i.e. (5.17); Cb and Cr centred on 0, no offset. */
export function rgbToYcbcr([r, g, b]: Rgb): Rgb {
  const y = KR * r + KG * g + KB * b;
  return [y, (0.5 / (1 - KB)) * (b - y), (0.5 / (1 - KR)) * (r - y)];
}

/** (5.16); with BT.601 weights the G row is Y - 0.344 Cb - 0.714 Cr. */
export function ycbcrToRgb([y, cb, cr]: Rgb): Rgb {
  return [y + ((1 - KR) / 0.5) * cr, y - ((2 * KB * (1 - KB)) / KG) * cb - ((2 * KR * (1 - KR)) / KG) * cr, y + ((1 - KB) / 0.5) * cb];
}

/* ---------- xla-11: edge detection ---------- */

export type EdgeOp = 'roberts' | 'prewitt' | 'sobel' | 'laplace4' | 'laplace8';

/**
 * Windows as printed in the textbook: Gx changes along a row (left to right), Gy down a column.
 * Roberts (6.11)-(6.12) is padded to 3 x 3 so that its top-left cell sits on the pixel itself.
 */
export const EDGE_KERNELS: Record<EdgeOp, number[][][]> = {
  roberts: [
    [[0, 0, 0], [0, -1, 0], [0, 0, 1]],
    [[0, 0, 0], [0, 0, -1], [0, 1, 0]],
  ],
  prewitt: [
    [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
  ],
  sobel: [
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
  ],
  laplace4: [[[0, -1, 0], [-1, 4, -1], [0, -1, 0]]],
  laplace8: [[[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]],
};

/** Edge strength with the border repeated: sqrt(Gx^2 + Gy^2) as in (6.7), or |Laplace| for (6.28) and (6.30). */
export function edgeStrength(img: GrayImage, op: EdgeOp): GrayImage {
  const [kx, ky] = EDGE_KERNELS[op];
  const gx = applyWindow(img, kx, 'replicate').data;
  if (!ky) return mapPixels({ ...img, data: gx }, Math.abs);
  const gy = applyWindow(img, ky, 'replicate').data;
  return { width: img.width, height: img.height, data: gx.map((v, i) => Math.hypot(v, gy[i])) };
}

/** Binary edge map: points whose strength reaches `fraction` of the largest strength in the image. */
export function edgeMap(strength: GrayImage, fraction: number): BinaryImage {
  let max = 0;
  for (const v of strength.data) if (v > max) max = v;
  const t = fraction * max;
  return { width: strength.width, height: strength.height, data: Uint8Array.from(strength.data, (v) => (max > 0 && v >= t ? 1 : 0)) };
}

export interface CannyResult {
  /** Sobel magnitude of the smoothed image (step 2). */
  magnitude: GrayImage;
  /** Magnitude kept only where it is a maximum along the gradient direction (step 3), zero elsewhere. */
  thin: GrayImage;
  strong: number;
  edges: BinaryImage;
}

/**
 * Canny as described on tr.186-187: 5 x 5 Gaussian, Sobel gradient, non-maximum suppression in four
 * directions, double threshold, then weak points kept when they are 8-connected to a strong point.
 */
export function canny(img: GrayImage, low: number, high: number, sigma = 1.4): CannyResult {
  const { width: w, height: h } = img;
  const smooth = applyWindow(img, gaussianKernel(5, sigma), 'replicate');
  const gx = applyWindow(smooth, EDGE_KERNELS.sobel[0], 'replicate').data;
  const gy = applyWindow(smooth, EDGE_KERNELS.sobel[1], 'replicate').data;
  const mag = gx.map((v, i) => Math.hypot(v, gy[i]));
  const steps = [
    [0, 1],
    [1, 1],
    [1, 0],
    [1, -1],
  ];
  const thin = new Float64Array(w * h);
  for (let r = 1; r < h - 1; r++) {
    for (let c = 1; c < w - 1; c++) {
      const i = r * w + c;
      const angle = ((((Math.atan2(gy[i], gx[i]) * 180) / Math.PI) % 180) + 180) % 180;
      const [dr, dc] = steps[Math.round(angle / 45) % 4];
      const m = mag[i];
      if (m >= mag[(r + dr) * w + c + dc] && m >= mag[(r - dr) * w + c - dc]) thin[i] = m;
    }
  }
  const edges = new Uint8Array(w * h);
  const stack: number[] = [];
  let strong = 0;
  for (let i = 0; i < thin.length; i++) {
    if (thin[i] >= high) {
      strong++;
      edges[i] = 1;
      stack.push(i);
    }
  }
  while (stack.length) {
    const i = stack.pop() as number;
    const r = Math.floor(i / w);
    const c = i % w;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        const rr = r + dr;
        const cc = c + dc;
        if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
        const j = rr * w + cc;
        if (!edges[j] && thin[j] >= low) {
          edges[j] = 1;
          stack.push(j);
        }
      }
    }
  }
  return { magnitude: { width: w, height: h, data: mag }, thin: { width: w, height: h, data: thin }, strong, edges: { width: w, height: h, data: edges } };
}

/* ---------- xla-12: segmentation by threshold ---------- */

/**
 * Within-group variance (6.35)-(6.42) for every threshold A: the dark group is 0..A, the bright
 * group A+1..L-1. NaN where a group is empty. (6.39) is summed over 0..A, see the lesson.
 */
export function withinVariance(hist: number[]): number[] {
  const n = hist.reduce((s, v) => s + v, 0);
  const p = hist.map((v) => v / n);
  const out = new Array<number>(hist.length).fill(Number.NaN);
  for (let a = 0; a < hist.length - 1; a++) {
    let po = 0;
    let so = 0;
    for (let i = 0; i <= a; i++) {
      po += p[i];
      so += i * p[i];
    }
    let pb = 0;
    let sb = 0;
    for (let i = a + 1; i < hist.length; i++) {
      pb += p[i];
      sb += i * p[i];
    }
    if (po === 0 || pb === 0) continue;
    const mo = so / po;
    const mb = sb / pb;
    let vo = 0;
    let vb = 0;
    for (let i = 0; i <= a; i++) vo += (i - mo) ** 2 * p[i];
    for (let i = a + 1; i < hist.length; i++) vb += (i - mb) ** 2 * p[i];
    out[a] = vo + vb;
  }
  return out;
}

/** The first A where the within-group variance is smallest. */
export function bestThreshold(hist: number[]): number {
  const w = withinVariance(hist);
  let best = -1;
  for (let a = 0; a < w.length; a++) if (!Number.isNaN(w[a]) && (best < 0 || w[a] < w[best])) best = a;
  return best;
}

/** Test image of xla-12: a disk of level 160 and radius 70 on a background of 90, plus noise, as bytes. */
export function diskImage(sigma: number, size = 256): { img: GrayImage; truth: BinaryImage } {
  const noise = gaussianNoise(size * size, sigma);
  const data = new Float64Array(size * size);
  const truth = new Uint8Array(size * size);
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const i = r * size + c;
      truth[i] = (r - 128) ** 2 + (c - 128) ** 2 <= 70 * 70 ? 1 : 0;
      data[i] = toByte((truth[i] ? 160 : 90) + noise[i]);
    }
  }
  return { img: { width: size, height: size, data }, truth: { width: size, height: size, data: truth } };
}

/** 5 x 5 mean with the border repeated, rounded back to bytes. */
export function smoothMean5(img: GrayImage): GrayImage {
  const k = Array.from({ length: 5 }, () => new Array<number>(5).fill(1 / 25));
  return mapPixels(applyWindow(img, k, 'replicate'), toByte);
}

/* ---------- xla-45 and xla-46: entropy, Huffman and arithmetic coding ---------- */

export interface SymbolCount {
  symbol: string;
  count: number;
}

/** Symbols with their counts, in order of first appearance. */
export function countSymbols(text: string): SymbolCount[] {
  const map = new Map<string, number>();
  for (const ch of text) map.set(ch, (map.get(ch) ?? 0) + 1);
  return [...map].map(([symbol, count]) => ({ symbol, count }));
}

/** Entropy (7.6) in bits of a list of counts or probabilities. */
export function entropyBits(weights: number[]): number {
  const total = weights.reduce((s, v) => s + v, 0);
  return weights.reduce((h, w) => (w > 0 ? h - (w / total) * Math.log2(w / total) : h), 0);
}

/**
 * Huffman code. Symbols are listed by decreasing count (ties keep their order); the two smallest
 * nodes are merged until one is left. The node taken first gets bit 1, the second bit 0; between
 * equal weights the node later in the list is taken first. Same rule as examples/image-processing/xla-45.py.
 */
export function huffmanCodes(items: SymbolCount[]): Map<string, string> {
  const order = [...items].sort((a, b) => b.count - a.count);
  const codes = new Map(order.map((it) => [it.symbol, '']));
  if (order.length === 1) return new Map([[order[0].symbol, '0']]);
  let nodes = order.map((it, i) => ({ w: it.count, id: i, symbols: [it.symbol] }));
  let nextId = nodes.length;
  while (nodes.length > 1) {
    nodes.sort((a, b) => a.w - b.w || b.id - a.id);
    const [first, second] = nodes;
    for (const s of first.symbols) codes.set(s, `1${codes.get(s)}`);
    for (const s of second.symbols) codes.set(s, `0${codes.get(s)}`);
    nodes = [...nodes.slice(2), { w: first.w + second.w, id: nextId++, symbols: [...first.symbols, ...second.symbols] }];
  }
  return codes;
}

export interface ArithmeticStep {
  symbol: string;
  low: number;
  high: number;
}

/**
 * Arithmetic coding with P(s) = count / n, symbols laid out on [0, 1) in sorted order (tr.212-213).
 * Computed exactly: low and high are integers over n^k, so long strings lose no precision.
 */
export function arithmeticCode(text: string, items: SymbolCount[]): { steps: ArithmeticStep[]; bits: string; lowExact: [bigint, bigint]; highExact: [bigint, bigint] } {
  const sorted = [...items].sort((a, b) => (a.symbol < b.symbol ? -1 : a.symbol > b.symbol ? 1 : 0));
  const n = BigInt(items.reduce((s, it) => s + it.count, 0));
  const start = new Map<string, bigint>();
  let acc = 0n;
  for (const it of sorted) {
    start.set(it.symbol, acc);
    acc += BigInt(it.count);
  }
  const countOf = new Map(items.map((it) => [it.symbol, BigInt(it.count)]));
  let low = 0n;
  let width = 1n;
  let den = 1n;
  const steps: ArithmeticStep[] = [];
  for (const ch of text) {
    low = low * n + width * (start.get(ch) as bigint);
    width = width * (countOf.get(ch) as bigint);
    den *= n;
    steps.push({ symbol: ch, low: Number(low) / Number(den), high: Number(low + width) / Number(den) });
  }
  // Shortest k bits such that [m / 2^k, (m + 1) / 2^k) lies inside [low, low + width) / den.
  let bits = '';
  for (let k = 1; k < 4096; k++) {
    const scale = 1n << BigInt(k);
    const m = (low * scale + den - 1n) / den;
    if ((m + 1n) * den <= (low + width) * scale) {
      bits = m.toString(2).padStart(k, '0');
      break;
    }
  }
  return { steps, bits, lowExact: [low, den], highExact: [low + width, den] };
}

/* ---------- xla-14: DCT and JPEG quantization ---------- */

/** (A.52): A[i][j] = C_i cos((2j + 1) i pi / 2n). */
export function dctMatrix(n: number): number[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === 0 ? Math.sqrt(1 / n) : Math.sqrt(2 / n)) * Math.cos(((2 * j + 1) * i * Math.PI) / (2 * n))),
  );
}

const matMul = (a: number[][], b: number[][]) => a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
const transpose = (a: number[][]) => a[0].map((_, j) => a.map((row) => row[j]));

/** Luminance quantization table (7.15). */
export const Q_LUMA = [
  [16, 11, 10, 16, 24, 40, 51, 61],
  [12, 12, 14, 19, 26, 58, 60, 55],
  [14, 13, 16, 24, 40, 57, 69, 56],
  [14, 17, 22, 29, 51, 87, 80, 62],
  [18, 22, 37, 56, 68, 109, 103, 77],
  [24, 35, 55, 64, 81, 104, 113, 92],
  [49, 64, 78, 87, 103, 121, 120, 101],
  [72, 92, 95, 98, 112, 100, 103, 99],
];

/** Rounds halves away from zero, with a small tolerance so that exact halves survive floating error. */
export const roundHalfAway = (x: number) => Math.sign(x) * Math.floor(Math.abs(x) + 0.5 + 1e-9);

/** Zig-zag order of Hình 7.10 as [row, col] pairs. */
export function zigzagOrder(n: number): [number, number][] {
  const out: [number, number][] = [];
  for (let d = 0; d < 2 * n - 1; d++) {
    const cells: [number, number][] = [];
    for (let i = 0; i < n; i++) if (d - i >= 0 && d - i < n) cells.push([i, d - i]);
    out.push(...(d % 2 ? cells : cells.reverse()));
  }
  return out;
}

const A8 = dctMatrix(8);
const A8T = transpose(A8);

export interface JpegBlock {
  /** DCT coefficients (A.50) of the block minus 128. */
  F: number[][];
  /** Quantized coefficients (7.17). */
  Fq: number[][];
  /** Dequantized (7.18), inverse DCT (A.51), plus 128, rounded and clipped to 0..255. */
  rec: number[][];
}

export function jpegBlock(block: number[][], qs: number): JpegBlock {
  const F = matMul(matMul(A8, block.map((r) => r.map((v) => v - 128))), A8T);
  const Fq = F.map((r, u) => r.map((v, w) => roundHalfAway(v / (Q_LUMA[u][w] * qs))));
  const back = matMul(matMul(A8T, Fq.map((r, u) => r.map((v, w) => v * Q_LUMA[u][w] * qs))), A8);
  return { F, Fq, rec: back.map((r) => r.map((v) => toByte(v + 128))) };
}

export function blockAt(img: GrayImage, row: number, col: number): number[][] {
  return Array.from({ length: 8 }, (_, r) => Array.from(img.data.slice((row + r) * img.width + col, (row + r) * img.width + col + 8)));
}

/** Every 8 x 8 block through jpegBlock; the image sides must be multiples of 8. */
export function jpegImage(img: GrayImage, qs: number): { rec: GrayImage; zeroFraction: number } {
  const data = new Float64Array(img.data.length);
  let zeros = 0;
  for (let r = 0; r < img.height; r += 8) {
    for (let c = 0; c < img.width; c += 8) {
      const out = jpegBlock(blockAt(img, r, c), qs);
      for (let i = 0; i < 8; i++) {
        for (let j = 0; j < 8; j++) {
          data[(r + i) * img.width + c + j] = out.rec[i][j];
          if (out.Fq[i][j] === 0) zeros++;
        }
      }
    }
  }
  return { rec: { width: img.width, height: img.height, data }, zeroFraction: zeros / img.data.length };
}
