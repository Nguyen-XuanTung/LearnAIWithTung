/**
 * Pure functions behind the image lab (/lab). Every operation reuses the tested math of the sims
 * (src/sims/math/image.ts and xla.ts); this file only prepares images and wires the tools together.
 * Nothing here touches the network: images arrive as RGBA pixels already decoded in the browser.
 */
import {
  addGaussianNoise,
  addSaltPepper,
  applyOrderFilter,
  applyWindow,
  equalizationMap,
  gaussianKernel,
  histogram,
  mapLevels,
  rmse,
  type GrayImage,
} from '../../sims/math/image';
import {
  STRUCTURES,
  applyTable,
  bestThreshold,
  canny,
  countRegions,
  edgeStrength,
  jpegImage,
  morph,
  pointTable,
  quantizeImage,
  rgbToHsi,
  rgbToYcbcr,
  sampleImage,
  thresholdBinary,
  toByte,
  type BinaryImage,
  type EdgeOp,
  type MorphOp,
} from '../../sims/math/xla';

export const MAX_SIDE = 256;

export interface RgbImage {
  width: number;
  height: number;
  r: Float64Array;
  g: Float64Array;
  b: Float64Array;
}

/** A picture ready for the lab: its gray version always, its colour version when it has colour. */
export interface LabImage {
  gray: GrayImage;
  rgb: RgbImage | null;
}

/** (5.17): Y = 0,299 R + 0,587 G + 0,114 B, rounded to a byte. */
export function grayOf(r: number, g: number, b: number): number {
  return toByte(0.299 * r + 0.587 * g + 0.114 * b);
}

/**
 * Shrinks RGBA pixels by area averaging so the longer side is at most `maxSide`, then crops both
 * sides down to a multiple of 8 (the JPEG tool works on 8 x 8 blocks). Never enlarges.
 */
export function prepareImage(rgba: ArrayLike<number>, width: number, height: number, maxSide = MAX_SIDE): LabImage {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const sw = Math.max(8, Math.floor((width * scale) / 8) * 8);
  const sh = Math.max(8, Math.floor((height * scale) / 8) * 8);
  const fx = width / Math.max(1, Math.round(width * scale));
  const fy = height / Math.max(1, Math.round(height * scale));
  const n = sw * sh;
  const r = new Float64Array(n);
  const g = new Float64Array(n);
  const b = new Float64Array(n);
  let colour = false;
  for (let y = 0; y < sh; y++) {
    const y0 = Math.floor(y * fy);
    const y1 = Math.min(height, Math.max(y0 + 1, Math.floor((y + 1) * fy)));
    for (let x = 0; x < sw; x++) {
      const x0 = Math.floor(x * fx);
      const x1 = Math.min(width, Math.max(x0 + 1, Math.floor((x + 1) * fx)));
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let count = 0;
      for (let yy = y0; yy < y1; yy++) {
        for (let xx = x0; xx < x1; xx++) {
          const i = (yy * width + xx) * 4;
          sr += rgba[i];
          sg += rgba[i + 1];
          sb += rgba[i + 2];
          count++;
        }
      }
      const k = y * sw + x;
      r[k] = toByte(sr / count);
      g[k] = toByte(sg / count);
      b[k] = toByte(sb / count);
      if (r[k] !== g[k] || g[k] !== b[k]) colour = true;
    }
  }
  const gray = new Float64Array(n);
  for (let k = 0; k < n; k++) gray[k] = grayOf(r[k], g[k], b[k]);
  return {
    gray: { width: sw, height: sh, data: gray },
    rgb: colour ? { width: sw, height: sh, r, g, b } : null,
  };
}

const bytes = (img: GrayImage): GrayImage => ({ ...img, data: img.data.map(toByte) });
const binaryToGray = (img: BinaryImage): GrayImage => ({
  width: img.width,
  height: img.height,
  data: Float64Array.from(img.data, (v) => v * 255),
});

/** Shows a signed result around mid gray: 128 is zero. */
const signedView = (img: GrayImage): GrayImage => ({ ...img, data: img.data.map((v) => toByte(128 + v)) });

/** Stretches 0..max to 0..255 so a magnitude can be seen; the numbers in the notes stay unscaled. */
function magnitudeView(img: GrayImage): GrayImage {
  let max = 0;
  for (const v of img.data) if (v > max) max = v;
  return { ...img, data: img.data.map((v) => (max > 0 ? toByte((255 * v) / max) : 0)) };
}

export function levelsUsed(img: GrayImage): number {
  return new Set(Array.from(img.data, (v) => Math.round(v))).size;
}

export function psnr(a: GrayImage, b: GrayImage): number {
  const e = rmse(a, b);
  return e === 0 ? Infinity : 20 * Math.log10(255 / e);
}

export type KernelId = 'mean3' | 'gauss121' | 'shift' | 'dx' | 'sobelx';

/** A (2a+1) x (2a+1) window that is 0 except a 1 at the middle of the right edge. */
export function shiftKernel(a: number): number[][] {
  return Array.from({ length: 2 * a + 1 }, (_, r) =>
    Array.from({ length: 2 * a + 1 }, (_, c) => (r === a && c === 2 * a ? 1 : 0)),
  );
}

export const KERNELS: Record<KernelId, { label: string; k: number[][]; signed: boolean }> = {
  mean3: { label: 'Trung bình 3 × 3', k: [[1, 1, 1], [1, 1, 1], [1, 1, 1]].map((r) => r.map((v) => v / 9)), signed: false },
  gauss121: { label: 'Trọng số 1-2-1', k: [[1, 2, 1], [2, 4, 2], [1, 2, 1]].map((r) => r.map((v) => v / 16)), signed: false },
  shift: { label: 'Dịch 6 điểm', k: shiftKernel(6), signed: false },
  dx: { label: 'Đạo hàm ngang', k: [[0, 0, 0], [0, -1, 1], [0, 0, 0]], signed: true },
  sobelx: { label: 'Sobel ngang', k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], signed: true },
};

export type ChannelModel = 'rgb' | 'hsi' | 'ycbcr';

export type ToolSettings =
  | { tool: 'sample'; step: number }
  | { tool: 'quantize'; bits: number }
  | { tool: 'negative' }
  | { tool: 'gamma'; gamma: number }
  | { tool: 'stretch'; r1: number; r2: number }
  | { tool: 'histeq' }
  | { tool: 'noise'; noise: 'gaussian' | 'saltpepper'; amount: number; filter: 'none' | 'mean3' | 'gauss5' | 'median3' | 'median5' }
  | { tool: 'kernel'; kernel: KernelId; mode: 'corr' | 'conv' }
  | { tool: 'threshold'; t: number | null }
  | { tool: 'morph'; op: MorphOp; se: keyof typeof STRUCTURES }
  | { tool: 'edges'; op: EdgeOp | 'canny'; level: number }
  | { tool: 'channels'; model: ChannelModel; channel: 0 | 1 | 2 }
  | { tool: 'jpeg'; qs: number };

export type ToolId = ToolSettings['tool'];

/** Starting values of every tool, used by the page and by the tests. */
export const DEFAULT_SETTINGS: { [K in ToolId]: Extract<ToolSettings, { tool: K }> } = {
  sample: { tool: 'sample', step: 4 },
  quantize: { tool: 'quantize', bits: 3 },
  negative: { tool: 'negative' },
  gamma: { tool: 'gamma', gamma: 0.5 },
  stretch: { tool: 'stretch', r1: 60, r2: 190 },
  histeq: { tool: 'histeq' },
  noise: { tool: 'noise', noise: 'saltpepper', amount: 0.1, filter: 'median3' },
  kernel: { tool: 'kernel', kernel: 'shift', mode: 'corr' },
  threshold: { tool: 'threshold', t: null },
  morph: { tool: 'morph', op: 'open', se: 'square3' },
  edges: { tool: 'edges', op: 'sobel', level: 150 },
  channels: { tool: 'channels', model: 'rgb', channel: 0 },
  jpeg: { tool: 'jpeg', qs: 2 },
};

export interface Note {
  label: string;
  value: string;
}

export interface ToolResult {
  /** Extra panel between input and output, e.g. the noisy image before filtering. */
  middle?: { label: string; img: GrayImage };
  output: GrayImage;
  outputLabel: string;
  notes: Note[];
  /** Histograms (256 bins) of the gray input and of the output, for the tools where they matter. */
  hist?: { input: number[]; output?: number[]; marker?: number };
}

const num = (v: number, digits = 2) => v.toFixed(digits).replace('.', ',');

/** Runs one tool on a prepared image. Deterministic: the noise uses fixed seeds. */
export function runTool(img: LabImage, s: ToolSettings): ToolResult {
  const f = img.gray;
  const pixels = f.width * f.height;
  switch (s.tool) {
    case 'sample': {
      const out = sampleImage(f, s.step);
      const kept = Math.ceil(f.width / s.step) * Math.ceil(f.height / s.step);
      return {
        output: out,
        outputLabel: `Giữ 1 mẫu mỗi ${s.step} × ${s.step} điểm`,
        notes: [
          { label: 'Số mẫu giữ lại', value: `${kept} trên ${pixels}` },
          { label: 'RMSE so với ảnh vào', value: num(rmse(f, out)) },
        ],
      };
    }
    case 'quantize': {
      const out = quantizeImage(f, 2 ** s.bits);
      return {
        output: out,
        outputLabel: `${2 ** s.bits} mức xám (${s.bits} bit)`,
        notes: [
          { label: 'Số mức có trong ảnh ra', value: String(levelsUsed(out)) },
          { label: 'Dung lượng không nén', value: `${(pixels * s.bits) / 8} byte` },
          { label: 'RMSE so với ảnh vào', value: num(rmse(f, out)) },
        ],
        hist: { input: histogram(f.data, 256), output: histogram(out.data, 256) },
      };
    }
    case 'negative': {
      const out = applyTable(f, pointTable({ kind: 'negative' }));
      return { output: out, outputLabel: 'Ảnh âm tính s = 255 − f', notes: [{ label: 'Điểm (0, 0)', value: `${f.data[0]} → ${out.data[0]}` }] };
    }
    case 'gamma': {
      const table = pointTable({ kind: 'gamma', gamma: s.gamma });
      const out = applyTable(f, table);
      return {
        output: out,
        outputLabel: `Luật số mũ, γ = ${num(s.gamma, 2)}`,
        notes: [
          { label: 'Mức 64 thành', value: String(table[64]) },
          { label: 'Mức 192 thành', value: String(table[192]) },
        ],
        hist: { input: histogram(f.data, 256), output: histogram(out.data, 256) },
      };
    }
    case 'stretch': {
      const r1 = Math.min(s.r1, s.r2 - 1);
      const table = pointTable({ kind: 'stretch', r1, s1: 0, r2: s.r2, s2: 255 });
      const out = applyTable(f, table);
      return {
        output: out,
        outputLabel: `Kéo giãn ${r1}..${s.r2} thành 0..255`,
        notes: [
          { label: 'Số mức có trong ảnh vào', value: String(levelsUsed(f)) },
          { label: 'Số mức có trong ảnh ra', value: String(levelsUsed(out)) },
        ],
        hist: { input: histogram(f.data, 256), output: histogram(out.data, 256) },
      };
    }
    case 'histeq': {
      const hin = histogram(f.data, 256);
      const out = mapLevels(f, equalizationMap(hin, 'L-1'));
      return {
        output: out,
        outputLabel: 'Sau cân bằng lược đồ xám',
        notes: [
          { label: 'Số mức có trong ảnh vào', value: String(levelsUsed(f)) },
          { label: 'Số mức có trong ảnh ra', value: String(levelsUsed(out)) },
        ],
        hist: { input: hin, output: histogram(out.data, 256) },
      };
    }
    case 'noise': {
      const noisy = bytes(
        s.noise === 'gaussian' ? addGaussianNoise(f, s.amount) : addSaltPepper(f, s.amount / 2, s.amount / 2),
      );
      let out = noisy;
      if (s.filter === 'mean3') out = bytes(applyWindow(noisy, KERNELS.mean3.k, 'replicate'));
      if (s.filter === 'gauss5') out = bytes(applyWindow(noisy, gaussianKernel(5, 1), 'replicate'));
      if (s.filter === 'median3') out = applyOrderFilter(noisy, 3, 'median');
      if (s.filter === 'median5') out = applyOrderFilter(noisy, 5, 'median');
      const names = { none: 'Không lọc', mean3: 'Trung bình 3 × 3', gauss5: 'Gaussian 5 × 5, σ = 1', median3: 'Trung vị 3 × 3', median5: 'Trung vị 5 × 5' };
      return {
        middle: { label: s.noise === 'gaussian' ? `Nhiễu Gaussian σ = ${s.amount}` : `Nhiễu muối tiêu ${Math.round(s.amount * 100)}%`, img: noisy },
        output: out,
        outputLabel: names[s.filter],
        notes: [
          { label: 'RMSE ảnh nhiễu', value: num(rmse(f, noisy)) },
          { label: 'RMSE sau khi lọc', value: num(rmse(f, out)) },
        ],
      };
    }
    case 'kernel': {
      const k = KERNELS[s.kernel];
      const corr = applyWindow(f, k.k, 'replicate', false);
      const conv = applyWindow(f, k.k, 'replicate', true);
      const shown = s.mode === 'conv' ? conv : corr;
      let differ = 0;
      for (let i = 0; i < pixels; i++) if (Math.abs(corr.data[i] - conv.data[i]) > 1e-9) differ++;
      return {
        output: k.signed ? signedView(shown) : bytes(shown),
        outputLabel: `${s.mode === 'conv' ? 'Tích chập' : 'Tương quan'}: ${k.label}${k.signed ? ', 128 là 0' : ''}`,
        notes: [{ label: 'Điểm mà tương quan và tích chập khác nhau', value: `${differ} trên ${pixels}` }],
      };
    }
    case 'threshold': {
      const hin = histogram(f.data, 256);
      const otsu = bestThreshold(hin);
      const t = s.t ?? otsu;
      const bin = thresholdBinary(f, t);
      let white = 0;
      for (const v of bin.data) white += v;
      return {
        output: binaryToGray(bin),
        outputLabel: `Trắng khi f > ${t}`,
        notes: [
          { label: 'Ngưỡng theo độ lệch nội nhóm nhỏ nhất', value: String(otsu) },
          { label: 'Tỉ lệ điểm trắng', value: `${num((100 * white) / pixels, 1)}%` },
        ],
        hist: { input: hin, marker: t },
      };
    }
    case 'morph': {
      const t = bestThreshold(histogram(f.data, 256));
      const bin = thresholdBinary(f, t);
      const out = morph(bin, STRUCTURES[s.se], s.op);
      const before = countRegions(bin);
      const after = countRegions(out);
      return {
        middle: { label: `Tách ngưỡng ở ${t}`, img: binaryToGray(bin) },
        output: binaryToGray(out),
        outputLabel: { erode: 'Xói mòn', dilate: 'Mở rộng', open: 'Opening', close: 'Closing', 'open-close': 'Opening rồi closing' }[s.op],
        notes: [
          { label: 'Vùng trắng trước, sau', value: `${before.objects}, ${after.objects}` },
          { label: 'Lỗ trước, sau', value: `${before.holes}, ${after.holes}` },
        ],
      };
    }
    case 'edges': {
      if (s.op === 'canny') {
        const res = canny(f, s.level * 0.4, s.level);
        let on = 0;
        for (const v of res.edges.data) on += v;
        return {
          output: binaryToGray(res.edges),
          outputLabel: `Canny, ngưỡng ${num(s.level * 0.4, 0)} và ${s.level}`,
          notes: [{ label: 'Tỉ lệ điểm cạnh', value: `${num((100 * on) / pixels, 1)}%` }],
        };
      }
      const g = edgeStrength(f, s.op);
      let max = 0;
      for (const v of g.data) if (v > max) max = v;
      return {
        output: magnitudeView(g),
        outputLabel: 'Độ lớn gradient, kéo giãn về 0..255',
        notes: [{ label: 'Độ lớn lớn nhất', value: num(max, 1) }],
      };
    }
    case 'channels': {
      const rgb = img.rgb;
      const n = pixels;
      const out = new Float64Array(n);
      const names = { rgb: ['R', 'G', 'B'], hsi: ['H', 'S', 'I'], ycbcr: ['Y', 'Cb', 'Cr'] }[s.model];
      for (let i = 0; i < n; i++) {
        const c: [number, number, number] = rgb ? [rgb.r[i] / 255, rgb.g[i] / 255, rgb.b[i] / 255] : [f.data[i] / 255, f.data[i] / 255, f.data[i] / 255];
        if (s.model === 'rgb') out[i] = toByte(255 * c[s.channel]);
        else if (s.model === 'hsi') {
          const v = rgbToHsi(c)[s.channel];
          out[i] = toByte(s.channel === 0 ? (255 * v) / 360 : 255 * v);
        } else {
          const v = rgbToYcbcr(c)[s.channel];
          out[i] = toByte(s.channel === 0 ? 255 * v : 128 + 255 * v);
        }
      }
      const shift = s.model === 'ycbcr' && s.channel > 0 ? ', 128 là 0' : s.model === 'hsi' && s.channel === 0 ? ', 0..360° thành 0..255' : '';
      return {
        output: { width: f.width, height: f.height, data: out },
        outputLabel: `Kênh ${names[s.channel]}${shift}`,
        notes: [{ label: 'Ảnh vào', value: rgb ? 'ảnh màu' : 'ảnh xám: R = G = B ở mọi điểm' }],
      };
    }
    case 'jpeg': {
      const { rec, zeroFraction } = jpegImage(f, s.qs);
      return {
        output: rec,
        outputLabel: `JPEG xám, hệ số lượng tử ${num(s.qs, 2)}`,
        notes: [
          { label: 'Hệ số bằng 0 sau lượng tử', value: `${num(100 * zeroFraction, 1)}%` },
          { label: 'RMSE', value: num(rmse(f, rec)) },
          { label: 'PSNR', value: `${num(psnr(f, rec), 1)} dB` },
        ],
      };
    }
  }
}
