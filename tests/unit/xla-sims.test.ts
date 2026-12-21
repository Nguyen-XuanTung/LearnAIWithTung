import { describe, expect, it } from 'vitest';
import fixture from '../fixtures/xla_reference.json';
import { readGrayPng } from './png-gray';
import {
  STRUCTURES,
  aliasFrequency,
  binaryFromMatrix,
  binaryToMatrix,
  dft1d,
  fft2,
  freqDistance,
  idft1dReal,
  ifft2Real,
  multiplySpectrum,
  filterSpectrum,
  keptEnergy,
  periodicNoise,
  type FreqFilter,
  degradeImage,
  gaussianNoise,
  restoreImage,
  turbulenceH,
  hsiToRgb,
  rgbToCmy,
  rgbToHsi,
  rgbToYcbcr,
  ycbcrToRgb,
  type Rgb,
  countRegions,
  morph,
  pointTable,
  quantizeImage,
  quantizeValue,
  sampleImage,
  thresholdBinary,
  type MorphOp,
  canny,
  edgeMap,
  edgeStrength,
  type EdgeOp,
  bestThreshold,
  diskImage,
  smoothMean5,
  withinVariance,
  arithmeticCode,
  countSymbols,
  entropyBits,
  huffmanCodes,
  blockAt,
  dctMatrix,
  jpegBlock,
  jpegImage,
  zigzagOrder,
} from '../../src/sims/math/xla';

const camera = readGrayPng('public/images/xla/camera.png');
const sum = (a: ArrayLike<number>) => Array.from(a).reduce((s, v) => s + v, 0);

describe('lấy mẫu và lượng tử hóa (xla-01)', () => {
  const s = fixture.sampling;
  it('bộ lượng tử tuyến tính (2.5)-(2.6)', () => {
    s.xs.forEach((x, i) => {
      expect(quantizeValue(x, 8)).toBeCloseTo(s.q8[i], 9);
      expect(quantizeValue(x, 3)).toBeCloseTo(s.q3[i], 9);
    });
  });
  it('ảnh camera sau lượng tử 8 mức và lấy mẫu bước 4', () => {
    const q = quantizeImage(camera, 8);
    expect(sum(q.data)).toBe(s.cameraQ8Sum);
    expect(new Set(q.data).size).toBe(s.cameraQ8Levels);
    const sm = sampleImage(camera, 4);
    expect(sum(sm.data)).toBe(s.cameraSample4Sum);
    expect(Array.from(sm.data.slice(37 * 256, 37 * 256 + 40))).toEqual(s.cameraSample4Row37);
  });
  it('tần số giả khi lấy mẫu với T = 1', () => {
    s.aliasFreqs.forEach((f, i) => expect(aliasFrequency(f)).toBeCloseTo(s.alias[i], 9));
  });
});

describe('biến đổi điểm ảnh (xla-02)', () => {
  const p = fixture.point;
  it('âm tính, luật số mũ, phóng đại tương phản, tách ngưỡng, cắt lát', () => {
    expect(pointTable({ kind: 'negative' })).toEqual(p.negative);
    expect(pointTable({ kind: 'gamma', gamma: 0.4 })).toEqual(p.gamma04);
    expect(pointTable({ kind: 'gamma', gamma: 2.5 })).toEqual(p.gamma25);
    expect(pointTable({ kind: 'stretch', r1: 100, s1: 30, r2: 150, s2: 220 })).toEqual(p.stretchA);
    expect(pointTable({ kind: 'stretch', r1: 80, s1: 0, r2: 160, s2: 255 })).toEqual(p.stretchB);
    expect(pointTable({ kind: 'threshold', t: 128 })).toEqual(p.threshold128);
    expect(pointTable({ kind: 'slice', a: 100, b: 210, keep: true })).toEqual(p.sliceKeep);
    expect(pointTable({ kind: 'slice', a: 100, b: 210, keep: false })).toEqual(p.sliceZero);
  });
});

describe('hình thái học (xla-05) khớp scipy.ndimage', () => {
  const m = fixture.morph;
  const coins = readGrayPng('public/images/xla/coins.png');
  const ops: MorphOp[] = ['erode', 'dilate', 'open', 'close', 'open-close'];
  it('lưới ngẫu nhiên 12 x 12 với ba cấu tử', () => {
    const grid = binaryFromMatrix(m.grid);
    for (const sn of Object.keys(STRUCTURES) as (keyof typeof STRUCTURES)[]) {
      for (const op of ops) {
        expect(binaryToMatrix(morph(grid, STRUCTURES[sn], op))).toEqual(m.gridResults[`${sn}/${op}` as keyof typeof m.gridResults]);
      }
    }
  });
  it('ảnh đồng xu tách ngưỡng 106: số điểm, số vùng, số lỗ', () => {
    const bin = thresholdBinary(coins, m.coins.threshold);
    expect(countRegions(bin)).toEqual(m.coins.base);
    for (const sn of Object.keys(STRUCTURES) as (keyof typeof STRUCTURES)[]) {
      for (const op of ops) {
        const r = morph(bin, STRUCTURES[sn], op);
        const ref = m.coins[`${sn}/${op}` as keyof typeof m.coins] as { sum: number; objects: number; holes: number };
        expect(sum(r.data)).toBe(ref.sum);
        expect(countRegions(r)).toEqual({ objects: ref.objects, holes: ref.holes });
      }
    }
  });
});

describe('biến đổi Fourier rời rạc (xla-06) khớp numpy.fft', () => {
  const fo = fixture.fourier;
  it('DFT một chiều (A.10) và dựng lại từ các tần số thấp', () => {
    const { re, im } = dft1d(fo.f);
    re.forEach((v, i) => expect(v).toBeCloseTo(fo.re[i], 9));
    im.forEach((v, i) => expect(v).toBeCloseTo(fo.im[i], 9));
    const keep = fo.f.map((_, u) => u <= 3 || u >= 13);
    idft1dReal(re, im, keep).forEach((v, i) => expect(v).toBeCloseTo(fo.recon3[i], 9));
  });
  it('FFT hai chiều của ảnh camera và lọc thông thấp lý tưởng bán kính 30', () => {
    const spec = fft2(camera);
    expect(spec.re[0]).toBeCloseTo(fo.cameraF00, 3);
    for (const [key, [r, i]] of Object.entries(fo.cameraF)) {
      const [u, v] = key.split(',').map(Number);
      expect(spec.re[u * 256 + v]).toBeCloseTo(r, 3);
      expect(spec.im[u * 256 + v]).toBeCloseTo(i, 3);
    }
    const lp = ifft2Real(multiplySpectrum(spec, (u, v) => (freqDistance(u, v, 256, 256) <= 30 ? 1 : 0)));
    expect(sum(lp.data)).toBeCloseTo(fo.cameraIdealLp30Sum, 2);
    Array.from(lp.data.slice(100 * 256, 100 * 256 + 32)).forEach((v, i) => expect(v).toBeCloseTo(fo.cameraIdealLp30Row100[i], 6));
  });
});

describe('lọc trong miền tần số (xla-08) khớp numpy', () => {
  const ff = fixture.freqFilter as Record<string, { row77: number[]; rmse: number; energy: number }>;
  const spec = fft2(camera);
  const noisySpec = fft2(periodicNoise(camera));
  const rmseTo = (a: Float64Array) => Math.sqrt(a.reduce((s, v, i) => s + (v - camera.data[i]) ** 2, 0) / a.length);
  it('thông thấp, thông cao và chặn dải với ba dạng bộ lọc', () => {
    for (const [key, ref] of Object.entries(ff)) {
      const [band, shape, d0, a, b] = key.split('/');
      const f: FreqFilter = {
        band: band as FreqFilter['band'],
        shape: shape as FreqFilter['shape'],
        d0: Number(d0),
        n: band === 'bandreject' ? Number(b ?? 2) : Number(a ?? 2),
        w: band === 'bandreject' ? Number(a) : undefined,
      };
      const out = ifft2Real(filterSpectrum(band === 'bandreject' ? noisySpec : spec, f));
      Array.from(out.data.slice(77 * 256 + 100, 77 * 256 + 120)).forEach((v, i) => expect(v).toBeCloseTo(ref.row77[i], 6));
      expect(rmseTo(out.data)).toBeCloseTo(ref.rmse, 6);
      expect(keptEnergy(spec, f)).toBeCloseTo(ref.energy, 6);
    }
  });
});

describe('khôi phục ảnh, lọc Wiener (xla-09) khớp numpy', () => {
  const wf = fixture.wiener;
  const h = (d: number) => turbulenceH(d, 0.0025);
  const rmseTo = (a: Float64Array) => Math.sqrt(a.reduce((s, v, i) => s + (v - camera.data[i]) ** 2, 0) / a.length);
  it('nhiễu Gaussian cùng bộ sinh số với Python', () => {
    Array.from(gaussianNoise(5, 2)).forEach((v, i) => expect(v).toBeCloseTo(wf.noise5[i], 12));
  });
  it('ảnh suy giảm, lọc ngược khi không nhiễu và lọc Wiener với bốn giá trị K', () => {
    const g = degradeImage(camera, h, gaussianNoise(256 * 256, 2));
    expect(rmseTo(g.data)).toBeCloseTo(wf.degradedRmse, 6);
    Array.from(g.data.slice(50 * 256 + 60, 50 * 256 + 80)).forEach((v, i) => expect(v).toBeCloseTo(wf.degradedRow50[i], 6));
    for (const k of [1e-4, 1e-3, 1e-2, 1e-1]) {
      const ref = wf[`wiener${k}` as keyof typeof wf] as { rmse: number; row50: number[] };
      const r = restoreImage(g, h, k);
      expect(rmseTo(r.data)).toBeCloseTo(ref.rmse, 4);
      Array.from(r.data.slice(50 * 256 + 60, 50 * 256 + 80)).forEach((v, i) => expect(v).toBeCloseTo(ref.row50[i], 4));
    }
    const clean = degradeImage(camera, h, new Float64Array(256 * 256));
    expect(rmseTo(restoreImage(clean, h, null).data)).toBeCloseTo(wf.inverseNoiseFree, 4);
  });
});

describe('hệ màu (xla-10)', () => {
  const c = fixture.color;
  it('RGB sang HSI (5.2)-(5.4) và ngược lại ở cả ba cung', () => {
    c.rgb.forEach((rgb, k) => {
      const hsi = rgbToHsi(rgb as Rgb);
      hsi.forEach((v, j) => expect(v).toBeCloseTo(c.hsi[k][j], 9));
      hsiToRgb(hsi).forEach((v, j) => expect(v).toBeCloseTo(rgb[j], 9));
    });
  });
  it('RGB sang YCbCr (5.17) và ngược lại (5.16)', () => {
    c.rgb.forEach((rgb, k) => {
      const ycc = rgbToYcbcr(rgb as Rgb);
      ycc.forEach((v, j) => expect(v).toBeCloseTo(c.ycbcr[k][j], 12));
      ycbcrToRgb(ycc).forEach((v, j) => expect(v).toBeCloseTo(rgb[j], 12));
    });
  });
  it('CMY là phần bù của RGB', () => {
    expect(rgbToCmy([1, 0, 0.25])).toEqual([0, 1, 0.75]);
  });
});

describe('tách cạnh (xla-11) khớp scipy.ndimage', () => {
  const e = fixture.edge;
  const noise = gaussianNoise(256 * 256, 10);
  const noisy = { ...camera, data: camera.data.map((v, i) => v + noise[i]) };
  const images = { clean: camera, noisy10: noisy };
  it('độ lớn Roberts, Prewitt, Sobel, Laplace và tỷ lệ điểm cạnh ở ngưỡng 20%', () => {
    for (const [name, img] of Object.entries(images)) {
      const sec = e[name as keyof typeof e];
      for (const op of ['roberts', 'prewitt', 'sobel', 'laplace4', 'laplace8'] as EdgeOp[]) {
        const ref = sec[op];
        const s = edgeStrength(img, op);
        expect(sum(s.data)).toBeCloseTo(ref.sum, 4);
        Array.from(s.data.slice(90 * 256 + 100, 90 * 256 + 116)).forEach((v, i) => expect(v).toBeCloseTo(ref.row90[i], 8));
        expect(sum(edgeMap(s, 0.2).data) / s.data.length).toBe(ref.frac20);
      }
    }
  });
  it('Canny với ngưỡng 60 và 150', () => {
    for (const [name, img] of Object.entries(images)) {
      const ref = e[name as keyof typeof e].canny;
      const out = canny(img, 60, 150);
      expect(sum(out.magnitude.data)).toBeCloseTo(ref.magSum, 4);
      expect(out.thin.data.filter((v) => v > 0).length).toBe(ref.thinCount);
      expect(out.strong).toBe(ref.strong);
      expect(sum(out.edges.data)).toBe(ref.edges);
    }
  });
});

describe('phân vùng bằng ngưỡng (xla-12) khớp numpy', () => {
  const sg = fixture.segment;
  const hist256 = (data: ArrayLike<number>) => {
    const h = new Array<number>(256).fill(0);
    for (let i = 0; i < data.length; i++) h[data[i]]++;
    return h;
  };
  it('độ lệch nội nhóm (6.42) trên lược đồ 8 mức', () => {
    withinVariance(sg.hand.hist).forEach((v, a) => {
      const ref = sg.hand.w[a];
      if (ref === null) expect(v).toBeNaN();
      else expect(v).toBeCloseTo(ref, 12);
    });
    expect(bestThreshold(sg.hand.hist)).toBe(3);
  });
  it('đĩa có nhiễu, có và không làm mượt 5 x 5', () => {
    for (const sigma of [10, 25, 40]) {
      const { img, truth } = diskImage(sigma);
      for (const [key, im] of [[`${sigma}`, img], [`${sigma}s`, smoothMean5(img)]] as const) {
        const ref = sg.disk[key as keyof typeof sg.disk];
        expect(sum(im.data)).toBe(ref.sum);
        const a = bestThreshold(hist256(im.data));
        expect(a).toBe(ref.best);
        let wrong = 0;
        for (let i = 0; i < im.data.length; i++) if ((im.data[i] > a ? 1 : 0) !== truth.data[i]) wrong++;
        expect(wrong / im.data.length).toBe(ref.error);
      }
    }
  });
  it('ảnh đồng xu: ngưỡng tốt nhất và số vùng sáng', () => {
    const coins = readGrayPng('public/images/xla/coins.png');
    const w = withinVariance(hist256(coins.data));
    for (const [a, ref] of Object.entries(sg.coins.w)) expect(w[Number(a)]).toBeCloseTo(ref, 8);
    expect(bestThreshold(hist256(coins.data))).toBe(sg.coins.best);
    for (const [t, n] of Object.entries(sg.coins.regions)) expect(countRegions(thresholdBinary(coins, Number(t))).objects).toBe(n);
  });
});

describe('mã Huffman và mã số học (xla-45, xla-46) khớp file ví dụ', () => {
  it('mã, entropy, khoảng mã chính xác và mã nhị phân của sáu chuỗi', () => {
    for (const [text, ref] of Object.entries(fixture.coding)) {
      const items = countSymbols(text);
      expect(Object.fromEntries(huffmanCodes(items))).toEqual(ref.codes);
      expect(entropyBits(items.map((it) => it.count))).toBeCloseTo(ref.entropy, 12);
      const out = arithmeticCode(text, items);
      const [ln, ld] = out.lowExact;
      const [hn, hd] = out.highExact;
      expect(ln * BigInt(ref.low[1])).toBe(BigInt(ref.low[0]) * ld);
      expect(hn * BigInt(ref.high[1])).toBe(BigInt(ref.high[0]) * hd);
      expect(out.bits).toBe(ref.bits);
    }
  });
});

describe('DCT và lượng tử kiểu JPEG (xla-14) khớp file ví dụ', () => {
  const jp = fixture.jpeg;
  it('ma trận DCT 4 x 4 (A.52) và thứ tự zig-zag', () => {
    dctMatrix(4).forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(jp.A4[i][j], 12)));
    expect(zigzagOrder(4)).toEqual(jp.zigzag4);
    expect(zigzagOrder(8)).toEqual(jp.zigzag8);
  });
  it('bốn khối 8 x 8 với Qs = 1 và 4', () => {
    for (const [key, ref] of Object.entries(jp.blocks)) {
      const [r, c, qs] = key.split(',').map(Number);
      const out = jpegBlock(blockAt(camera, 8 * r, 8 * c), qs);
      out.F.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(ref.F[i][j], 8)));
      expect(out.Fq.map((row) => row.map((v) => v + 0))).toEqual(ref.Fq);
      expect(out.rec).toEqual(ref.rec);
    }
  });
  it('toàn ảnh camera với năm giá trị Qs', () => {
    for (const [qs, ref] of Object.entries(jp.whole)) {
      const out = jpegImage(camera, Number(qs));
      expect(sum(out.rec.data)).toBe(ref.sum);
      expect(Math.round(out.zeroFraction * camera.data.length)).toBe(ref.zeros);
    }
  });
});
