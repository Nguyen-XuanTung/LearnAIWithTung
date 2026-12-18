import { describe, expect, it } from 'vitest';
import fixture from '../fixtures/pilot_reference.json';
import {
  applyOrderFilter,
  applyWindow,
  equalizationMap,
  fromMatrix,
  histogram,
  mapLevels,
  neighbourhood,
  reduceWindow,
  stripesImage,
  toMatrix,
} from '../../src/sims/math/image';
import { majorityVote, sortByDistance, type LabeledPoint } from '../../src/sims/math/knn';
import { linearStep, trainTwoLayer, twoLayerStep } from '../../src/sims/math/backprop';

const close = (a: number[][], b: number[][], digits = 9) => {
  expect(a.length).toBe(b.length);
  a.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(b[i][j], digits)));
};

describe('cửa sổ trượt (xla-04) khớp scipy.ndimage', () => {
  const img = fromMatrix(fixture.window.image);
  const box = [
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
  ];

  it('tổng 3x3 với biên sao chép và chèn 0', () => {
    close(toMatrix(applyWindow(img, box, 'replicate')), fixture.window.meanSumReplicate);
    close(toMatrix(applyWindow(img, box, 'zero')), fixture.window.meanSumZero);
  });

  it('bỏ biên chỉ giữ phần trong 4x4', () => {
    const valid = toMatrix(applyWindow(img, box, 'valid'));
    expect(Number.isNaN(valid[0][0])).toBe(true);
    expect(valid[2][2]).toBe(43);
  });

  it('tương quan khác tích chập khi cửa sổ không đối xứng', () => {
    close(toMatrix(applyWindow(img, fixture.window.diffKernel, 'replicate')), fixture.window.diffCorrelate);
    close(toMatrix(applyWindow(img, fixture.window.diffKernel, 'replicate', true)), fixture.window.diffConvolve);
  });

  it('cửa sổ Gaussian 1-2-1', () => {
    close(toMatrix(applyWindow(img, fixture.window.gaussKernel, 'replicate')), fixture.window.gaussReplicate);
  });

  it('lân cận của điểm hàng 3 cột 3 (đếm từ 1)', () => {
    expect(neighbourhood(img, 2, 2, 3, 'replicate')).toEqual([
      [3, 3, 2],
      [5, 6, 5],
      [5, 7, 7],
    ]);
  });
});

describe('cân bằng lược đồ xám (xla-03)', () => {
  const h = fixture.histogram;
  const img = fromMatrix(h.image);

  it('đếm và ánh xạ theo cả hai quy ước', () => {
    const counts = histogram(img.data, h.levels);
    expect(counts).toEqual(h.counts);
    expect(equalizationMap(counts, 'L-1')).toEqual(h.mapLm1);
    expect(equalizationMap(counts, 'L')).toEqual(h.mapL);
  });

  it('ảnh sau cân bằng và cân bằng lần hai không đổi', () => {
    const eq = mapLevels(img, equalizationMap(histogram(img.data, h.levels), 'L-1'));
    expect(toMatrix(eq)).toEqual(h.equalized);
    expect(histogram(eq.data, h.levels)).toEqual(h.equalizedCounts);
    const eq2 = mapLevels(eq, equalizationMap(histogram(eq.data, h.levels), 'L-1'));
    expect(toMatrix(eq2)).toEqual(h.equalizedTwice);
  });
});

describe('bài tập cân bằng ảnh tối (xla-03)', () => {
  const e = fixture.histogram.exercise;
  it('ánh xạ, gộp mức và cân bằng lần hai', () => {
    const img = fromMatrix(e.image);
    const counts = histogram(img.data, 8);
    expect(counts).toEqual(e.counts);
    const map = equalizationMap(counts, 'L-1');
    expect(map).toEqual(e.mapLm1);
    const eq = mapLevels(img, map);
    expect(toMatrix(eq)).toEqual(e.equalized);
    const eq2 = mapLevels(eq, equalizationMap(histogram(eq.data, 8), 'L-1'));
    expect(toMatrix(eq2)).toEqual(e.equalizedTwice);
  });
});

describe('bộ lọc khôi phục (xla-07)', () => {
  const n = fixture.noise;

  it('các phép rút gọn một cửa sổ', () => {
    expect(reduceWindow(n.window, 'arithmetic')).toBeCloseTo(n.mean, 9);
    expect(reduceWindow(n.window, 'median')).toBe(n.median);
    expect(reduceWindow(n.window, 'geometric')).toBeCloseTo(n.geometric, 9);
    expect(reduceWindow(n.window, 'harmonic')).toBeCloseTo(n.harmonic, 9);
    expect(reduceWindow(n.window, 'contraharmonic', { q: 1.5 })).toBeCloseTo(n.contraharmonicQ15, 9);
    expect(reduceWindow(n.window, 'contraharmonic', { q: -1.5 })).toBeCloseTo(n.contraharmonicQm15, 9);
    expect(reduceWindow(n.window, 'midpoint')).toBeCloseTo(n.midpoint, 9);
    expect(reduceWindow(n.window, 'alpha', { d: 2 })).toBeCloseTo(n.alphaD2, 9);
    expect(reduceWindow(n.window, 'alpha', { d: 4 })).toBeCloseTo(n.alphaD4, 9);
    expect(reduceWindow(n.window, 'alpha', { d: 8 })).toBeCloseTo(n.alphaD8, 9);
  });

  it('BT 4.2, 4.3: lọc hình học và điều hòa nghịch Q = 1 trên ảnh sọc', () => {
    const img = stripesImage();
    const x0 = n.stripes.x0;
    const whiteRun = (out: ReturnType<typeof applyOrderFilter>) => {
      const row = Array.from(out.data.subarray(128 * 256, 129 * 256));
      return row.slice(x0 - 3, x0 + 7 + 3).filter((v) => v > 254.999).length;
    };
    expect(whiteRun(applyOrderFilter(img, 3, 'geometric'))).toBe(n.stripes.geometric3);
    expect(whiteRun(applyOrderFilter(img, 3, 'contraharmonic', { q: 1 }))).toBe(n.stripes.contraQ1_3);
  });

  it('cửa sổ có nhiễu tiêu', () => {
    expect(reduceWindow(n.pepperWindow, 'arithmetic')).toBeCloseTo(n.pepperMean, 9);
    expect(reduceWindow(n.pepperWindow, 'median')).toBe(n.pepperMedian);
    expect(reduceWindow(n.pepperWindow, 'max')).toBe(n.pepperMax);
    expect(reduceWindow(n.pepperWindow, 'contraharmonic', { q: 1.5 })).toBeCloseTo(n.pepperContraQ15, 9);
    expect(reduceWindow(n.pepperWindow, 'contraharmonic', { q: 1 })).toBeCloseTo(n.pepperContraQ1, 9);
    expect(reduceWindow(n.pepperWindow, 'geometric')).toBe(0);
  });

  it('BT 4.1: ảnh sọc qua lọc trung bình', () => {
    const img = stripesImage();
    const y = 128;
    for (const k of [3, 7, 9] as const) {
      const out = applyOrderFilter(img, k, 'arithmetic');
      const ref = n.stripes[String(k) as '3' | '7' | '9'];
      const row = Array.from(out.data.subarray(y * 256, (y + 1) * 256));
      const x0 = n.stripes.x0;
      // A 2D box over a bar interior equals the 1D horizontal mean (rows are identical there).
      expect(row[x0 + 3]).toBeCloseTo(ref.barCentre, 9);
      expect(row[x0 + 7 + 7]).toBeCloseTo(ref.gapCentre, 9);
      const black = row.slice(x0 + 7, x0 + 7 + 15).filter((v) => v < 1e-9).length;
      expect(black).toBe(ref.pureBlackInGap);
    }
  });
});

describe('KNN (ml-07)', () => {
  const pts: LabeledPoint[] = fixture.knn.rows.map((r) => ({ id: r.name, x: r.x, y: r.y, label: r.label }));

  it('thứ tự láng giềng theo khoảng cách', () => {
    const order = sortByDistance(pts, 4, 4).map((p) => p.id);
    expect(order).toEqual(fixture.knn.order);
    const minutes = sortByDistance(pts, 4, 4, 90).map((p) => p.id);
    expect(minutes).toEqual(fixture.knn.orderMinutes);
  });

  it('bài tập: điểm (8, 5) đổi kết luận khi K từ 1 lên 3', () => {
    const ns = sortByDistance(pts, 8, 5);
    expect(ns.map((p) => p.id)).toEqual(fixture.knn.exercise.sorted.map((r) => r.name));
    ns.forEach((p, i) => expect(p.distance).toBeCloseTo(fixture.knn.exercise.sorted[i].d, 9));
    expect(majorityVote(ns, 1).winner).toBe('Trượt');
    expect(majorityVote(ns, 3).winner).toBe('Đỗ');
    expect(majorityVote(ns, 5).winner).toBe('Đỗ');
  });

  it('bỏ phiếu với K = 1, 3, 6', () => {
    const ns = sortByDistance(pts, 4, 4);
    expect(majorityVote(ns, 1).winner).toBe('Trượt');
    expect(majorityVote(ns, 3).winner).toBe('Trượt');
    expect(majorityVote(ns, 6).winner).toBeNull();
  });
});

describe('lan truyền ngược (dl-07) khớp torch.autograd', () => {
  const b = fixture.backprop;

  it('mạng một tầng', () => {
    const s = linearStep(2, 7, 1, 0);
    expect(s.loss).toBeCloseTo(b.linear.loss, 6);
    expect(s.dLdw).toBeCloseTo(b.linear.dw, 6);
    expect(s.dLdb).toBeCloseTo(b.linear.db, 6);
    const after = linearStep(2, 7, 1 - 0.01 * s.dLdw, 0 - 0.01 * s.dLdb);
    expect(after.loss).toBeCloseTo(b.linear.after.loss, 5);
  });

  it('mạng hai tầng và ReLU chết', () => {
    const alive = twoLayerStep(2, 7, 0.5, 3);
    expect(alive.loss).toBeCloseTo(b.twoLayer['0.5'].loss, 6);
    expect(alive.dLdw1).toBeCloseTo(b.twoLayer['0.5'].dw1, 6);
    expect(alive.dLdw2).toBeCloseTo(b.twoLayer['0.5'].dw2, 6);
    const dead = twoLayerStep(2, 7, -0.5, 3);
    expect(dead.loss).toBeCloseTo(b.twoLayer['-0.5'].loss, 6);
    expect(dead.dLdw1).toBe(0);
    expect(dead.dLdw2).toBe(0);
  });

  it('bài tập tính tay', () => {
    const e = b.exercise;
    const s = linearStep(3, 5, 2, 1);
    expect(s.loss).toBeCloseTo(e.linear.loss, 6);
    expect(s.dLdw).toBeCloseTo(e.linear.dw, 6);
    expect(s.dLdb).toBeCloseTo(e.linear.db, 6);
    expect(linearStep(3, 5, 2 - 0.01 * s.dLdw, 1 - 0.01 * s.dLdb).loss).toBeCloseTo(e.linear.after.loss, 5);
    const alive = twoLayerStep(1, 4, 2, 1);
    expect(alive.dLdw1).toBeCloseTo(e.twoLayer['2.0'].dw1, 6);
    expect(alive.dLdw2).toBeCloseTo(e.twoLayer['2.0'].dw2, 6);
    const dead = twoLayerStep(1, 4, -2, 1);
    expect(dead.loss).toBeCloseTo(e.twoLayer['-2.0'].loss, 6);
    expect(dead.dLdw1).toBe(0);
    expect(dead.dLdw2).toBe(0);
  });

  it('mười bước gradient descent', () => {
    const run = trainTwoLayer(2, 7, 0.5, 3, b.train.lr, 10);
    b.train.losses.forEach((l, i) => expect(run[i].loss).toBeCloseTo(l, 4));
    expect(run[10].w1).toBeCloseTo(b.train.w1, 4);
    expect(run[10].w2).toBeCloseTo(b.train.w2, 4);
  });
});
