export interface VectorOpsResult {
  dotProduct: number;
  normA: number;
  normB: number;
  cosineSimilarity: number | null;
  angleDegrees: number | null;
  isZeroVector: boolean;
}

export function computeVectorOps(ax: number, ay: number, bx: number, by: number): VectorOpsResult {
  const dotProduct = ax * bx + ay * by;
  const normA = Math.hypot(ax, ay);
  const normB = Math.hypot(bx, by);
  const denom = normA * normB;
  if (denom === 0) {
    return {
      dotProduct,
      normA,
      normB,
      cosineSimilarity: null,
      angleDegrees: null,
      isZeroVector: true,
    };
  }
  const cosineSimilarity = Math.max(-1, Math.min(1, dotProduct / denom));
  const angleDegrees = (Math.acos(cosineSimilarity) * 180) / Math.PI;
  return {
    dotProduct,
    normA,
    normB,
    cosineSimilarity,
    angleDegrees,
    isZeroVector: false,
  };
}

export interface MatrixTransformResult {
  determinant: number;
  basisI: [number, number];
  basisJ: [number, number];
  transformedUnitSquare: [number, number][];
}

export function computeMatrixTransform(
  a: number,
  b: number,
  c: number,
  d: number,
): MatrixTransformResult {
  const determinant = a * d - b * c;
  const basisI: [number, number] = [a, c];
  const basisJ: [number, number] = [b, d];
  const transformedUnitSquare: [number, number][] = [
    [0, 0],
    [a, c],
    [a + b, c + d],
    [b, d],
  ];
  return { determinant, basisI, basisJ, transformedUnitSquare };
}

export interface GaussianHistogramResult {
  bins: { center: number; count: number }[];
  minVal: number;
  maxVal: number;
  sampleMean: number;
  sampleStd: number;
}

function seededNormalPairs(seed: number): () => number {
  let state = seed >>> 0;
  const rand = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return Math.max(1e-9, state / 4294967296);
  };
  return () => {
    const u1 = rand();
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

export function sampleGaussianHistogram(
  mean: number,
  std: number,
  nSamples: number,
  seed = 42,
): GaussianHistogramResult {
  const countN = Math.max(1, Math.round(nSamples));
  const safeStd = Math.max(1e-6, std);
  const nextZ = seededNormalPairs(seed);
  const samples: number[] = [];
  for (let i = 0; i < countN; i += 1) {
    samples.push(mean + safeStd * nextZ());
  }
  const sampleMean = samples.reduce((s, x) => s + x, 0) / countN;
  const denom = countN > 1 ? countN - 1 : 1;
  const variance = samples.reduce((s, x) => s + (x - sampleMean) ** 2, 0) / denom;
  const sampleStd = Math.sqrt(variance);

  const spanStd = Math.max(0.5, safeStd);
  const minVal = mean - 4 * spanStd;
  const maxVal = mean + 4 * spanStd;
  const numBins = 16;
  const width = (maxVal - minVal) / numBins;
  const counts = Array.from({ length: numBins }, () => 0);

  for (const val of samples) {
    const idx = Math.max(0, Math.min(numBins - 1, Math.floor((val - minVal) / width)));
    counts[idx] += 1;
  }

  const bins = counts.map((count, i) => ({
    center: minVal + (i + 0.5) * width,
    count,
  }));
  return { bins, minVal, maxVal, sampleMean, sampleStd };
}

export interface GdStep1D {
  step: number;
  x: number;
  fx: number;
  grad: number;
  diverged: boolean;
}

export function simulateGradientDescent1D(
  x0: number,
  lr: number,
  steps: number,
): GdStep1D[] {
  // Minimizes f(x) = (x - 2)^2 + 1
  const safeSteps = Math.max(0, Math.round(steps));
  const out: GdStep1D[] = [];
  let x = x0;
  let diverged = false;
  for (let s = 0; s <= safeSteps; s += 1) {
    const fx = (x - 2) ** 2 + 1;
    const grad = 2 * (x - 2);
    if (!Number.isFinite(x) || Math.abs(x) > 25) {
      diverged = true;
    }
    out.push({ step: s, x, fx, grad, diverged });
    const nextX = x - lr * grad;
    if (!Number.isFinite(nextX) || Math.abs(nextX) > 25) {
      diverged = true;
      x = Math.max(-25, Math.min(25, Number.isFinite(nextX) ? nextX : Math.sign(x || 1) * 25));
    } else {
      x = nextX;
    }
  }
  return out;
}
