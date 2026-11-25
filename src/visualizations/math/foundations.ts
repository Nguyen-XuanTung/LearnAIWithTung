export interface VectorOpsResult {
  dotProduct: number;
  normA: number;
  normB: number;
  cosineSimilarity: number;
  angleDegrees: number;
}

export function computeVectorOps(ax: number, ay: number, bx: number, by: number): VectorOpsResult {
  const dotProduct = ax * bx + ay * by;
  const normA = Math.hypot(ax, ay);
  const normB = Math.hypot(bx, by);
  const denom = normA * normB;
  const cosineSimilarity = denom === 0 ? 0 : Math.max(-1, Math.min(1, dotProduct / denom));
  const angleDegrees = denom === 0 ? 0 : (Math.acos(cosineSimilarity) * 180) / Math.PI;
  return { dotProduct, normA, normB, cosineSimilarity, angleDegrees };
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
  const nextZ = seededNormalPairs(seed);
  const samples: number[] = [];
  for (let i = 0; i < nSamples; i += 1) {
    samples.push(mean + std * nextZ());
  }
  const sampleMean = samples.reduce((s, x) => s + x, 0) / Math.max(1, samples.length);
  const variance =
    samples.reduce((s, x) => s + (x - sampleMean) ** 2, 0) / Math.max(1, samples.length);
  const sampleStd = Math.sqrt(variance);

  const minVal = mean - 4 * Math.max(0.5, std);
  const maxVal = mean + 4 * Math.max(0.5, std);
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
  return { bins, sampleMean, sampleStd };
}

export interface GdStep1D {
  step: number;
  x: number;
  fx: number;
  grad: number;
}

export function simulateGradientDescent1D(
  x0: number,
  lr: number,
  steps: number,
): GdStep1D[] {
  // Minimizes f(x) = (x - 2)^2 + 1
  const out: GdStep1D[] = [];
  let x = x0;
  for (let s = 0; s <= steps; s += 1) {
    const fx = (x - 2) ** 2 + 1;
    const grad = 2 * (x - 2);
    out.push({ step: s, x, fx, grad });
    x = Math.max(-25, Math.min(25, x - lr * grad));
  }
  return out;
}
