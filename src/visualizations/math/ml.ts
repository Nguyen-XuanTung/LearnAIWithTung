export interface LinearRegressionPoint {
  x: number;
  y: number;
}

export interface LinearRegressionResult {
  w: number;
  b: number;
  mse: number;
  r2: number;
}

export function fitLinearRegression1D(points: LinearRegressionPoint[]): LinearRegressionResult {
  const n = points.length;
  if (n === 0) return { w: 0, b: 0, mse: 0, r2: 0 };
  const meanX = points.reduce((s, p) => s + p.x, 0) / n;
  const meanY = points.reduce((s, p) => s + p.y, 0) / n;
  let num = 0;
  let den = 0;
  for (const p of points) {
    num += (p.x - meanX) * (p.y - meanY);
    den += (p.x - meanX) ** 2;
  }
  const w = den === 0 ? 0 : num / den;
  const b = meanY - w * meanX;
  const mse = points.reduce((s, p) => s + (p.y - (w * p.x + b)) ** 2, 0) / n;
  const tss = points.reduce((s, p) => s + (p.y - meanY) ** 2, 0);
  const r2 = tss === 0 ? 1 : 1 - (mse * n) / tss;
  return { w, b, mse, r2 };
}

export function solveLinearSystem(A: number[][], b: number[]): number[] {
  const m = A.length;
  const aug = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < m; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < m; r += 1) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[pivot][col])) pivot = r;
    }
    [aug[col], aug[pivot]] = [aug[pivot], aug[col]];
    const diag = aug[col][col];
    const safeDiag = Math.abs(diag) < 1e-10 ? 1e-10 : diag;
    for (let j = col; j <= m; j += 1) aug[col][j] /= safeDiag;
    for (let r = 0; r < m; r += 1) {
      if (r === col) continue;
      const factor = aug[r][col];
      for (let j = col; j <= m; j += 1) aug[r][j] -= factor * aug[col][j];
    }
  }
  return aug.map((row) => row[m]);
}

export function fitPolynomialRidge1D(
  points: LinearRegressionPoint[],
  degree: number,
  lambda = 1e-6,
): { coeffs: number[]; trainMse: number } {
  const p = degree + 1;
  const xtx = Array.from({ length: p }, () => Array.from({ length: p }, () => 0));
  const xty = Array.from({ length: p }, () => 0);

  for (const pt of points) {
    const phi = Array.from({ length: p }, (_, k) => pt.x ** k);
    for (let i = 0; i < p; i += 1) {
      xty[i] += phi[i] * pt.y;
      for (let j = 0; j < p; j += 1) {
        xtx[i][j] += phi[i] * phi[j];
      }
    }
  }
  for (let i = 1; i < p; i += 1) xtx[i][i] += lambda;
  const coeffs = solveLinearSystem(xtx, xty);
  const mse =
    points.reduce((s, pt) => {
      const pred = coeffs.reduce((acc, c, k) => acc + c * pt.x ** k, 0);
      return s + (pt.y - pred) ** 2;
    }, 0) / Math.max(1, points.length);
  return { coeffs, trainMse: mse };
}

export function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export interface BinaryMetricsResult {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
}

export function computeConfusionMetrics(
  yTrue: number[],
  yProb: number[],
  threshold: number,
): BinaryMetricsResult {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    const pred = yProb[i] >= threshold ? 1 : 0;
    if (pred === 1 && yTrue[i] === 1) tp += 1;
    else if (pred === 1 && yTrue[i] === 0) fp += 1;
    else if (pred === 0 && yTrue[i] === 1) fn += 1;
    else tn += 1;
  }
  const n = Math.max(1, yTrue.length);
  const accuracy = (tp + tn) / n;
  const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  const fpr = fp + tn === 0 ? 0 : fp / (fp + tn);
  return { tp, fp, fn, tn, accuracy, precision, recall, f1, fpr };
}

export interface LabeledPoint2D {
  x1: number;
  x2: number;
  label: number;
}

export function predictKnn2D(
  train: LabeledPoint2D[],
  qx1: number,
  qx2: number,
  k: number,
  metric: 'euclidean' | 'manhattan' = 'euclidean',
): number {
  const dists = train.map((pt) => {
    const d =
      metric === 'euclidean'
        ? Math.hypot(pt.x1 - qx1, pt.x2 - qx2)
        : Math.abs(pt.x1 - qx1) + Math.abs(pt.x2 - qx2);
    return { d, label: pt.label };
  });
  dists.sort((a, b) => a.d - b.d);
  const topK = dists.slice(0, Math.max(1, Math.min(k, dists.length)));
  let votes1 = 0;
  for (const item of topK) {
    if (item.label === 1) votes1 += 1;
  }
  return votes1 >= topK.length / 2 ? 1 : 0;
}

export function giniImpurity(counts: number[]): number {
  const total = counts.reduce((s, c) => s + c, 0);
  if (total === 0) return 0;
  let sumSq = 0;
  for (const c of counts) {
    const p = c / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

export function entropyImpurity(counts: number[]): number {
  const total = counts.reduce((s, c) => s + c, 0);
  if (total === 0) return 0;
  let ent = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = c / total;
      ent -= p * Math.log2(p);
    }
  }
  return ent;
}

export interface KMeansStepResult {
  centroids: [number, number][];
  assignments: number[];
  inertia: number;
}

export function runKMeansStep(
  points: [number, number][],
  centroids: [number, number][],
): KMeansStepResult {
  const k = centroids.length;
  const assignments = points.map(([px, py]) => {
    let best = 0;
    let bestDist = Infinity;
    for (let c = 0; c < k; c += 1) {
      const d = (px - centroids[c][0]) ** 2 + (py - centroids[c][1]) ** 2;
      if (d < bestDist) {
        bestDist = d;
        best = c;
      }
    }
    return best;
  });

  const nextCentroids: [number, number][] = centroids.map((old, c) => {
    const members = points.filter((_, idx) => assignments[idx] === c);
    if (members.length === 0) return old;
    const mx = members.reduce((s, p) => s + p[0], 0) / members.length;
    const my = members.reduce((s, p) => s + p[1], 0) / members.length;
    return [mx, my];
  });

  const inertia = points.reduce((s, [px, py], idx) => {
    const c = nextCentroids[assignments[idx]];
    return s + (px - c[0]) ** 2 + (py - c[1]) ** 2;
  }, 0);

  return { centroids: nextCentroids, assignments, inertia };
}

export function runDbscan2D(
  points: [number, number][],
  eps: number,
  minSamples: number,
): number[] {
  const n = points.length;
  const labels = Array.from({ length: n }, () => -99); // -99 unvisited, -1 noise, >=0 cluster
  let clusterId = 0;

  const regionQuery = (idx: number): number[] => {
    const res: number[] = [];
    for (let j = 0; j < n; j += 1) {
      if (Math.hypot(points[idx][0] - points[j][0], points[idx][1] - points[j][1]) <= eps) {
        res.push(j);
      }
    }
    return res;
  };

  for (let i = 0; i < n; i += 1) {
    if (labels[i] !== -99) continue;
    const neighbors = regionQuery(i);
    if (neighbors.length < minSamples) {
      labels[i] = -1;
      continue;
    }
    labels[i] = clusterId;
    const queue = [...neighbors];
    let head = 0;
    while (head < queue.length) {
      const nb = queue[head++];
      if (labels[nb] === -1) labels[nb] = clusterId;
      if (labels[nb] !== -99) continue;
      labels[nb] = clusterId;
      const nbNeighbors = regionQuery(nb);
      if (nbNeighbors.length >= minSamples) {
        for (const cand of nbNeighbors) {
          if (!queue.includes(cand)) queue.push(cand);
        }
      }
    }
    clusterId += 1;
  }
  return labels;
}

export interface Pca2DResult {
  mean: [number, number];
  pc1: [number, number];
  pc2: [number, number];
  explainedVarianceRatio: [number, number];
  projected1D: number[];
}

export function computePca2D(points: [number, number][]): Pca2DResult {
  const n = Math.max(1, points.length);
  const mx = points.reduce((s, p) => s + p[0], 0) / n;
  const my = points.reduce((s, p) => s + p[1], 0) / n;
  const denom = Math.max(1, n - 1);
  let cxx = 0;
  let cxy = 0;
  let cyy = 0;
  for (const [x, y] of points) {
    const dx = x - mx;
    const dy = y - my;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  cxx /= denom;
  cxy /= denom;
  cyy /= denom;

  const trace = cxx + cyy;
  const det = cxx * cyy - cxy * cxy;
  const disc = Math.sqrt(Math.max(0, (trace * trace) / 4 - det));
  const lam1 = trace / 2 + disc;
  const lam2 = Math.max(0, trace / 2 - disc);

  let vx = 1;
  let vy = 0;
  if (Math.abs(cxy) > 1e-10) {
    vx = lam1 - cyy;
    vy = cxy;
  } else if (cyy > cxx) {
    vx = 0;
    vy = 1;
  }
  const vNorm = Math.hypot(vx, vy) || 1;
  const pc1: [number, number] = [vx / vNorm, vy / vNorm];
  const pc2: [number, number] = [-pc1[1], pc1[0]];
  const totalVar = Math.max(1e-12, lam1 + lam2);
  const projected1D = points.map(([x, y]) => (x - mx) * pc1[0] + (y - my) * pc1[1]);
  return {
    mean: [mx, my],
    pc1,
    pc2,
    explainedVarianceRatio: [lam1 / totalVar, lam2 / totalVar],
    projected1D,
  };
}
