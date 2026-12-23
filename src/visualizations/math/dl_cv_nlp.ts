import { sigmoid } from './ml';

export function relu(x: number): number {
  return Math.max(0, x);
}

export function leakyRelu(x: number, alpha = 0.1): number {
  return x >= 0 ? x : alpha * x;
}

export function geluApprox(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

export function softmax(logits: number[]): number[] {
  if (logits.length === 0) return [];
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((s, e) => s + e, 0);
  if (sum <= 0 || !Number.isFinite(sum)) {
    return logits.map(() => 1 / logits.length);
  }
  return exps.map((e) => e / sum);
}

export function mlpTwoLayerForward(
  x: [number, number],
  W1: [[number, number], [number, number]],
  b1: [number, number],
  w2: [number, number],
  b2: number,
): { z1: [number, number]; h1: [number, number]; z2: number; yHat: number } {
  const z1_0 = W1[0][0] * x[0] + W1[0][1] * x[1] + b1[0];
  const z1_1 = W1[1][0] * x[0] + W1[1][1] * x[1] + b1[1];
  const h1_0 = relu(z1_0);
  const h1_1 = relu(z1_1);
  const z2 = w2[0] * h1_0 + w2[1] * h1_1 + b2;
  const yHat = sigmoid(z2);
  return { z1: [z1_0, z1_1], h1: [h1_0, h1_1], z2, yHat };
}

export function scalarBackpropStep(
  x: number,
  w: number,
  b: number,
  yTrue: number,
): { z: number; yHat: number; loss: number; dL_dw: number; dL_db: number } {
  // Single neuron with linear activation + MSE: L = 0.5 * (w*x + b - y)^2
  const z = w * x + b;
  const yHat = z;
  const err = yHat - yTrue;
  const loss = 0.5 * err * err;
  const dL_dw = err * x;
  const dL_db = err;
  return { z, yHat, loss, dL_dw, dL_db };
}

export function conv2dOutputSize(
  inputSize: number,
  kernelSize: number,
  padding: number,
  stride: number,
): number {
  if (stride <= 0 || kernelSize <= 0 || inputSize <= 0) return 0;
  const numerator = inputSize + 2 * padding - kernelSize;
  if (numerator < 0) return 0;
  return Math.floor(numerator / stride) + 1;
}

export function conv2dValid(image: number[][], kernel: number[][]): number[][] {
  if (image.length === 0 || kernel.length === 0) return [];
  const h = image.length;
  const w = image[0].length;
  const kh = kernel.length;
  const kw = kernel[0].length;
  if (h < kh || w < kw) return [];
  const outH = h - kh + 1;
  const outW = w - kw + 1;
  const out: number[][] = [];
  for (let i = 0; i < outH; i += 1) {
    const row: number[] = [];
    for (let j = 0; j < outW; j += 1) {
      let acc = 0;
      for (let ki = 0; ki < kh; ki += 1) {
        for (let kj = 0; kj < kw; kj += 1) {
          acc += image[i + ki][j + kj] * kernel[ki][kj];
        }
      }
      row.push(acc);
    }
    out.push(row);
  }
  return out;
}

export function pool2dValid(
  image: number[][],
  poolSize = 2,
  stride = 2,
  mode: 'max' | 'avg' = 'max',
): number[][] {
  if (image.length === 0 || image[0].length === 0 || poolSize <= 0 || stride <= 0) return [];
  const h = image.length;
  const w = image[0].length;
  if (h < poolSize || w < poolSize) return [];
  const out: number[][] = [];
  for (let i = 0; i <= h - poolSize; i += stride) {
    const row: number[] = [];
    for (let j = 0; j <= w - poolSize; j += stride) {
      let best = -Infinity;
      let sum = 0;
      for (let pi = 0; pi < poolSize; pi += 1) {
        for (let pj = 0; pj < poolSize; pj += 1) {
          const val = image[i + pi][j + pj];
          if (val > best) best = val;
          sum += val;
        }
      }
      row.push(mode === 'max' ? best : sum / (poolSize * poolSize));
    }
    out.push(row);
  }
  return out;
}

export function scaledDotProductAttention(
  Q: number[][],
  K: number[][],
  V: number[][],
): { weights: number[][]; output: number[][] } {
  if (Q.length === 0 || K.length === 0 || V.length === 0 || K[0].length === 0 || V[0].length === 0) {
    return { weights: [], output: [] };
  }
  const dk = K[0].length;
  const scale = Math.sqrt(dk);
  const weights: number[][] = Q.map((qRow) => {
    const scores = K.map((kRow) => {
      let dot = 0;
      for (let d = 0; d < dk; d += 1) dot += qRow[d] * kRow[d];
      return dot / scale;
    });
    return softmax(scores);
  });

  const dv = V[0].length;
  const output: number[][] = weights.map((wRow) =>
    Array.from({ length: dv }, (_, col) =>
      wRow.reduce((acc, weight, j) => acc + weight * V[j][col], 0),
    ),
  );
  return { weights, output };
}

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export function computeIoU(a: BBox, b: BBox): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const interW = Math.max(0, ix2 - ix1);
  const interH = Math.max(0, iy2 - iy1);
  const inter = interW * interH;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union <= 0 ? 0 : inter / union;
}

export function computeTfIdf(docs: string[]): { vocab: string[]; idf: number[]; matrix: number[][] } {
  if (docs.length === 0) return { vocab: [], idf: [], matrix: [] };
  const tokenized = docs.map((d) =>
    d
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean),
  );
  const vocab = Array.from(new Set(tokenized.flat())).sort();
  if (vocab.length === 0) {
    return { vocab: [], idf: [], matrix: docs.map(() => []) };
  }
  // The rule of the lesson "Bag of Words và TF-IDF" and of scikit-learn's TfidfVectorizer defaults:
  // tf is the raw count, idf = ln((1 + N) / (1 + df)) + 1, then each row is divided by its length (L2).
  const nDocs = docs.length;
  const idf = vocab.map((term) => {
    const df = tokenized.filter((docToks) => docToks.includes(term)).length;
    return Math.log((1 + nDocs) / (1 + df)) + 1;
  });
  const matrix = tokenized.map((tokens) => {
    const raw = vocab.map((term, j) => tokens.filter((t) => t === term).length * idf[j]);
    const norm = Math.hypot(...raw);
    return norm > 0 ? raw.map((v) => v / norm) : raw;
  });
  return { vocab, idf, matrix };
}

export interface CorpusBpeResult {
  merges: [string, string][];
  tokens: string[];
}

export function trainCorpusBpe(
  corpusCounts: Record<string, number>,
  numMerges: number,
): [string, string][] {
  const wordSymbols = new Map<string, { syms: string[]; freq: number }>();
  for (const [word, freq] of Object.entries(corpusCounts)) {
    const clean = word.trim();
    if (!clean || freq <= 0) continue;
    wordSymbols.set(clean, { syms: [...clean.split(''), '</w>'], freq });
  }
  const merges: [string, string][] = [];
  const safeMerges = Math.max(0, Math.round(numMerges));

  for (let m = 0; m < safeMerges; m += 1) {
    const pairCounts = new Map<string, number>();
    for (const { syms, freq } of wordSymbols.values()) {
      for (let i = 0; i < syms.length - 1; i += 1) {
        const key = `${syms[i]}|||${syms[i + 1]}`;
        pairCounts.set(key, (pairCounts.get(key) ?? 0) + freq);
      }
    }
    if (pairCounts.size === 0) break;
    let bestPair = '';
    let bestCount = -1;
    for (const [k, c] of pairCounts.entries()) {
      if (c > bestCount || (c === bestCount && k < bestPair)) {
        bestCount = c;
        bestPair = k;
      }
    }
    if (!bestPair || bestCount <= 0) break;
    const [p0, p1] = bestPair.split('|||');
    merges.push([p0, p1]);
    for (const entry of wordSymbols.values()) {
      const merged: string[] = [];
      let i = 0;
      while (i < entry.syms.length) {
        if (i < entry.syms.length - 1 && entry.syms[i] === p0 && entry.syms[i + 1] === p1) {
          merged.push(p0 + p1);
          i += 2;
        } else {
          merged.push(entry.syms[i]);
          i += 1;
        }
      }
      entry.syms = merged;
    }
  }
  return merges;
}

export function applyBpeMerges(word: string, merges: [string, string][]): string[] {
  const clean = word.trim();
  if (!clean) return [];
  let tokens = [...clean.split(''), '</w>'];
  for (const [p0, p1] of merges) {
    const merged: string[] = [];
    let i = 0;
    while (i < tokens.length) {
      if (i < tokens.length - 1 && tokens[i] === p0 && tokens[i + 1] === p1) {
        merged.push(p0 + p1);
        i += 2;
      } else {
        merged.push(tokens[i]);
        i += 1;
      }
    }
    tokens = merged;
  }
  return tokens;
}

export function simpleBpeSteps(word: string, merges: number): string[] {
  const clean = word.trim();
  if (!clean) return [];
  const learned = trainCorpusBpe({ [clean]: 1 }, merges);
  return applyBpeMerges(clean, learned);
}
