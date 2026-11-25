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
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((s, e) => s + e, 0);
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
  return Math.floor((inputSize + 2 * padding - kernelSize) / stride) + 1;
}

export function conv2dValid(image: number[][], kernel: number[][]): number[][] {
  const h = image.length;
  const w = image[0].length;
  const kh = kernel.length;
  const kw = kernel[0].length;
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

export function scaledDotProductAttention(
  Q: number[][],
  K: number[][],
  V: number[][],
): { weights: number[][]; output: number[][] } {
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

export function computeTfIdf(docs: string[]): { vocab: string[]; matrix: number[][] } {
  const tokenized = docs.map((d) =>
    d
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean),
  );
  const vocab = Array.from(new Set(tokenized.flat())).sort();
  const nDocs = docs.length;
  const matrix = tokenized.map((tokens) => {
    const len = Math.max(1, tokens.length);
    return vocab.map((term) => {
      const tf = tokens.filter((t) => t === term).length / len;
      const df = tokenized.filter((docToks) => docToks.includes(term)).length;
      const idf = Math.log((1 + nDocs) / (1 + df)) + 1;
      return tf * idf;
    });
  });
  return { vocab, matrix };
}

export function simpleBpeSteps(word: string, merges: number): string[] {
  let tokens = [...word.split(''), '</w>'];
  for (let m = 0; m < merges; m += 1) {
    if (tokens.length <= 1) break;
    const pairCounts = new Map<string, number>();
    for (let i = 0; i < tokens.length - 1; i += 1) {
      const key = `${tokens[i]}|||${tokens[i + 1]}`;
      pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1);
    }
    let bestPair = '';
    let bestCount = -1;
    for (const [k, c] of pairCounts.entries()) {
      if (c > bestCount) {
        bestCount = c;
        bestPair = k;
      }
    }
    if (!bestPair) break;
    const [p0, p1] = bestPair.split('|||');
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
