/**
 * Small, exact models behind the LLM simulations. Everything here is deterministic and unit-tested
 * (tests/unit/llm-sims.test.ts). These are teaching toys: a real LLM is a Transformer with billions of
 * parameters, but tokenizing, picking the next token, sampling, similarity and attention work the same way.
 */

/* ---------------- Random numbers ---------------- */

/** mulberry32: tiny seeded generator so a "random" draw can be replayed. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---------------- Byte pair encoding ---------------- */

export const WORD_START = '▁';

export interface BpeMerge {
  left: string;
  right: string;
  count: number;
}

function words(text: string): string[] {
  return text.normalize('NFC').toLowerCase().split(/\s+/).filter(Boolean);
}

/** A word as symbols: code points (so "ộ" stays one symbol), the first one marked as a word start. */
function splitWord(w: string): string[] {
  const chars = Array.from(w);
  return [WORD_START + chars[0], ...chars.slice(1)];
}

/** Learn `n` merges from a corpus: always merge the most frequent adjacent pair (ties: alphabetical). */
export function trainBpe(corpus: string, n: number): BpeMerge[] {
  const freq = new Map<string, number>();
  for (const w of words(corpus)) freq.set(w, (freq.get(w) ?? 0) + 1);
  let vocab = [...freq.entries()].map(([w, c]) => ({ symbols: splitWord(w), count: c }));
  const merges: BpeMerge[] = [];
  for (let step = 0; step < n; step++) {
    const pairs = new Map<string, number>();
    for (const { symbols, count } of vocab) {
      for (let i = 0; i < symbols.length - 1; i++) {
        const key = `${symbols[i]}\u0000${symbols[i + 1]}`;
        pairs.set(key, (pairs.get(key) ?? 0) + count);
      }
    }
    let best = '';
    let bestCount = 0;
    for (const [key, c] of pairs) {
      if (c > bestCount || (c === bestCount && key < best)) {
        best = key;
        bestCount = c;
      }
    }
    if (bestCount < 2) break;
    const [left, right] = best.split('\u0000');
    merges.push({ left, right, count: bestCount });
    vocab = vocab.map(({ symbols, count }) => ({ symbols: applyMerge(symbols, left, right), count }));
  }
  return merges;
}

function applyMerge(symbols: string[], left: string, right: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < symbols.length; i++) {
    if (i < symbols.length - 1 && symbols[i] === left && symbols[i + 1] === right) {
      out.push(left + right);
      i++;
    } else out.push(symbols[i]);
  }
  return out;
}

/** Tokenize text with the first `useMerges` learned merges, in the order they were learned. */
export function bpeEncode(text: string, merges: BpeMerge[], useMerges = merges.length): string[] {
  const out: string[] = [];
  for (const w of words(text)) {
    let symbols = splitWord(w);
    for (const m of merges.slice(0, useMerges)) symbols = applyMerge(symbols, m.left, m.right);
    out.push(...symbols);
  }
  return out;
}

/** UTF-8 bytes: real byte-level tokenizers start from these, so "ộ" begins as 3 pieces. */
export function utf8Length(text: string): number {
  return new TextEncoder().encode(text.normalize('NFC')).length;
}

/* ---------------- Toy n-gram language model ---------------- */

export const END_TOKENS = new Set(['.', '?']);

export interface NgramModel {
  tri: Map<string, Map<string, number>>;
  bi: Map<string, Map<string, number>>;
  uni: Map<string, number>;
}

export function lmTokens(text: string): string[] {
  return text
    .normalize('NFC')
    .toLowerCase()
    .replace(/([.,?])/g, ' $1 ')
    .split(/\s+/)
    .filter(Boolean);
}

function bump(m: Map<string, Map<string, number>>, key: string, next: string) {
  const inner = m.get(key) ?? new Map<string, number>();
  inner.set(next, (inner.get(next) ?? 0) + 1);
  m.set(key, inner);
}

/** Count which word follows each pair and each single word in the training sentences. */
export function trainNgram(sentences: string[]): NgramModel {
  const model: NgramModel = { tri: new Map(), bi: new Map(), uni: new Map() };
  for (const s of sentences) {
    const t = lmTokens(s);
    for (let i = 0; i < t.length; i++) {
      model.uni.set(t[i], (model.uni.get(t[i]) ?? 0) + 1);
      if (i >= 1) bump(model.bi, t[i - 1], t[i]);
      if (i >= 2) bump(model.tri, `${t[i - 2]} ${t[i - 1]}`, t[i]);
    }
  }
  return model;
}

export interface TokenProb {
  token: string;
  count: number;
  p: number;
}

export interface NextDistribution {
  /** How many previous words were used: 2, 1 or 0 (back-off when a context was never seen). */
  contextWords: 0 | 1 | 2;
  items: TokenProb[];
}

function toDist(counts: Map<string, number>): TokenProb[] {
  const total = [...counts.values()].reduce((a, b) => a + b, 0);
  return [...counts.entries()]
    .map(([token, count]) => ({ token, count, p: count / total }))
    .sort((a, b) => b.p - a.p || a.token.localeCompare(b.token));
}

export function nextDistribution(model: NgramModel, context: string[]): NextDistribution {
  const n = context.length;
  if (n >= 2) {
    const tri = model.tri.get(`${context[n - 2]} ${context[n - 1]}`);
    if (tri) return { contextWords: 2, items: toDist(tri) };
  }
  if (n >= 1) {
    const bi = model.bi.get(context[n - 1]);
    if (bi) return { contextWords: 1, items: toDist(bi) };
  }
  return { contextWords: 0, items: toDist(model.uni) };
}

/** Temperature T: p_i^(1/T), renormalised. Same as softmax(logit / T). T = 0 means always the top token. */
export function withTemperature(items: TokenProb[], t: number): TokenProb[] {
  if (items.length === 0) return items;
  if (t <= 0) return items.map((x, i) => ({ ...x, p: i === 0 ? 1 : 0 }));
  const logs = items.map((x) => Math.log(x.p) / t);
  const max = Math.max(...logs);
  const ex = logs.map((v) => Math.exp(v - max));
  const sum = ex.reduce((a, b) => a + b, 0);
  return items.map((x, i) => ({ ...x, p: ex[i] / sum }));
}

/** Top-p (nucleus): keep the smallest set of top tokens whose total reaches p, then renormalise. */
export function withTopP(items: TokenProb[], topP: number): TokenProb[] {
  const sorted = [...items].sort((a, b) => b.p - a.p || a.token.localeCompare(b.token));
  const kept: TokenProb[] = [];
  let cum = 0;
  for (const x of sorted) {
    kept.push(x);
    cum += x.p;
    if (cum >= topP - 1e-12) break;
  }
  const sum = kept.reduce((a, b) => a + b.p, 0);
  const keep = new Set(kept.map((x) => x.token));
  return items.map((x) => ({ ...x, p: keep.has(x.token) ? x.p / sum : 0 }));
}

/** Draw one token: walk the cumulative probabilities until passing u in [0, 1). */
export function sampleToken(items: TokenProb[], u: number): string {
  let cum = 0;
  for (const x of items) {
    cum += x.p;
    if (u < cum) return x.token;
  }
  return [...items].reverse().find((x) => x.p > 0)?.token ?? items[0].token;
}

export interface GenerateOptions {
  temperature: number;
  topP: number;
  maxTokens: number;
  seed: number;
}

/** Generate until an end token or maxTokens, returning only the new tokens. */
export function generate(model: NgramModel, prompt: string[], opt: GenerateOptions): string[] {
  const rand = rng(opt.seed);
  const ctx = [...prompt];
  const out: string[] = [];
  for (let i = 0; i < opt.maxTokens; i++) {
    const dist = withTopP(withTemperature(nextDistribution(model, ctx).items, opt.temperature), opt.topP);
    const tok = sampleToken(dist, rand());
    out.push(tok);
    ctx.push(tok);
    if (END_TOKENS.has(tok)) break;
  }
  return out;
}

export function joinTokens(tokens: string[]): string {
  return tokens.join(' ').replace(/ ([.,?])/g, '$1');
}

/* ---------------- Vectors ---------------- */

export function dot(a: number[], b: number[]): number {
  return a.reduce((s, v, i) => s + v * b[i], 0);
}

export function norm(a: number[]): number {
  return Math.sqrt(dot(a, a));
}

export function cosine(a: number[], b: number[]): number {
  const d = norm(a) * norm(b);
  return d === 0 ? 0 : dot(a, b) / d;
}

export function softmax(xs: number[]): number[] {
  const max = Math.max(...xs);
  const ex = xs.map((x) => Math.exp(x - max));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / s);
}

/**
 * Causal attention weights for one query position: softmax(q · k_j / sqrt(d)) over positions j <= i.
 * Later positions get weight 0: a token in a text-generating model only looks back.
 */
export function causalAttention(queries: number[][], keys: number[][], i: number): number[] {
  const d = queries[i].length;
  const scores = keys.slice(0, i + 1).map((k) => dot(queries[i], k) / Math.sqrt(d));
  const w = softmax(scores);
  return keys.map((_, j) => (j <= i ? w[j] : 0));
}

/* ---------------- Keyword retrieval (TF-IDF) ---------------- */

export function syllables(text: string): string[] {
  return text
    .normalize('NFC')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

export interface ScoredDoc {
  index: number;
  score: number;
  matched: string[];
}

/** Rank documents by cosine similarity of TF-IDF vectors (idf = ln(N / df) + 1), ignoring stopwords. */
export function tfidfRank(docs: string[], query: string, stopwords: Set<string> = new Set()): ScoredDoc[] {
  const content = (text: string) => syllables(text).filter((t) => !stopwords.has(t));
  const docTokens = docs.map(content);
  const n = docs.length;
  const df = new Map<string, number>();
  for (const toks of docTokens) for (const t of new Set(toks)) df.set(t, (df.get(t) ?? 0) + 1);
  const idf = (t: string) => Math.log(n / (df.get(t) ?? n)) + 1;
  const vec = (toks: string[]) => {
    const tf = new Map<string, number>();
    for (const t of toks) tf.set(t, (tf.get(t) ?? 0) + 1);
    const v = new Map<string, number>();
    for (const [t, c] of tf) if (df.has(t)) v.set(t, c * idf(t));
    return v;
  };
  const q = vec(content(query));
  const qNorm = Math.sqrt([...q.values()].reduce((s, x) => s + x * x, 0));
  return docTokens
    .map((toks, index) => {
      const d = vec(toks);
      let s = 0;
      const matched: string[] = [];
      for (const [t, w] of q) {
        const dw = d.get(t);
        if (dw) {
          s += w * dw;
          matched.push(t);
        }
      }
      const dNorm = Math.sqrt([...d.values()].reduce((a, x) => a + x * x, 0));
      return { index, score: qNorm && dNorm ? s / (qNorm * dNorm) : 0, matched };
    })
    .sort((a, b) => b.score - a.score || a.index - b.index);
}
