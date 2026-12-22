import { describe, expect, it } from 'vitest';
import {
  ATTENTION_KEYS,
  ATTENTION_QUERIES,
  ATTENTION_TOKENS,
  BPE_CORPORA,
  EMBEDDING_POINTS,
  EMBEDDING_QUERIES,
  NGRAM_SENTENCES,
  RAG_DOCS,
  RAG_STOPWORDS,
} from '../../src/sims/data/llmData';
import {
  bpeEncode,
  causalAttention,
  cosine,
  generate,
  lmTokens,
  nextDistribution,
  sampleToken,
  tfidfRank,
  trainBpe,
  trainNgram,
  utf8Length,
  withTemperature,
  withTopP,
} from '../../src/sims/math/llm';

describe('byte pair encoding', () => {
  it('merges the most frequent pair first, by hand', () => {
    const merges = trainBpe('ab ab ab ac', 5);
    expect(merges).toEqual([{ left: '▁a', right: 'b', count: 3 }]);
    expect(bpeEncode('ab ac', merges)).toEqual(['▁ab', '▁a', 'c']);
    expect(bpeEncode('ab ac', merges, 0)).toEqual(['▁a', 'b', '▁a', 'c']);
  });

  it('keeps a Vietnamese letter as one symbol but counts its UTF-8 bytes', () => {
    expect(bpeEncode('ộ', [], 0)).toEqual(['▁ộ']);
    expect(utf8Length('ộ')).toBe(3);
    expect(utf8Length('o')).toBe(1);
  });

  it('a tokenizer trained on Vietnamese needs fewer tokens for Vietnamese text', () => {
    const text = 'mô hình ngôn ngữ học từ dữ liệu';
    const vi = bpeEncode(text, trainBpe(BPE_CORPORA.vi, 60));
    const en = bpeEncode(text, trainBpe(BPE_CORPORA.en, 60));
    expect(vi.length).toBeLessThan(en.length);
  });

  it('gives the token counts drawn in the llm-03 figure (scripts/figlib/llm.py, bpe_curve_fig)', () => {
    const steps = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60];
    const vi = trainBpe(BPE_CORPORA.vi, 60);
    const en = trainBpe(BPE_CORPORA.en, 60);
    const curve = (text: string, merges: ReturnType<typeof trainBpe>) =>
      steps.map((k) => bpeEncode(text, merges, k).length);
    expect(curve('mô hình ngôn ngữ học từ dữ liệu', vi)).toEqual([24, 18, 13, 11, 9, 9, 9, 9, 9, 9, 9, 9, 9]);
    expect(curve('mô hình ngôn ngữ học từ dữ liệu', en)).toEqual(Array(13).fill(24));
    expect(curve('the model learns from data', vi)).toEqual([22, 22, 22, 21, 20, 17, 13, 13, 13, 12, 10, 10, 10]);
    expect(curve('the model learns from data', en)).toEqual([22, 17, 14, 11, 11, 11, 9, 9, 9, 9, 9, 9, 9]);
  });
});

describe('toy next-word model', () => {
  const model = trainNgram(NGRAM_SENTENCES);

  it('counts what follows "tôi học"', () => {
    const d = nextDistribution(model, lmTokens('hôm nay tôi học'));
    expect(d.contextWords).toBe(2);
    expect(d.items.map((x) => [x.token, x.count])).toEqual([
      ['ai', 5],
      ['python', 3],
      ['toán', 2],
      ['bơi', 1],
      ['tiếng', 1],
    ]);
    expect(d.items[0].p).toBeCloseTo(5 / 12, 12);
  });

  it('temperature 0,5 squares the probabilities: 25, 9, 4, 1, 1 out of 40', () => {
    const t = withTemperature(nextDistribution(model, lmTokens('tôi học')).items, 0.5);
    expect(t.map((x) => x.p)).toEqual([25 / 40, 9 / 40, 4 / 40, 1 / 40, 1 / 40].map((v) => expect.closeTo(v, 12)));
  });

  it('temperature 0 always takes the top word; top-p 0,8 keeps ai, python, toán', () => {
    const items = nextDistribution(model, lmTokens('tôi học')).items;
    expect(withTemperature(items, 0).map((x) => x.p)).toEqual([1, 0, 0, 0, 0]);
    const p = withTopP(items, 0.8);
    expect(p.filter((x) => x.p > 0).map((x) => x.token)).toEqual(['ai', 'python', 'toán']);
    expect(p[0].p).toBeCloseTo(0.5, 12);
  });

  it('sampling walks the cumulative probabilities', () => {
    const items = nextDistribution(model, lmTokens('tôi học')).items;
    expect(sampleToken(items, 0)).toBe('ai');
    expect(sampleToken(items, 5 / 12 + 0.01)).toBe('python');
    expect(sampleToken(items, 0.999)).toBe('tiếng');
  });

  it('backs off to one word of context for an unseen pair', () => {
    expect(nextDistribution(model, lmTokens('bạn ơi học')).contextWords).toBe(1);
  });

  it('generation is reproducible from the seed and stops at the end of a sentence', () => {
    const opt = { temperature: 1, topP: 1, maxTokens: 12, seed: 3 };
    const a = generate(model, lmTokens('hôm nay tôi học'), opt);
    expect(generate(model, lmTokens('hôm nay tôi học'), opt)).toEqual(a);
    expect(['.', '?']).toContain(a.at(-1));
  });
});

describe('vectors and attention', () => {
  it('cosine ignores length, only direction counts', () => {
    expect(cosine([1, 0], [5, 0])).toBe(1);
    expect(cosine([1, 0], [0, 3])).toBe(0);
  });

  it('each toy query is closest to its own group', () => {
    const best = (q: [number, number]) =>
      [...EMBEDDING_POINTS].sort((a, b) => cosine(q, b.v) - cosine(q, a.v))[0].group;
    expect(best(EMBEDDING_QUERIES[0].v)).toBe('animal');
    expect(best(EMBEDDING_QUERIES[1].v)).toBe('food');
    expect(best(EMBEDDING_QUERIES[3].v)).toBe('vehicle');
  });

  const run = (last: string) => {
    const toks = [...ATTENTION_TOKENS, last];
    return { toks, w: causalAttention(toks.map((t) => ATTENTION_QUERIES[t]), toks.map((t) => ATTENTION_KEYS[t]), toks.length - 1) };
  };

  it('weights sum to 1 and never look ahead', () => {
    const toks = [...ATTENTION_TOKENS, 'no'];
    const w = causalAttention(toks.map((t) => ATTENTION_QUERIES[t]), toks.map((t) => ATTENTION_KEYS[t]), 3);
    expect(w.slice(0, 4).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(w.slice(4)).toEqual([0, 0, 0, 0]);
  });

  it('"no" (full) looks at mèo, "ươn" (spoiled) looks at cá', () => {
    const a = run('no');
    const b = run('ươn');
    expect(a.toks[a.w.indexOf(Math.max(...a.w))]).toBe('mèo');
    expect(b.toks[b.w.indexOf(Math.max(...b.w))]).toBe('cá');
  });

  it('"nó" alone cannot decide yet: mèo and cá get similar weight', () => {
    const toks = ATTENTION_TOKENS;
    const w = causalAttention(toks.map((t) => ATTENTION_QUERIES[t]), toks.map((t) => ATTENTION_KEYS[t]), toks.length - 1);
    expect(Math.abs(w[1] - w[4])).toBeLessThan(0.1);
  });
});

describe('keyword retrieval', () => {
  const docs = RAG_DOCS.map((d) => `${d.title}. ${d.text}`);

  it('finds the right handbook section for plain questions', () => {
    expect(tfidfRank(docs, 'Điểm dưới bao nhiêu thì phải thi lại?', RAG_STOPWORDS)[0].index).toBe(0);
    expect(tfidfRank(docs, 'Cần điểm trung bình bao nhiêu để được học bổng?', RAG_STOPWORDS)[0].index).toBe(1);
    expect(tfidfRank(docs, 'Chủ nhật thư viện có mở cửa không?', RAG_STOPWORDS)[0].index).toBe(4);
  });

  it('gives the scores quoted in app-08 and drawn by scripts/figlib/app.py (rag-scores)', () => {
    const exam = tfidfRank(docs, 'Điểm dưới bao nhiêu thì phải thi lại?', RAG_STOPWORDS);
    expect(exam[0].score).toBeCloseTo(0.7559, 4);
    expect(exam[1].index).toBe(1);
    expect(exam[1].score).toBeCloseTo(0.1818, 4);
    expect(exam[1].matched).toEqual(['điểm', 'dưới']);
    const grant = tfidfRank(docs, 'Cần điểm trung bình bao nhiêu để được học bổng?', RAG_STOPWORDS);
    expect(grant[0].score).toBeCloseTo(0.6229, 4);
    expect(grant[1].index).toBe(0);
    expect(grant[1].score).toBeCloseTo(0.1513, 4);
  });

  it('finds nothing when the words differ ("rớt môn") or the topic is absent', () => {
    expect(tfidfRank(docs, 'Rớt môn thì làm sao?', RAG_STOPWORDS)[0].score).toBe(0);
    expect(tfidfRank(docs, 'Thủ đô của Pháp là gì?', RAG_STOPWORDS)[0].score).toBe(0);
  });
});
