import React, { useMemo, useState } from 'react';
import { NGRAM_PROMPTS, NGRAM_SENTENCES } from './data/llmData';
import {
  END_TOKENS,
  generate,
  joinTokens,
  lmTokens,
  nextDistribution,
  rng,
  sampleToken,
  trainNgram,
  withTemperature,
  withTopP,
} from './math/llm';
import { Seg, SimFrame, Slider, fmt } from './ui';
import type { SimProps } from './registry';

const model = trainNgram(NGRAM_SENTENCES);
const CONTEXT_LABEL = ['không dựa vào từ nào (đếm cả kho)', 'dựa vào 1 từ cuối', 'dựa vào 2 từ cuối'];

const NextToken: React.FC<SimProps> = ({ params }) => {
  const controls = params.controls === true;
  const [promptIdx, setPromptIdx] = useState(0);
  const [out, setOut] = useState<string[]>([]);
  const [temperature, setTemperature] = useState(1);
  const [topP, setTopP] = useState(1);
  const [draws, setDraws] = useState(0);
  const [batch, setBatch] = useState<{ text: string; n: number }[] | null>(null);

  const prompt = useMemo(() => lmTokens(NGRAM_PROMPTS[promptIdx]), [promptIdx]);
  const context = [...prompt, ...out];
  const finished = out.length > 0 && END_TOKENS.has(out[out.length - 1]);
  const raw = nextDistribution(model, context);
  const shaped = withTopP(withTemperature(raw.items, temperature), topP);

  const reset = (idx = promptIdx) => {
    setPromptIdx(idx);
    setOut([]);
    setBatch(null);
  };
  const pickTop = () => setOut((o) => [...o, [...shaped].sort((a, b) => b.p - a.p)[0].token]);
  const pickRandom = () => {
    const u = rng(1000 + draws)();
    setDraws((d) => d + 1);
    setOut((o) => [...o, sampleToken(shaped, u)]);
  };
  const runBatch = () => {
    const counts = new Map<string, number>();
    for (let seed = 1; seed <= 20; seed++) {
      const text = joinTokens(generate(model, prompt, { temperature, topP, maxTokens: 12, seed }));
      counts.set(text, (counts.get(text) ?? 0) + 1);
    }
    setBatch([...counts.entries()].map(([text, n]) => ({ text, n })).sort((a, b) => b.n - a.n));
  };

  const maxP = Math.max(...shaped.map((x) => x.p), 0.0001);

  return (
    <SimFrame
      title="Đoán token tiếp theo"
      caption={
        <>
          Mô phỏng: mô hình đồ chơi chỉ đếm xem từ nào hay đi sau hai từ cuối trong 22 câu mẫu. LLM thật nhìn cả đoạn văn và có hàng tỉ tham
          số, nhưng vòng lặp thì giống hệt: tính xác suất cho token kế tiếp, chọn một, nối vào, làm lại.
        </>
      }
    >
      <div className="sim-controls">
        <Seg
          label="Câu mở đầu"
          value={String(promptIdx)}
          options={NGRAM_PROMPTS.map((p, i) => ({ value: String(i), label: p }))}
          onChange={(v) => reset(Number(v))}
        />
      </div>
      {controls && (
        <div className="sim-controls mt-3">
          <Slider label="Temperature" value={temperature} min={0} max={2} step={0.1} onChange={(v) => { setTemperature(v); setBatch(null); }} />
          <Slider label="Top-p" value={topP} min={0.1} max={1} step={0.05} onChange={(v) => { setTopP(v); setBatch(null); }} />
        </div>
      )}

      <p
        className="m-0 mt-4 rounded-lg bg-[var(--bg-subtle)] px-3 py-2.5 font-[family-name:var(--font-reading)] text-[1.05rem] leading-relaxed"
        aria-live="polite"
      >
        <span className="text-[var(--text-secondary)]">{joinTokens(prompt)}</span>
        {out.length > 0 && <span className="font-semibold text-[var(--accent)]"> {joinTokens(out)}</span>}
        {!finished && <span className="ml-1 inline-block h-4 w-[2px] translate-y-0.5 bg-[var(--accent)]" aria-hidden="true" />}
      </p>

      {!finished ? (
        <>
          <p className="sim-label mt-4">
            Xác suất cho token tiếp theo, {CONTEXT_LABEL[raw.contextWords]}
          </p>
          <ul className="m-0 list-none space-y-1 p-0">
            {shaped.map((x) => (
              <li key={x.token} className="grid grid-cols-[5.5rem_1fr_3.2rem] items-center gap-2 text-[0.85rem]">
                <span className="truncate font-[family-name:var(--font-mono)]">{x.token}</span>
                <span className="h-3 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                  <span
                    className="block h-full rounded-full"
                    style={{ width: `${(x.p / maxP) * 100}%`, background: x.p > 0 ? 'var(--data-1)' : 'transparent' }}
                  />
                </span>
                <span className="sim-num text-right text-[var(--text-secondary)]">{x.p > 0 ? `${fmt(x.p * 100, 1)}%` : 'bị loại'}</span>
              </li>
            ))}
          </ul>
          <div className="mt-3 flex flex-wrap gap-2">
            <button type="button" className="sim-btn primary" onClick={pickRandom}>
              Bốc thăm theo xác suất
            </button>
            <button type="button" className="sim-btn" onClick={pickTop}>
              Lấy token cao nhất
            </button>
            <button type="button" className="sim-btn" onClick={() => reset()} disabled={out.length === 0}>
              Làm lại
            </button>
          </div>
        </>
      ) : (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-[0.85rem] text-[var(--text-secondary)]">Gặp dấu kết câu, mô hình dừng.</span>
          <button type="button" className="sim-btn" onClick={() => reset()}>
            Làm lại
          </button>
        </div>
      )}

      {controls && (
        <div className="mt-5 border-t border-[var(--border-color)] pt-4">
          <button type="button" className="sim-btn" onClick={runBatch}>
            Cho mô hình viết tiếp 20 lần với cài đặt này
          </button>
          {batch && (
            <ul className="m-0 mt-3 list-none space-y-1 p-0 text-[0.85rem]">
              {batch.map((b) => (
                <li key={b.text} className="flex justify-between gap-3">
                  <span>
                    <span className="text-[var(--text-muted)]">{joinTokens(prompt)}</span> {b.text}
                  </span>
                  <span className="sim-num shrink-0 text-[var(--text-muted)]">{b.n} lần</span>
                </li>
              ))}
              <li className="pt-1 text-[0.8rem] text-[var(--text-muted)]">{batch.length} câu khác nhau trong 20 lần.</li>
            </ul>
          )}
        </div>
      )}
    </SimFrame>
  );
};

export default NextToken;
