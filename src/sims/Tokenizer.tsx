import React, { useMemo, useState } from 'react';
import { BPE_CORPORA, TOKENIZER_SAMPLES } from './data/llmData';
import { WORD_START, bpeEncode, trainBpe, utf8Length } from './math/llm';
import { Seg, SimFrame, Slider } from './ui';
import type { SimProps } from './registry';

const MAX_MERGES = 60;

const Tokenizer: React.FC<SimProps> = () => {
  const [text, setText] = useState(TOKENIZER_SAMPLES[0]);
  const [corpus, setCorpus] = useState<'vi' | 'en'>('vi');
  const [n, setN] = useState(MAX_MERGES);

  const merges = useMemo(() => trainBpe(BPE_CORPORA[corpus], MAX_MERGES), [corpus]);
  const used = Math.min(n, merges.length);
  const tokens = useMemo(() => bpeEncode(text, merges, used), [text, merges, used]);
  const chars = Array.from(text.normalize('NFC').replace(/\s+/g, '')).length;

  return (
    <SimFrame
      title="Tách văn bản thành token"
      caption={
        <>
          Mô phỏng: tokenizer đồ chơi học các phép ghép (byte pair encoding) từ một đoạn văn vài chục câu. Dấu {WORD_START} đánh dấu chỗ bắt
          đầu một từ, và chữ được đổi về chữ thường cho gọn. Tokenizer thật học từ lượng văn bản lớn hơn hàng triệu lần và bắt đầu từ byte,
          nhưng cách ghép giống hệt.
        </>
      }
    >
      <div className="sim-controls">
        <Seg
          label="Tokenizer học từ"
          value={corpus}
          options={[
            { value: 'vi', label: 'Văn bản tiếng Việt' },
            { value: 'en', label: 'Văn bản tiếng Anh' },
          ]}
          onChange={setCorpus}
        />
        <Slider label="Số phép ghép đã học" value={used} min={0} max={merges.length} onChange={setN} />
      </div>

      <label className="sim-label mt-4" htmlFor="tok-input">
        Văn bản cần tách
      </label>
      <textarea
        id="tok-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={2}
        className="w-full resize-y rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-[0.95rem] text-[var(--text-primary)]"
      />
      <div className="mt-2 flex flex-wrap gap-1.5">
        {TOKENIZER_SAMPLES.map((s) => (
          <button key={s} type="button" className="sim-btn" aria-pressed={s === text} onClick={() => setText(s)}>
            {s}
          </button>
        ))}
      </div>

      <p className="sim-label mt-4">Kết quả: {tokens.length} token</p>
      <div className="flex flex-wrap gap-1" aria-label="Các token">
        {tokens.map((t, i) => (
          <span
            key={`${t}-${i}`}
            className="rounded-md px-1.5 py-0.5 font-[family-name:var(--font-mono)] text-[0.85rem] text-[var(--text-primary)]"
            style={{ background: i % 2 ? 'var(--data-2-tint)' : 'var(--data-1-tint)' }}
          >
            {t.startsWith(WORD_START) ? (
              <>
                <span className="text-[var(--text-muted)]">{WORD_START}</span>
                {t.slice(1)}
              </>
            ) : (
              t
            )}
          </span>
        ))}
      </div>

      <dl className="mt-4 grid grid-cols-3 gap-2 text-center">
        {[
          ['Token', tokens.length],
          ['Ký tự (bỏ dấu cách)', chars],
          ['Byte UTF-8', utf8Length(text)],
        ].map(([k, v]) => (
          <div key={k} className="rounded-lg bg-[var(--bg-subtle)] px-2 py-2">
            <dt className="text-[0.7rem] text-[var(--text-muted)]">{k}</dt>
            <dd className="sim-num m-0 text-[1.1rem] font-semibold">{v}</dd>
          </div>
        ))}
      </dl>

      {used > 0 && (
        <p className="m-0 mt-3 text-[0.8rem] text-[var(--text-secondary)]">
          Ba phép ghép đầu tiên:{' '}
          {merges.slice(0, 3).map((m, i) => (
            <span key={i} className="font-[family-name:var(--font-mono)]">
              {i > 0 && ', '}
              {m.left}+{m.right}
            </span>
          ))}
          . Phép ghép thứ {used}:{' '}
          <span className="font-[family-name:var(--font-mono)]">
            {merges[used - 1].left}+{merges[used - 1].right}
          </span>{' '}
          (gặp {merges[used - 1].count} lần).
        </p>
      )}
    </SimFrame>
  );
};

export default Tokenizer;
