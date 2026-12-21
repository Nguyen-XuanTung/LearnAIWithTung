import React, { useMemo, useState } from 'react';
import { RAG_DOCS, RAG_QUERIES, RAG_STOPWORDS } from './data/llmData';
import { tfidfRank } from './math/llm';
import { SimFrame, Slider, fmt } from './ui';
import type { SimProps } from './registry';

const DOCS = RAG_DOCS.map((d) => `${d.title}. ${d.text}`);

const RagPipeline: React.FC<SimProps> = () => {
  const [query, setQuery] = useState(RAG_QUERIES[0]);
  const [k, setK] = useState(2);
  const ranked = useMemo(() => tfidfRank(DOCS, query, RAG_STOPWORDS), [query]);
  const picked = ranked.slice(0, k).filter((r) => r.score > 0);

  const prompt = [
    'Bạn là trợ lý của phòng đào tạo. Chỉ trả lời dựa trên các đoạn tài liệu dưới đây.',
    'Nếu tài liệu không có thông tin, hãy nói là không tìm thấy.',
    '',
    ...(picked.length
      ? picked.map((r) => `<tai_lieu muc="${RAG_DOCS[r.index].title}">\n${RAG_DOCS[r.index].text}\n</tai_lieu>`)
      : ['(không tìm được đoạn nào liên quan)']),
    '',
    `Câu hỏi: ${query}`,
  ].join('\n');

  return (
    <SimFrame
      title="Từ câu hỏi tới prompt có tài liệu"
      caption={
        <>
          Mô phỏng: sổ tay của một trường giả định, sáu đoạn. Tìm kiếm ở đây so khớp từ khóa (TF-IDF, bỏ qua các từ quá phổ biến), tính thật
          trên trình duyệt. Bước gửi prompt cho LLM không chạy ở đây.
        </>
      }
    >
      <p className="sim-label">1. Câu hỏi</p>
      <input
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        aria-label="Câu hỏi"
        className="w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-[0.95rem]"
      />
      <div className="mt-2 flex flex-wrap gap-1.5">
        {RAG_QUERIES.map((q) => (
          <button key={q} type="button" className="sim-btn" aria-pressed={q === query} onClick={() => setQuery(q)}>
            {q}
          </button>
        ))}
      </div>

      <div className="mt-5 flex flex-wrap items-end justify-between gap-3">
        <p className="sim-label m-0">2. Tìm các đoạn liên quan</p>
        <div className="w-44">
          <Slider label="Lấy bao nhiêu đoạn (top-k)" value={k} min={1} max={4} onChange={setK} />
        </div>
      </div>
      <ol className="m-0 list-none space-y-1.5 p-0">
        {ranked.map((r, i) => {
          const chosen = i < k && r.score > 0;
          return (
            <li
              key={r.index}
              className={`rounded-lg border px-3 py-2 text-[0.85rem] ${
                chosen ? 'border-[var(--accent)] bg-[var(--accent-soft)]' : 'border-[var(--border-color)]'
              }`}
            >
              <span className="flex items-baseline justify-between gap-3">
                <span className="font-semibold">{RAG_DOCS[r.index].title}</span>
                <span className="sim-num shrink-0 text-[var(--text-secondary)]">điểm {fmt(r.score, 2)}</span>
              </span>
              {r.matched.length > 0 && (
                <span className="mt-0.5 block text-[0.78rem] text-[var(--text-muted)]">Trùng từ: {r.matched.join(', ')}</span>
              )}
            </li>
          );
        })}
      </ol>
      {picked.length === 0 && (
        <p className="m-0 mt-2 text-[0.85rem] text-[var(--warning)]">
          Không đoạn nào có từ trùng với câu hỏi. Có thể tài liệu không nói về chuyện này, hoặc câu hỏi dùng từ khác với tài liệu.
        </p>
      )}

      <p className="sim-label mt-5">3. Prompt gửi cho mô hình</p>
      <pre className="m-0 max-h-72 overflow-auto whitespace-pre-wrap rounded-lg bg-[var(--bg-subtle)] p-3 text-[0.78rem] leading-relaxed">{prompt}</pre>
    </SimFrame>
  );
};

export default RagPipeline;
