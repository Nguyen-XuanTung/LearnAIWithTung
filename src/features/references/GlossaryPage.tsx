import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { loadGlossary } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';
import type { GlossaryTerm } from '../../types/curriculum';

/** Text between backticks is code and keeps its own syntax, such as `0.01`; the rest is Vietnamese prose. */
const InlineCode: React.FC<{ text: string }> = ({ text }) => (
  <>
    {text.split(/(`[^`]+`)/).map((part, i) =>
      part.startsWith('`') && part.endsWith('`') ? (
        <code key={i} className="font-mono text-[0.95em]">
          {part.slice(1, -1)}
        </code>
      ) : (
        <React.Fragment key={i}>{part}</React.Fragment>
      ),
    )}
  </>
);

export const GlossaryPage: React.FC = () => {
  const [terms, setTerms] = useState<GlossaryTerm[]>([]);
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');

  useEffect(() => {
    void loadGlossary().then(setTerms);
  }, []);

  const categories = useMemo(
    () => ['all', ...Array.from(new Set(terms.map((t) => t.category)))],
    [terms],
  );

  const filtered = useMemo(() => {
    const q = stripVietnameseAccents(query.trim());
    return terms.filter((t) => {
      if (category !== 'all' && t.category !== category) return false;
      if (!q) return true;
      return stripVietnameseAccents(`${t.vietnamese} ${t.english} ${t.definition}`).includes(q);
    });
  }, [terms, query, category]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Từ điển thuật ngữ AI ({terms.length} mục)</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Tra cứu nhanh khái niệm tiếng Việt, tên tiếng Anh chuẩn, ví dụ ngắn và bài học liên quan.
        </p>
      </div>

      <div className="flex flex-wrap gap-3">
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Lọc thuật ngữ (ví dụ: gradient, qua khop, tokenization)..."
          className="flex-1 min-w-56 rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
        />
        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          aria-label="Lọc theo nhóm thuật ngữ"
          className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-2 text-sm"
        >
          {categories.map((c) => (
            <option key={c} value={c}>
              {c === 'all' ? 'Tất cả nhóm' : c}
            </option>
          ))}
        </select>
      </div>

      {terms.length === 0 ? (
        <p className="text-sm text-[var(--text-muted)]">Đang hoàn thiện dữ liệu từ điển.</p>
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          {filtered.map((t) => (
            <div key={t.id} className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold m-0">{t.vietnamese}</h2>
                  <p className="text-xs font-mono text-[var(--accent)] m-0">{t.english}</p>
                </div>
                <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] text-[var(--text-muted)]">
                  {t.category}
                </span>
              </div>
              <p className="mt-2 text-xs text-[var(--text-primary)]">{t.definition}</p>
              <p className="mt-1 text-xs text-[var(--text-secondary)]">
                <strong>Ví dụ:</strong> <InlineCode text={t.example} />
              </p>
              {t.relatedLessons.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {t.relatedLessons.map((lid) => (
                    <Link
                      key={lid}
                      to={`/lesson/${lid}`}
                      className="rounded border border-[var(--border-color)] px-2 py-0.5 text-[11px] text-[var(--accent)] hover:underline"
                    >
                      {lid}
                    </Link>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
