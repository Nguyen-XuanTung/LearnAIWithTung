import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { CodeBlock } from '../../components/code/CodeBlock';
import { loadAlgorithms, loadIslpSupplementary, type IslpSupplementaryData } from '../../lib/contentLoader';
import type { AlgorithmRef } from '../../types/curriculum';
import { RichText } from '../lesson-reader/MarkdownView';

const CATEGORIES: { id: string; label: string }[] = [
  { id: 'all', label: 'Tất cả' },
  { id: 'regression', label: 'Regression' },
  { id: 'classification', label: 'Classification' },
  { id: 'clustering', label: 'Clustering' },
  { id: 'dimensionality-reduction', label: 'Dimensionality reduction' },
  { id: 'neural-networks', label: 'Neural networks' },
  { id: 'computer-vision', label: 'Computer Vision' },
  { id: 'nlp', label: 'NLP' },
];

export const AlgorithmsPage: React.FC = () => {
  const [items, setItems] = useState<AlgorithmRef[]>([]);
  const [islpSupp, setIslpSupp] = useState<IslpSupplementaryData | null>(null);
  const [filter, setFilter] = useState('all');

  useEffect(() => {
    void loadAlgorithms().then(setItems);
    void loadIslpSupplementary().then(setIslpSupp);
  }, []);

  const filtered = useMemo(
    () => (filter === 'all' ? items : items.filter((a) => a.category === filter)),
    [items, filter],
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Thư viện tra cứu thuật toán</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Bảng đối chiếu nhanh giả định, siêu tham số, điểm mạnh, giới hạn và code tối thiểu của từng thuật toán.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {CATEGORIES.map((c) => (
          <button
            key={c.id}
            type="button"
            onClick={() => setFilter(c.id)}
            className={`rounded-full border px-3 py-1 text-xs font-medium ${
              filter === c.id
                ? 'border-[var(--accent)] bg-[var(--accent)] text-[var(--on-accent)]'
                : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
            }`}
          >
            {c.label}
          </button>
        ))}
      </div>

      {filtered.length === 0 ? (
        <p className="text-sm text-[var(--text-muted)]">Chưa có dữ liệu thuật toán cho nhóm này.</p>
      ) : (
        <div className="space-y-4">
          {filtered.map((alg) => (
            <article key={alg.id} className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-lg font-bold m-0">
                    {alg.name} ({alg.vietnameseName})
                  </h2>
                  <p className="text-xs text-[var(--text-muted)] m-0">
                    Bài toán: {alg.problemType} | I/O: {alg.typicalIO}
                  </p>
                </div>
                <Link
                  to={`/lesson/${alg.lessonId}`}
                  className="rounded-lg bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-semibold text-[var(--accent)] hover:underline"
                >
                  Học bài đầy đủ ({alg.lessonId})
                </Link>
              </div>
              <RichText text={alg.coreIdea} className="text-sm m-0" />
              {alg.keyFormula && (
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-3 py-2 text-sm">
                  <RichText text={alg.keyFormula} />
                </div>
              )}
              <div className="grid gap-3 sm:grid-cols-2 text-xs">
                <div>
                  <p className="font-semibold m-0 mb-1">Giả định &amp; Siêu tham số:</p>
                  <ul className="m-0 pl-4 space-y-0.5">
                    {alg.assumptions.map((x, i) => <li key={i}>{x}</li>)}
                    <li><strong>Siêu tham số:</strong> {alg.hyperparameters.join(', ')}</li>
                  </ul>
                </div>
                <div>
                  <p className="font-semibold m-0 mb-1">Điểm mạnh &amp; Giới hạn:</p>
                  <ul className="m-0 pl-4 space-y-0.5">
                    {alg.strengths.map((x, i) => <li key={`s-${i}`}>+ {x}</li>)}
                    {alg.limitations.map((x, i) => <li key={`l-${i}`}>- {x}</li>)}
                  </ul>
                </div>
              </div>
              <CodeBlock
                code={alg.minimalCode}
                language="python"
                title={`Code tối thiểu: ${alg.name}`}
              />
            </article>
          ))}
        </div>
      )}

      {islpSupp && (
        <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-3">
          <h2 className="text-lg font-bold m-0">{islpSupp.title}</h2>
          <p className="text-xs text-[var(--text-secondary)] m-0">{islpSupp.description}</p>
          <div className="grid gap-3 md:grid-cols-2">
            {islpSupp.topics.map((t) => (
              <div key={t.id} className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] p-3 text-xs">
                <h3 className="font-bold text-sm m-0 mb-1">{t.title}</h3>
                <RichText text={t.summary} className="m-0 text-[var(--text-primary)]" />
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
};
