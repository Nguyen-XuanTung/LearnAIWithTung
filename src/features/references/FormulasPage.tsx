import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { curriculum, loadFormulas } from '../../lib/contentLoader';
import type { FormulaRef } from '../../types/curriculum';
import { MarkdownView, RichText } from '../lesson-reader/MarkdownView';

export const FormulasPage: React.FC = () => {
  const [formulas, setFormulas] = useState<FormulaRef[]>([]);
  const [courseFilter, setCourseFilter] = useState('all');

  useEffect(() => {
    void loadFormulas().then(setFormulas);
  }, []);

  const filtered = useMemo(
    () => (courseFilter === 'all' ? formulas : formulas.filter((f) => f.course === courseFilter)),
    [formulas, courseFilter],
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Tổng hợp công thức trọng tâm</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Mỗi công thức đi kèm giải thích ký hiệu, ngữ cảnh áp dụng và giả định toán học.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => setCourseFilter('all')}
          className={`rounded-full border px-3 py-1 text-xs font-medium ${
            courseFilter === 'all'
              ? 'border-[var(--accent)] bg-[var(--accent)] text-[var(--on-accent)]'
              : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
          }`}
        >
          Tất cả môn
        </button>
        {curriculum.courses.map((c) => (
          <button
            key={c.id}
            type="button"
            onClick={() => setCourseFilter(c.id)}
            className={`rounded-full border px-3 py-1 text-xs font-medium ${
              courseFilter === c.id
                ? 'border-[var(--accent)] bg-[var(--accent)] text-[var(--on-accent)]'
                : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
            }`}
          >
            {c.shortTitle}
          </button>
        ))}
      </div>

      {filtered.length === 0 ? (
        <p className="text-sm text-[var(--text-muted)]">Chưa có công thức cho mục này.</p>
      ) : (
        <div className="space-y-4">
          {filtered.map((f) => (
            <div key={f.id} className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-base font-bold m-0">{f.name}</h2>
                <Link to={`/lesson/${f.lessonId}`} className="text-xs font-semibold text-[var(--accent)] hover:underline">
                  Xem bài {f.lessonId}
                </Link>
              </div>
              <MarkdownView markdown={`$$\n${f.latex}\n$$`} />
              <div className="text-xs space-y-1">
                <p className="font-semibold m-0">Giải thích ký hiệu:</p>
                <ul className="m-0 pl-4">
                  {f.symbols.map((s, idx) => (
                    <li key={idx}>
                      <code>{s.symbol}</code>: {s.meaning}
                    </li>
                  ))}
                </ul>
                <p className="m-0 pt-1"><strong>Khi nào dùng:</strong> <RichText text={f.useCase} inline /></p>
                <p className="m-0"><strong>Giả định:</strong> <RichText text={f.assumptions} inline /></p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
