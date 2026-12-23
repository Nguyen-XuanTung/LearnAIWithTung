import React, { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronRight, Code2, Search } from 'lucide-react';
import { CodeBlock } from '../../components/code/CodeBlock';
import { loadCodeReadingLabs } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';
import type { CodeReadingLab, Difficulty } from '../../types/curriculum';

export const CodeReadingLabPage: React.FC = () => {
  const [labs, setLabs] = useState<CodeReadingLab[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState('');
  const [difficulty, setDifficulty] = useState<'all' | Difficulty>('all');
  const [onlyBugs, setOnlyBugs] = useState(false);
  const [selectedId, setSelectedId] = useState<string>('');
  const [openAnswers, setOpenAnswers] = useState<Record<string, boolean>>({});

  useEffect(() => {
    loadCodeReadingLabs().then((data) => {
      setLabs(data);
      if (data.length > 0) setSelectedId(data[0].id);
      setLoading(false);
    });
  }, []);

  const filtered = useMemo(() => {
    const q = stripVietnameseAccents(query.trim());
    return labs.filter((lab) => {
      if (difficulty !== 'all' && lab.difficulty !== difficulty) return false;
      if (onlyBugs && !lab.hasIntentionalBug) return false;
      if (!q) return true;
      const blob = stripVietnameseAccents(
        `${lab.id} ${lab.title} ${lab.englishTitle} ${lab.scenario} ${lab.tags.join(' ')}`,
      );
      return blob.includes(q);
    });
  }, [labs, difficulty, onlyBugs, query]);

  const activeLab = filtered.find((l) => l.id === selectedId) ?? filtered[0] ?? null;

  const toggleAnswer = (key: string) => {
    setOpenAnswers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="space-y-6">
      <header className="rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--accent)] mb-2">
          <Code2 className="h-4 w-4" />
          Applied AI Hub 3
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold m-0">
          Phòng Luyện Đọc và Kiểm Chứng Code AI ({labs.length || 16} bài lab)
        </h1>
        <p className="mt-2 text-sm text-[var(--text-secondary)] max-w-3xl">
          Luyện kỹ năng đọc code do đồng đội hoặc AI coding agent viết: nhận diện mục đích từng khối lệnh,
          phát hiện lỗi data leakage, rò rỉ shape tensor hoặc metric sai trước khi chạy production.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-56">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-muted)]" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm lab đọc code (Pipeline, PyTorch, SMOTE, TimeSeries, FastAPI...)"
              aria-label="Tìm kiếm Code Reading Lab"
              className="w-full rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] py-2 pl-9 pr-3 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {(['all', 'beginner', 'intermediate', 'advanced'] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => setDifficulty(lvl)}
                className={`rounded-lg px-2.5 py-1.5 font-medium capitalize ${
                  difficulty === lvl
                    ? 'bg-[var(--accent)] text-[var(--on-accent)]'
                    : 'border border-[var(--border-color)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]'
                }`}
              >
                {lvl === 'all' ? 'Mọi cấp độ' : lvl}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setOnlyBugs((v) => !v)}
              className={`rounded-lg border px-2.5 py-1.5 font-medium ${
                onlyBugs
                  ? 'border-[var(--warning)] bg-[var(--warning-soft)] text-[var(--warning)]'
                  : 'border-[var(--border-color)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]'
              }`}
            >
              Chỉ lab có bug cố ý
            </button>
          </div>
        </div>
      </header>

      {loading ? (
        <div className="py-12 text-center text-sm text-[var(--text-muted)]">Đang tải Code Reading Labs...</div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-6 text-center text-sm text-[var(--text-secondary)]">
          Không tìm thấy bài lab đọc code phù hợp.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
          <div className="min-w-0 lg:col-span-4 space-y-2">
            {filtered.map((lab) => {
              const selected = activeLab?.id === lab.id;
              return (
                <button
                  key={lab.id}
                  type="button"
                  onClick={() => setSelectedId(lab.id)}
                  className={`w-full min-w-0 overflow-hidden rounded-xl border p-3.5 text-left transition ${
                    selected
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-color)] bg-[var(--bg-surface)] hover:border-[var(--accent)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-mono uppercase text-[var(--text-muted)]">{lab.id}</span>
                    <div className="flex items-center gap-1.5">
                      {lab.hasIntentionalBug && (
                        <span className="rounded bg-[var(--warning-soft)] px-1.5 py-0.5 font-medium text-[var(--warning)]">
                          Có lỗi tinh vi
                        </span>
                      )}
                      <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 capitalize text-[var(--text-secondary)]">
                        {lab.difficulty}
                      </span>
                    </div>
                  </div>
                  <p className="mt-1 font-semibold text-sm text-[var(--text-primary)] m-0">{lab.title}</p>
                </button>
              );
            })}
          </div>

          {activeLab && (
            <section className="lg:col-span-8 min-w-0 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="border-b border-[var(--border-color)] pb-3 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
                  <span className="font-mono uppercase">{activeLab.id}</span>
                  <span>/</span>
                  <span className="capitalize">{activeLab.difficulty}</span>
                </div>
                <h2 className="text-xl font-bold m-0">{activeLab.title}</h2>
                <p className="text-xs text-[var(--text-muted)] m-0">{activeLab.englishTitle}</p>
                <p className="text-sm text-[var(--text-secondary)] m-0 pt-1">{activeLab.scenario}</p>
              </div>

              {activeLab.hasIntentionalBug && (
                <div className="rounded-lg border border-[var(--warning)]/40 bg-[var(--warning-soft)] p-3 text-xs flex items-start gap-2">
                  <AlertTriangle className="h-4 w-4 text-[var(--warning)] shrink-0 mt-0.5" />
                  <div>
                    <strong className="text-[var(--text-primary)]">Cảnh báo lỗi cố ý cần phát hiện: </strong>
                    <span className="text-[var(--text-secondary)]">{activeLab.bugNotice}</span>
                  </div>
                </div>
              )}

              <CodeBlock
                key={activeLab.id}
                code={activeLab.code}
                language="python"
                title={`Review Code: ${activeLab.id}`}
                showLineNumbers
              />

              <div className="space-y-3 pt-2">
                <h3 className="text-base font-bold m-0">
                  Câu hỏi đọc hiểu và kiểm chứng ({activeLab.questions.length} câu)
                </h3>
                {activeLab.questions.map((q, qIdx) => {
                  const ansKey = `${activeLab.id}-q-${qIdx}`;
                  const isOpen = Boolean(openAnswers[ansKey]);
                  return (
                    <div
                      key={ansKey}
                      className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/40 p-3.5 space-y-2"
                    >
                      <p className="text-sm font-medium text-[var(--text-primary)] m-0">
                        {qIdx + 1}. {q.question}
                      </p>
                      <button
                        type="button"
                        onClick={() => toggleAnswer(ansKey)}
                        className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs font-medium hover:border-[var(--accent)]"
                      >
                        {isOpen ? (
                          <ChevronDown className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" />
                        )}
                        {isOpen ? 'Ẩn đáp án' : 'Xem đáp án và giải thích'}
                      </button>
                      {isOpen && (
                        <div className="rounded-md border border-[var(--border-color)] bg-[var(--bg-surface)] p-3 text-xs space-y-1.5">
                          <p className="font-semibold text-[var(--success)] m-0">Đáp án: {q.answer}</p>
                          <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{q.explanation}</p>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
