import React, { useEffect, useMemo, useState } from 'react';
import { Bug, ChevronDown, ChevronRight, Lightbulb, Search, ShieldAlert, Terminal } from 'lucide-react';
import { CodeBlock } from '../../components/code/CodeBlock';
import { loadDebuggingLabs } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';
import type { DebuggingLab, Difficulty } from '../../types/curriculum';

export const DebuggingLabPage: React.FC = () => {
  const [labs, setLabs] = useState<DebuggingLab[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState('');
  const [errorTypeFilter, setErrorTypeFilter] = useState<string>('all');
  const [difficulty, setDifficulty] = useState<'all' | Difficulty>('all');
  const [selectedId, setSelectedId] = useState<string>('');
  const [hintStep, setHintStep] = useState<Record<string, number>>({});
  const [showFix, setShowFix] = useState<Record<string, boolean>>({});

  useEffect(() => {
    loadDebuggingLabs().then((data) => {
      setLabs(data);
      if (data.length > 0) setSelectedId(data[0].id);
      setLoading(false);
    });
  }, []);

  const errorTypes = useMemo(() => {
    return Array.from(new Set(labs.map((l) => l.errorType)));
  }, [labs]);

  const filtered = useMemo(() => {
    const q = stripVietnameseAccents(query.trim());
    return labs.filter((lab) => {
      if (errorTypeFilter !== 'all' && lab.errorType !== errorTypeFilter) return false;
      if (difficulty !== 'all' && lab.difficulty !== difficulty) return false;
      if (!q) return true;
      const blob = stripVietnameseAccents(
        `${lab.id} ${lab.title} ${lab.errorType} ${lab.errorDescription} ${lab.errorMessage} ${lab.tags.join(' ')}`,
      );
      return blob.includes(q);
    });
  }, [labs, errorTypeFilter, difficulty, query]);

  const activeLab = filtered.find((l) => l.id === selectedId) ?? filtered[0] ?? null;

  const shownHints = activeLab ? (hintStep[activeLab.id] ?? 0) : 0;
  const fixOpen = activeLab ? Boolean(showFix[activeLab.id]) : false;

  return (
    <div className="space-y-6">
      <header className="rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--accent)] mb-2">
          <Bug className="h-4 w-4" />
          Applied AI Hub 4
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold m-0">
          Debugging Lab Thực Chiến ({labs.length || 18} tình huống lỗi AI/ML)
        </h1>
        <p className="mt-2 text-sm text-[var(--text-secondary)] max-w-3xl">
          Từ những lỗi kinh điển làm sập chương trình (`ShapeMismatch`, `SettingWithCopy`) đến lỗi âm thầm phá
          kết quả (`DataLeakage`, `MetricTrap`, `SilentNanLoss`): đọc traceback, tự chẩn đoán và đối chiếu bản sửa.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-56">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-muted)]" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm tình huống lỗi (leakage, shape, NaN, SMOTE, accuracy, FastAPI...)"
              aria-label="Tìm kiếm Debugging Lab"
              className="w-full rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] py-2 pl-9 pr-3 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>

          <select
            value={errorTypeFilter}
            onChange={(e) => setErrorTypeFilter(e.target.value)}
            aria-label="Lọc theo nhóm lỗi"
            className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] px-3 py-2 text-xs"
          >
            <option value="all">Tất cả nhóm lỗi</option>
            {errorTypes.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>

          <select
            value={difficulty}
            onChange={(e) => setDifficulty(e.target.value as 'all' | Difficulty)}
            aria-label="Lọc theo độ khó"
            className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] px-3 py-2 text-xs"
          >
            <option value="all">Mọi cấp độ</option>
            <option value="beginner">Beginner</option>
            <option value="intermediate">Intermediate</option>
            <option value="advanced">Advanced</option>
          </select>
        </div>
      </header>

      {loading ? (
        <div className="py-12 text-center text-sm text-[var(--text-muted)]">Đang tải Debugging Labs...</div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-6 text-center text-sm text-[var(--text-secondary)]">
          Không tìm thấy tình huống debug phù hợp.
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
                    <span className="font-mono uppercase text-[var(--warning)] font-semibold">{lab.errorType}</span>
                    <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 capitalize text-[var(--text-secondary)]">
                      {lab.difficulty}
                    </span>
                  </div>
                  <p className="mt-1 font-semibold text-sm text-[var(--text-primary)] m-0">{lab.title}</p>
                </button>
              );
            })}
          </div>

          {activeLab && (
            <section className="lg:col-span-8 min-w-0 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-4">
              <div className="border-b border-[var(--border-color)] pb-3 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-mono uppercase text-[var(--text-muted)]">{activeLab.id}</span>
                  <span className="rounded bg-[var(--warning-soft)] px-2 py-0.5 font-mono text-[var(--warning)] font-semibold">
                    {activeLab.errorType}
                  </span>
                  <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5 capitalize text-[var(--text-secondary)]">
                    {activeLab.difficulty}
                  </span>
                </div>
                <h2 className="text-xl font-bold m-0">{activeLab.title}</h2>
                <p className="text-sm text-[var(--text-secondary)] m-0">{activeLab.errorDescription}</p>
              </div>

              <CodeBlock
                key={`buggy-${activeLab.id}`}
                code={activeLab.buggyCode}
                language="python"
                title="Đoạn code đang gặp lỗi"
                showLineNumbers
              />

              <div className="rounded-lg border border-rose-500/30 bg-rose-950/90 p-3.5 text-rose-100">
                <p className="inline-flex items-center gap-1.5 text-xs font-semibold text-rose-300 m-0 mb-1.5">
                  <Terminal className="h-3.5 w-3.5" />
                  Output / Traceback ghi nhận được
                </p>
                <pre className="text-xs font-mono whitespace-pre-wrap break-words m-0">{activeLab.errorMessage}</pre>
              </div>

              {activeLab.diagnosticQuestions.length > 0 && (
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/50 p-3.5 text-xs space-y-1.5">
                  <p className="inline-flex items-center gap-1 font-semibold text-[var(--text-primary)] m-0">
                    <ShieldAlert className="h-3.5 w-3.5 text-[var(--accent)]" />
                    Câu hỏi tự chẩn đoán trước khi mở lời giải:
                  </p>
                  <ul className="m-0 pl-4 space-y-1 text-[var(--text-secondary)]">
                    {activeLab.diagnosticQuestions.map((dq, idx) => (
                      <li key={idx}>{dq}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                {activeLab.hints.length > 0 && shownHints < activeLab.hints.length && (
                  <button
                    type="button"
                    onClick={() =>
                      setHintStep((prev) => ({ ...prev, [activeLab.id]: shownHints + 1 }))
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-1.5 text-xs font-medium hover:border-[var(--accent)]"
                  >
                    <Lightbulb className="h-3.5 w-3.5 text-[var(--warning)]" />
                    Xem gợi ý ({shownHints}/{activeLab.hints.length})
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setShowFix((prev) => ({ ...prev, [activeLab.id]: !fixOpen }))}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3.5 py-1.5 text-xs font-semibold text-[var(--on-accent)] hover:opacity-90"
                >
                  {fixOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                  {fixOpen ? 'Ẩn nguyên nhân & Code sửa' : 'Xem nguyên nhân & Code đã sửa'}
                </button>
              </div>

              {shownHints > 0 && (
                <div className="rounded-lg bg-[var(--warning-soft)] p-3 text-xs space-y-1">
                  {activeLab.hints.slice(0, shownHints).map((h, hIdx) => (
                    <p key={hIdx} className="m-0 text-[var(--text-primary)]">
                      <strong>Gợi ý {hIdx + 1}:</strong> {h}
                    </p>
                  ))}
                </div>
              )}

              {fixOpen && (
                <div className="space-y-4 pt-1">
                  <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] p-3.5 text-xs space-y-1">
                    <p className="font-semibold text-[var(--text-primary)] m-0">Nguyên nhân gốc rễ (Root cause)</p>
                    <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeLab.rootCause}</p>
                  </div>

                  <CodeBlock
                    key={`fixed-${activeLab.id}`}
                    code={activeLab.fixedCode}
                    language="python"
                    title="Code đã sửa chuẩn"
                    showLineNumbers
                  />

                  <div className="rounded-lg border border-[var(--success)]/30 bg-[var(--success-soft)]/50 p-3.5 text-xs space-y-1">
                    <p className="font-semibold text-[var(--success)] m-0">Cách phòng tránh lâu dài</p>
                    <p className="text-[var(--text-primary)] m-0 leading-relaxed">{activeLab.prevention}</p>
                  </div>
                </div>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  );
};
