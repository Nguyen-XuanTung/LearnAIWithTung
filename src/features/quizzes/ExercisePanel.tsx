import React, { useState } from 'react';
import { CheckSquare, ChevronDown, ChevronRight, Code, Lightbulb, Square } from 'lucide-react';
import type { CodingExercise } from '../../types/curriculum';
import { RichText } from '../lesson-reader/MarkdownView';

interface ExercisePanelProps {
  exercises: CodingExercise[];
  completedIds: string[];
  onToggleDone: (exerciseId: string) => void;
}

export const ExercisePanel: React.FC<ExercisePanelProps> = ({
  exercises,
  completedIds,
  onToggleDone,
}) => {
  const [hintStep, setHintStep] = useState<Record<string, number>>({});
  const [showSolution, setShowSolution] = useState<Record<string, boolean>>({});

  if (exercises.length === 0) return null;

  return (
    <section id="exercises-section" className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5">
      <div className="flex items-center gap-2 mb-4">
        <Code className="h-5 w-5 text-[var(--accent)]" />
        <h2 className="text-lg font-bold m-0">Bài tập thực hành ({exercises.length} bài)</h2>
      </div>

      <div className="space-y-6">
        {exercises.map((ex, idx) => {
          const isDone = completedIds.includes(ex.id);
          const shownHints = hintStep[ex.id] ?? 0;
          const solOpen = Boolean(showSolution[ex.id]);

          return (
            <div key={ex.id} className="min-w-0 rounded-lg border border-[var(--border-color)] p-4 space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <h3 className="text-base font-semibold m-0">
                  Bài {idx + 1}: {ex.title}
                </h3>
                <button
                  type="button"
                  onClick={() => onToggleDone(ex.id)}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1 text-xs font-medium ${
                    isDone
                      ? 'border-[var(--success)] bg-[var(--success-soft)] text-[var(--success)]'
                      : 'border-[var(--border-color)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]'
                  }`}
                >
                  {isDone ? <CheckSquare className="h-3.5 w-3.5" /> : <Square className="h-3.5 w-3.5" />}
                  {isDone ? 'Đã tự thực hành' : 'Đánh dấu đã làm'}
                </button>
              </div>

              <RichText text={ex.prompt} className="text-sm text-[var(--text-primary)] m-0" />

              <div className="grid gap-3 md:grid-cols-2">
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-[var(--text-secondary)] mb-1">Input mẫu</p>
                  <pre className="rounded bg-[var(--bg-subtle)] p-2.5 text-xs overflow-x-auto m-0">{ex.sampleInput}</pre>
                </div>
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-[var(--text-secondary)] mb-1">Output kỳ vọng</p>
                  <pre className="rounded bg-[var(--bg-subtle)] p-2.5 text-xs overflow-x-auto m-0">{ex.sampleOutput}</pre>
                </div>
              </div>

              <div>
                <p className="text-xs font-semibold text-[var(--text-secondary)] mb-1">Code khởi đầu (Starter code)</p>
                <pre className="rounded-md bg-[var(--bg-code)] text-slate-100 p-3 text-xs overflow-x-auto m-0">
                  <code>{ex.starterCode}</code>
                </pre>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                {ex.hints.length > 0 && shownHints < ex.hints.length && (
                  <button
                    type="button"
                    onClick={() => setHintStep((c) => ({ ...c, [ex.id]: shownHints + 1 }))}
                    className="inline-flex items-center gap-1.5 rounded border border-[var(--border-color)] px-3 py-1.5 text-xs hover:bg-[var(--bg-subtle)]"
                  >
                    <Lightbulb className="h-3.5 w-3.5 text-[var(--warning)]" />
                    Xem gợi ý ({shownHints}/{ex.hints.length})
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setShowSolution((c) => ({ ...c, [ex.id]: !solOpen }))}
                  className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-3 py-1.5 text-xs hover:bg-[var(--bg-subtle)]"
                >
                  {solOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                  {solOpen ? 'Ẩn lời giải mẫu' : 'Xem lời giải mẫu'}
                </button>
              </div>

              {shownHints > 0 && (
                <div className="rounded-md bg-[var(--warning-soft)] p-3 text-xs space-y-1">
                  {ex.hints.slice(0, shownHints).map((h, hIdx) => (
                    <p key={hIdx} className="m-0 text-[var(--text-primary)]">
                      <strong>Gợi ý {hIdx + 1}:</strong> <RichText text={h} inline />
                    </p>
                  ))}
                </div>
              )}

              {solOpen && (
                <div className="space-y-2">
                  <pre className="rounded-md bg-[var(--bg-code)] text-slate-100 p-3 text-xs overflow-x-auto m-0">
                    <code>{ex.solution}</code>
                  </pre>
                  {ex.rubric && ex.rubric.length > 0 && (
                    <div className="rounded-md bg-[var(--bg-subtle)] p-3 text-xs">
                      <p className="font-semibold m-0 mb-1">Tiêu chí tự kiểm tra:</p>
                      <ul className="m-0 pl-4 space-y-0.5">
                        {ex.rubric.map((r, rIdx) => (
                          <li key={rIdx}>{r}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
};
