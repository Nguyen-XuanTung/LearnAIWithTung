import React, { useEffect, useState } from 'react';
import { CheckCircle2, HelpCircle, RotateCcw, XCircle } from 'lucide-react';
import { gradeQuiz, isQuestionCorrect, type UserQuizAnswer } from '../../lib/quizGrading';
import type { QuizQuestion } from '../../types/curriculum';
import { RichText } from '../lesson-reader/MarkdownView';

interface QuizPanelProps {
  lessonId: string;
  questions: QuizQuestion[];
  onSubmitted: (score: number, total: number, missedIds: string[]) => void;
  onMarkCompletedSuggested?: () => void;
}

export const QuizPanel: React.FC<QuizPanelProps> = ({
  lessonId,
  questions,
  onSubmitted,
  onMarkCompletedSuggested,
}) => {
  const [answers, setAnswers] = useState<Record<string, UserQuizAnswer>>({});
  const [submitted, setSubmitted] = useState(false);

  useEffect(() => {
    setAnswers({});
    setSubmitted(false);
  }, [lessonId]);

  if (questions.length === 0) return null;

  const result = submitted ? gradeQuiz(questions, answers) : null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const res = gradeQuiz(questions, answers);
    setSubmitted(true);
    onSubmitted(res.score, res.total, res.missedIds);
  };

  const handleReset = () => {
    setAnswers({});
    setSubmitted(false);
  };

  const toggleMulti = (qId: string, optIdx: number) => {
    const prev = Array.isArray(answers[qId]) ? (answers[qId] as number[]) : [];
    const next = prev.includes(optIdx) ? prev.filter((x) => x !== optIdx) : [...prev, optIdx];
    setAnswers((cur) => ({ ...cur, [qId]: next }));
  };

  return (
    <section id="quiz-section" className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
        <div className="flex items-center gap-2">
          <HelpCircle className="h-5 w-5 text-[var(--accent)]" />
          <h2 className="text-lg font-bold m-0">Kiểm tra kiến thức ({questions.length} câu)</h2>
        </div>
        {submitted && (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--border-color)] px-3 py-1.5 text-xs hover:bg-[var(--bg-subtle)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Làm lại
          </button>
        )}
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {questions.map((q, idx) => {
          const userVal = answers[q.id];
          const ok = submitted ? isQuestionCorrect(q, userVal) : null;

          return (
            <fieldset key={`${lessonId}-${q.id}`} className="min-w-0 rounded-lg border border-[var(--border-color)] p-4">
              <legend className="px-1 text-xs font-bold uppercase tracking-wide text-[var(--text-muted)]">
                Câu {idx + 1}
              </legend>
              <RichText text={q.question} className="mt-1 text-sm font-semibold break-words min-w-0" />

              {(q.type === 'single_choice' || q.type === 'code_output') && q.options && (
                <div className="mt-2 space-y-2">
                  {q.options.map((opt, optIdx) => (
                    <label
                      key={optIdx}
                      className="flex items-start gap-2.5 rounded-md p-2 text-sm hover:bg-[var(--bg-subtle)] cursor-pointer"
                    >
                      <input
                        type="radio"
                        name={`q-${q.id}`}
                        disabled={submitted}
                        checked={Number(userVal) === optIdx}
                        onChange={() => setAnswers((c) => ({ ...c, [q.id]: optIdx }))}
                        className="mt-1"
                      />
                      <RichText text={opt} inline className="break-words min-w-0" />
                    </label>
                  ))}
                </div>
              )}

              {q.type === 'multiple_choice' && q.options && (
                <div className="mt-2 space-y-2">
                  <p className="text-xs text-[var(--text-muted)]">Có thể chọn nhiều đáp án.</p>
                  {q.options.map((opt, optIdx) => {
                    const checked = Array.isArray(userVal) && userVal.includes(optIdx);
                    return (
                      <label
                        key={optIdx}
                        className="flex items-start gap-2.5 rounded-md p-2 text-sm hover:bg-[var(--bg-subtle)] cursor-pointer"
                      >
                        <input
                          type="checkbox"
                          disabled={submitted}
                          checked={checked}
                          onChange={() => toggleMulti(q.id, optIdx)}
                          className="mt-1"
                        />
                        <RichText text={opt} inline className="break-words min-w-0" />
                      </label>
                    );
                  })}
                </div>
              )}

              {q.type === 'true_false' && (
                <div className="mt-2 flex gap-4 text-sm">
                  {[
                    { label: 'Đúng', val: true },
                    { label: 'Sai', val: false },
                  ].map((item) => (
                    <label key={item.label} className="inline-flex items-center gap-2 cursor-pointer">
                      <input
                        type="radio"
                        name={`q-${q.id}`}
                        disabled={submitted}
                        checked={userVal === item.val}
                        onChange={() => setAnswers((c) => ({ ...c, [q.id]: item.val }))}
                      />
                      <span>{item.label}</span>
                    </label>
                  ))}
                </div>
              )}

              {q.type === 'numeric' && (
                <div className="mt-2">
                  <input
                    type="text"
                    disabled={submitted}
                    value={typeof userVal === 'string' ? userVal : ''}
                    onChange={(e) => setAnswers((c) => ({ ...c, [q.id]: e.target.value }))}
                    placeholder="Nhập giá trị số..."
                    className="w-48 rounded-md border border-[var(--border-color)] bg-[var(--bg-page)] px-3 py-1.5 text-sm"
                  />
                </div>
              )}

              {submitted && (
                <div
                  className={`mt-3 rounded-md p-3 text-xs leading-relaxed ${
                    ok
                      ? 'bg-[var(--success-soft)] text-[var(--success)]'
                      : 'bg-[var(--danger-soft)] text-[var(--danger)]'
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-semibold mb-1">
                    {ok ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
                    {ok ? 'Chính xác' : 'Chưa chính xác'}
                  </div>
                  <RichText text={q.explanation} className="text-[var(--text-primary)] m-0" />
                </div>
              )}
            </fieldset>
          );
        })}

        {!submitted ? (
          <button
            type="submit"
            className="rounded-lg bg-[var(--accent)] px-5 py-2.5 text-sm font-semibold text-white hover:opacity-90"
          >
            Nộp bài kiểm tra
          </button>
        ) : (
          result && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] p-4">
              <div>
                <p className="text-sm font-bold m-0">
                  Kết quả: {result.score}/{result.total} câu đúng ({Math.round((result.score / result.total) * 100)}%)
                </p>
                {result.missedIds.length > 0 ? (
                  <p className="text-xs text-[var(--text-secondary)] m-0 mt-1">
                    Bài học đã được đưa vào danh sách cần ôn lại do có câu trả lời sai.
                  </p>
                ) : (
                  <p className="text-xs text-[var(--success)] m-0 mt-1">
                    Bạn đã trả lời đúng toàn bộ câu hỏi trong bài này.
                  </p>
                )}
              </div>
              {onMarkCompletedSuggested && (
                <button
                  type="button"
                  onClick={onMarkCompletedSuggested}
                  className="rounded-md bg-[var(--success)] px-4 py-2 text-xs font-semibold text-white hover:opacity-90"
                >
                  Đánh dấu đã hoàn thành bài học
                </button>
              )}
            </div>
          )
        )}
      </form>
    </section>
  );
};
