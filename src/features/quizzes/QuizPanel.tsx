import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, RotateCcw, XCircle } from 'lucide-react';
import { gradeQuiz, isQuestionCorrect, type UserQuizAnswer } from '../../lib/quizGrading';
import type { QuizQuestion } from '../../types/curriculum';
import { RichText } from '../lesson-reader/MarkdownView';
import { curriculum } from '../../lib/contentLoader';

interface QuizPanelProps {
  lessonId: string;
  questions: QuizQuestion[];
  onSubmitted: (score: number, total: number, missedIds: string[]) => void;
  onMarkCompletedSuggested?: () => void;
  /** Lecture lessons fold the quiz under one summary line so the reading stays short. */
  folded?: boolean;
}

export const QuizPanel: React.FC<QuizPanelProps> = ({
  lessonId,
  questions,
  onSubmitted,
  onMarkCompletedSuggested,
  folded = false,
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

  const content = (
    <>
      <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
        <div>
          {!folded && <h2 className="m-0 text-[1.45rem] font-semibold tracking-[-0.01em]">Kiểm tra kiến thức</h2>}
          <p className="m-0 mt-1 text-[0.88rem] text-[var(--text-secondary)]">
            {questions.length} câu. Nộp xong sẽ thấy lời giải của từng câu.
          </p>
        </div>
        {submitted && (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-color)] px-3.5 py-1.5 text-[0.82rem] font-medium hover:bg-[var(--bg-subtle)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Làm lại
          </button>
        )}
      </div>

      <form onSubmit={handleSubmit} className="space-y-8">
        {questions.map((q, idx) => {
          const userVal = answers[q.id];
          const ok = submitted ? isQuestionCorrect(q, userVal) : null;

          return (
            <fieldset key={`${lessonId}-${q.id}`} className="min-w-0 border-0 p-0">
              <legend className="mb-1 p-0 text-[0.78rem] font-medium text-[var(--text-muted)]">
                Câu {idx + 1}
                {q.reviewOf && (
                  <>
                    {', ôn lại bài '}
                    <Link to={`/lesson/${q.reviewOf}`} className="text-[var(--accent)] hover:underline">
                      {curriculum.lessons.find((l) => l.id === q.reviewOf)?.title ?? q.reviewOf}
                    </Link>
                  </>
                )}
              </legend>
              <RichText text={q.question} className="min-w-0 break-words text-[0.98rem] font-medium leading-relaxed" />

              {(q.type === 'single_choice' || q.type === 'code_output') && q.options && (
                <div className="mt-3 space-y-2">
                  {q.options.map((opt, optIdx) => (
                    <label
                      key={optIdx}
                      className="flex cursor-pointer items-start gap-3 rounded-lg border border-[var(--border-color)] px-3.5 py-2.5 text-[0.93rem] transition-colors hover:border-[var(--accent)] has-[:checked]:border-[var(--accent)] has-[:checked]:bg-[var(--accent-soft)]"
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
                <div className="mt-3 space-y-2">
                  <p className="text-xs text-[var(--text-muted)]">Có thể chọn nhiều đáp án.</p>
                  {q.options.map((opt, optIdx) => {
                    const checked = Array.isArray(userVal) && userVal.includes(optIdx);
                    return (
                      <label
                        key={optIdx}
                        className="flex cursor-pointer items-start gap-3 rounded-lg border border-[var(--border-color)] px-3.5 py-2.5 text-[0.93rem] transition-colors hover:border-[var(--accent)] has-[:checked]:border-[var(--accent)] has-[:checked]:bg-[var(--accent-soft)]"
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
                <div className="mt-3 flex gap-2 text-[0.93rem]">
                  {[
                    { label: 'Đúng', val: true },
                    { label: 'Sai', val: false },
                  ].map((item) => (
                    <label key={item.label} className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[var(--border-color)] px-4 py-2 transition-colors hover:border-[var(--accent)] has-[:checked]:border-[var(--accent)] has-[:checked]:bg-[var(--accent-soft)]">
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
                <div className="mt-3">
                  <input
                    type="text"
                    disabled={submitted}
                    value={typeof userVal === 'string' ? userVal : ''}
                    onChange={(e) => setAnswers((c) => ({ ...c, [q.id]: e.target.value }))}
                    placeholder="Nhập giá trị số..."
                    inputMode="decimal"
                    className="w-48 rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 py-2 text-[0.95rem]"
                  />
                </div>
              )}

              {submitted && (
                <div
                  className={`mt-3 rounded-lg px-4 py-3 text-[0.88rem] leading-relaxed ${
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
            className="rounded-full bg-[var(--accent)] px-5 py-2.5 text-[0.9rem] font-semibold text-[var(--on-accent)] hover:bg-[var(--accent-strong)]"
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
                  className="rounded-md bg-[var(--success)] px-4 py-2 text-xs font-semibold text-[var(--on-accent)] hover:opacity-90"
                >
                  Đánh dấu đã hoàn thành bài học
                </button>
              )}
            </div>
          )
        )}
      </form>
    </>
  );

  if (!folded) {
    return (
      <section id="quiz-section" className="my-12 border-t border-[var(--border-color)] pt-10">
        {content}
      </section>
    );
  }
  return (
    <details id="quiz-section" className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)]">
      <summary className="cursor-pointer list-none px-5 py-4 font-semibold [&::-webkit-details-marker]:hidden">
        Câu hỏi trắc nghiệm
        <span className="ml-2 font-normal text-[var(--text-muted)]">
          {questions.length} câu, chấm ngay, câu sai vào danh sách ôn
        </span>
      </summary>
      <div className="border-t border-[var(--border-color)] px-5 pb-6 pt-6">{content}</div>
    </details>
  );
};
