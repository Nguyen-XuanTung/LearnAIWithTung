import React, { useEffect, useState } from 'react';
import { curriculum, loadAssessments } from '../../lib/contentLoader';
import type { CourseAssessment, CourseId } from '../../types/curriculum';
import { QuizPanel } from './QuizPanel';

export const AssessmentsPage: React.FC = () => {
  const [assessments, setAssessments] = useState<Partial<Record<CourseId, CourseAssessment>>>({});
  const [selectedCourse, setSelectedCourse] = useState<CourseId>('foundations');
  const [lastScore, setLastScore] = useState<string>('');

  useEffect(() => {
    void loadAssessments().then(setAssessments);
  }, []);

  const current = assessments[selectedCourse];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Bài kiểm tra tổng hợp theo môn</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Đánh giá toàn diện kiến thức sau khi bạn hoàn thành các bài học trong từng môn.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {curriculum.courses.map((c) => (
          <button
            key={c.id}
            type="button"
            onClick={() => {
              setSelectedCourse(c.id);
              setLastScore('');
            }}
            className={`rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              selectedCourse === c.id
                ? 'border-[var(--accent)] bg-[var(--accent)] text-white'
                : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
            }`}
          >
            {c.shortTitle}
          </button>
        ))}
      </div>

      {lastScore && (
        <div className="rounded-lg border border-[var(--accent)] bg-[var(--accent-soft)] p-3 text-sm font-medium">
          {lastScore}
        </div>
      )}

      {!current ? (
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 text-sm text-[var(--text-muted)]">
          Bài kiểm tra tổng hợp cho môn này sẽ sẵn sàng ngay khi môn học hoàn tất.
        </div>
      ) : (
        <div>
          <p className="text-sm text-[var(--text-secondary)]">{current.description}</p>
          <QuizPanel
            key={selectedCourse}
            lessonId={`assessment-${selectedCourse}`}
            questions={current.questions}
            onSubmitted={(score, total) => {
              setLastScore(`Điểm tổng hợp môn ${selectedCourse}: ${score}/${total} câu đúng.`);
            }}
          />
        </div>
      )}
    </div>
  );
};
