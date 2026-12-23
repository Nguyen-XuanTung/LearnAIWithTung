import React, { useEffect, useState } from 'react';
import { loadAssessments } from '../../lib/contentLoader';
import type { AssessmentTrackId, CourseAssessment } from '../../types/curriculum';
import { QuizPanel } from './QuizPanel';

const ASSESSMENT_TRACKS: { id: AssessmentTrackId; label: string }[] = [
  { id: 'foundations', label: 'Python & Nền tảng Dữ liệu' },
  { id: 'machine-learning', label: 'Machine Learning Thực chiến' },
  { id: 'deep-learning', label: 'Deep Learning (PyTorch)' },
  { id: 'computer-vision', label: 'Computer Vision' },
  { id: 'natural-language-processing', label: 'NLP & LLM' },
];

export const AssessmentsPage: React.FC = () => {
  const [assessments, setAssessments] = useState<Partial<Record<AssessmentTrackId, CourseAssessment>>>({});
  const [selectedTrack, setSelectedTrack] = useState<AssessmentTrackId>('foundations');
  const [lastScore, setLastScore] = useState<string>('');

  useEffect(() => {
    void loadAssessments().then(setAssessments);
  }, []);

  const current = assessments[selectedTrack];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Bài kiểm tra tổng hợp theo nhóm kỹ năng</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Đánh giá toàn diện kiến thức thực hành sau khi bạn hoàn thành từng nhóm module.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        {ASSESSMENT_TRACKS.map((track) => (
          <button
            key={track.id}
            type="button"
            onClick={() => {
              setSelectedTrack(track.id);
              setLastScore('');
            }}
            className={`rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              selectedTrack === track.id
                ? 'border-[var(--accent)] bg-[var(--accent)] text-[var(--on-accent)]'
                : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
            }`}
          >
            {track.label}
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
          Đang tải bộ câu hỏi kiểm tra tổng hợp...
        </div>
      ) : (
        <div>
          <p className="text-sm text-[var(--text-secondary)]">{current.description}</p>
          <QuizPanel
            key={selectedTrack}
            lessonId={`assessment-${selectedTrack}`}
            questions={current.questions}
            onSubmitted={(score, total) => {
              setLastScore(`Điểm tổng hợp nhóm ${selectedTrack}: ${score}/${total} câu đúng.`);
            }}
          />
        </div>
      )}
    </div>
  );
};
