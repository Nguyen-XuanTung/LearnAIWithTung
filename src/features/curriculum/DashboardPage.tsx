import React from 'react';
import { Link } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, BookOpen, CheckCircle2, Clock, Flag, PlayCircle } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { formatDurationVietnamese } from '../../lib/text';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';

export const DashboardPage: React.FC = () => {
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []) ?? [];
  const studySessions = useLiveQuery(() => db.studySessions.toArray(), []) ?? [];
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);

  const completedIds = new Set(
    allProgress.filter((p) => p.completionState === 'COMPLETED').map((p) => p.lessonId),
  );
  const reviewItems = allProgress.filter((p) => p.needsReview);
  const totalSeconds = studySessions.reduce((acc, s) => acc + s.activeSeconds, 0);

  const lastLesson = prefs?.lastLessonId
    ? curriculum.lessons.find((l) => l.id === prefs.lastLessonId)
    : null;
  const firstLesson = curriculum.lessons[0];
  const recentProgress = [...allProgress]
    .sort((a, b) => b.lastOpenedAt.localeCompare(a.lastOpenedAt))
    .slice(0, 5);

  const planDays = prefs?.studyPlanDays ?? null;
  const lessonsPerDay = planDays ? (curriculum.lessons.length / planDays).toFixed(1) : null;

  return (
    <div className="space-y-8">
      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-6">
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight m-0">
          Học AI cùng Tùng
        </h1>
        <p className="mt-2 text-sm sm:text-base text-[var(--text-secondary)] max-w-3xl">
          {curriculum.tagline} Chương trình tự học bài bản gồm 5 môn học, 82 bài giảng tiếng Việt,
          code Python kiểm chứng, Jupyter notebook và công cụ mô phỏng trực quan.
        </p>

        <div className="mt-5 flex flex-wrap items-center gap-3">
          {lastLesson ? (
            <Link
              to={`/lesson/${lastLesson.id}`}
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-5 py-2.5 text-sm font-semibold text-white hover:opacity-90"
            >
              <PlayCircle className="h-4 w-4" />
              Tiếp tục học: {lastLesson.title}
            </Link>
          ) : (
            <Link
              to={`/lesson/${firstLesson.id}`}
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-5 py-2.5 text-sm font-semibold text-white hover:opacity-90"
            >
              <PlayCircle className="h-4 w-4" />
              Bắt đầu từ bài đầu tiên ({firstLesson.title})
            </Link>
          )}
          <Link
            to="/assessments"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-2.5 text-sm font-medium hover:border-[var(--accent)]"
          >
            Bài kiểm tra tổng hợp theo môn
          </Link>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <CheckCircle2 className="h-4 w-4 text-[var(--success)]" />
            Tiến độ tổng thể
          </div>
          <p className="mt-2 text-2xl font-bold m-0">
            {completedIds.size}/{curriculum.lessons.length} bài
          </p>
        </div>

        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <Flag className="h-4 w-4 text-[var(--warning)]" />
            Cần ôn lại
          </div>
          <p className="mt-2 text-2xl font-bold m-0">{reviewItems.length} bài</p>
        </div>

        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <Clock className="h-4 w-4 text-[var(--accent)]" />
            Thời gian học ước tính
          </div>
          <p className="mt-2 text-2xl font-bold m-0">{formatDurationVietnamese(totalSeconds)}</p>
        </div>

        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <BookOpen className="h-4 w-4 text-[var(--accent)]" />
            Kế hoạch tự chọn (tùy chọn)
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {([30, 60, 90, 180] as const).map((days) => (
              <button
                key={days}
                type="button"
                onClick={() => void progressRepo.updatePreferences({ studyPlanDays: days })}
                className={`rounded px-2 py-0.5 text-xs border ${
                  planDays === days
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'border-[var(--border-color)]'
                }`}
              >
                {days} ngày
              </button>
            ))}
          </div>
          {lessonsPerDay && (
            <p className="mt-1.5 text-[11px] text-[var(--text-muted)] m-0">
              Nhịp gợi ý: khoảng {lessonsPerDay} bài mỗi ngày (không bắt buộc).
            </p>
          )}
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-lg font-bold m-0">5 môn học bắt buộc (Phiên bản 1.0)</h2>
        <div className="grid gap-4 md:grid-cols-2">
          {curriculum.courses.map((course) => {
            const courseLessons = curriculum.lessons.filter((l) => l.course === course.id);
            const doneCount = courseLessons.filter((l) => completedIds.has(l.id)).length;
            const pct = Math.round((doneCount / course.mandatoryCount) * 100);
            const firstCourseLesson = courseLessons[0];

            return (
              <div
                key={course.id}
                className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-base font-bold m-0">{course.title}</h3>
                    <span className="text-xs font-mono text-[var(--text-muted)]">
                      {doneCount}/{course.mandatoryCount}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs text-[var(--text-secondary)]">{course.description}</p>
                  <div className="mt-3 h-2 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                    <div
                      className="h-full bg-[var(--accent)] transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
                {firstCourseLesson && (
                  <div className="mt-4">
                    <Link
                      to={`/lesson/${firstCourseLesson.id}`}
                      className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--accent)] hover:underline"
                    >
                      Mở bài đầu môn học
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Link>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5">
          <h2 className="text-base font-bold m-0 mb-3">Lịch sử học gần đây</h2>
          {recentProgress.length === 0 ? (
            <p className="text-xs text-[var(--text-muted)] m-0">
              Chưa có lịch sử học tập. Khi bạn mở bài học đầu tiên, tiến độ sẽ được lưu cục bộ tại trình duyệt này.
            </p>
          ) : (
            <ul className="space-y-2 m-0 p-0 list-none text-sm">
              {recentProgress.map((item) => {
                const l = curriculum.lessons.find((x) => x.id === item.lessonId);
                if (!l) return null;
                return (
                  <li key={item.lessonId} className="flex items-center justify-between gap-2 border-b border-[var(--border-color)] pb-2">
                    <Link to={`/lesson/${l.id}`} className="font-medium text-[var(--accent)] hover:underline">
                      {l.title}
                    </Link>
                    <span className="text-xs text-[var(--text-muted)]">
                      {item.completionState === 'COMPLETED' ? 'Hoàn thành' : 'Đang học'}
                    </span>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5">
          <h2 className="text-base font-bold m-0 mb-3">Lộ trình mở rộng sau phiên bản 1.0 (Dự kiến)</h2>
          <ul className="space-y-2 m-0 p-0 list-none text-xs">
            {curriculum.plannedRoadmap.map((item) => (
              <li key={item.id} className="flex items-start justify-between gap-2 border-b border-[var(--border-color)] pb-2">
                <div>
                  <span className="font-semibold text-[var(--text-primary)]">{item.title}</span>
                  <p className="m-0 text-[var(--text-muted)]">{item.description}</p>
                </div>
                <span className="shrink-0 rounded bg-[var(--bg-subtle)] px-2 py-0.5 font-medium text-[var(--text-muted)]">
                  Planned
                </span>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
};
