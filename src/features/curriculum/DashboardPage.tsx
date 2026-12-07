import React, { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  ArrowRight,
  BookOpen,
  Bug,
  CheckCircle2,
  Clock,
  Code2,
  Compass,
  Flag,
  FolderKanban,
  Layers,
  PlayCircle,
} from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { formatDurationVietnamese } from '../../lib/text';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';
import type { CourseMeta } from '../../types/curriculum';

const HUB_CARDS = [
  {
    to: '/libraries',
    title: 'Từ điển Thư viện Python',
    desc: '24 thư viện chuẩn từ pandas, scikit-learn đến PyTorch, Transformers, FastAPI kèm API và lỗi hay gặp.',
    icon: Layers,
    badge: 'Library First',
  },
  {
    to: '/model-selector',
    title: 'Ma trận Chọn Mô hình',
    desc: 'Chọn baseline, contender, metric và chiến lược validation theo 9 bài toán thực tế.',
    icon: Compass,
    badge: '9 Lĩnh vực',
  },
  {
    to: '/code-reading',
    title: 'Lab Đọc Code AI',
    desc: '16 bài luyện đọc hiểu, kiểm chứng pipeline và bắt lỗi rò rỉ dữ liệu tinh vi.',
    icon: Code2,
    badge: '16 Labs',
  },
  {
    to: '/debugging',
    title: 'Debugging Lab Thực chiến',
    desc: '18 tình huống lỗi thật: ShapeMismatch, DataLeakage, MetricTrap, NaN Loss.',
    icon: Bug,
    badge: '18 Scenarios',
  },
  {
    to: '/projects',
    title: 'Dự án End-to-End',
    desc: '15 dự án thực hành từ EDA đến API triển khai kèm cặp notebook Starter và Solution trên Colab.',
    icon: FolderKanban,
    badge: '15 Projects',
  },
] as const;

export const DashboardPage: React.FC = () => {
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []) ?? [];
  const studySessions = useLiveQuery(() => db.studySessions.toArray(), []) ?? [];
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);

  const completedIds = new Set(
    allProgress.filter((p) => p.completionState === 'COMPLETED').map((p) => p.lessonId),
  );
  const mandatoryLessons = curriculum.lessons.filter((l) => !l.isSupplementary);
  const supplementaryCount = curriculum.lessons.length - mandatoryLessons.length;
  const completedMandatoryCount = mandatoryLessons.filter((l) => completedIds.has(l.id)).length;
  const reviewItems = allProgress.filter((p) => p.needsReview);
  const totalSeconds = studySessions.reduce((acc, s) => acc + s.activeSeconds, 0);

  const lastLesson = prefs?.lastLessonId
    ? curriculum.lessons.find((l) => l.id === prefs.lastLessonId)
    : null;
  const firstLesson = curriculum.lessons[0];
  const recentProgress = [...allProgress]
    .sort((a, b) => b.lastOpenedAt.localeCompare(a.lastOpenedAt))
    .slice(0, 6);

  const stageGroups = useMemo(() => {
    const map = new Map<number, { stage: number; stageTitle: string; courses: CourseMeta[] }>();
    const sorted = [...curriculum.courses].sort((a, b) => a.order - b.order);
    for (const c of sorted) {
      const group = map.get(c.stage);
      if (group) group.courses.push(c);
      else map.set(c.stage, { stage: c.stage, stageTitle: c.stageTitle, courses: [c] });
    }
    return Array.from(map.values()).sort((a, b) => a.stage - b.stage);
  }, []);

  const planDays = prefs?.studyPlanDays ?? null;
  const lessonsPerDay = planDays ? (mandatoryLessons.length / planDays).toFixed(1) : null;

  return (
    <div className="space-y-8">
      <section className="rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-6">
        <span className="inline-block rounded-full bg-[var(--accent-soft)] px-3 py-1 text-xs font-semibold text-[var(--accent)] mb-2">
          Practice First &amp; Library First
        </span>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight m-0">
          {curriculum.vietnameseName} ({curriculum.productName})
        </h1>
        <p className="mt-2 text-sm sm:text-base text-[var(--text-secondary)] max-w-3xl">
          {curriculum.tagline} Chương trình gồm {curriculum.courses.length} module thực hành với{' '}
          {mandatoryLessons.length} bài cốt lõi và {supplementaryCount} chuyên đề tùy chọn,
          100% code Python đã chạy kiểm chứng, Colab notebook và quy trình kiểm tra output do AI sinh.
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
            to="/libraries"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-2.5 text-sm font-medium hover:border-[var(--accent)]"
          >
            Khám phá Từ điển Thư viện
          </Link>
          <Link
            to="/projects"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-2.5 text-sm font-medium hover:border-[var(--accent)]"
          >
            15 Dự án End-to-End
          </Link>
        </div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <CheckCircle2 className="h-4 w-4 text-[var(--success)]" />
            Tiến độ lộ trình cốt lõi
          </div>
          <p className="mt-2 text-2xl font-bold m-0">
            {completedMandatoryCount}/{mandatoryLessons.length} bài
          </p>
          <p className="mt-1 text-[11px] text-[var(--text-muted)] m-0">
            Tổng hoàn thành: {completedIds.size}/{curriculum.lessons.length} bài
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
            Thời gian học tích lũy
          </div>
          <p className="mt-2 text-2xl font-bold m-0">{formatDurationVietnamese(totalSeconds)}</p>
        </div>

        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <BookOpen className="h-4 w-4 text-[var(--accent)]" />
            Kế hoạch gợi ý (tùy chọn)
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
              Nhịp gợi ý: khoảng {lessonsPerDay} bài cốt lõi mỗi ngày.
            </p>
          )}
        </div>
      </section>

      <section className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-lg font-bold m-0">5 Trung tâm Thực hành Applied AI</h2>
          <p className="text-xs text-[var(--text-muted)] m-0">
            Công cụ tra cứu thư viện, chọn thuật toán, đọc code, debug và làm dự án thực tế
          </p>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {HUB_CARDS.map((hub) => {
            const Icon = hub.icon;
            return (
              <Link
                key={hub.to}
                to={hub.to}
                className="group rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 hover:border-[var(--accent)] transition flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--accent-soft)] text-[var(--accent)]">
                      <Icon className="h-4 w-4" />
                    </span>
                    <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
                      {hub.badge}
                    </span>
                  </div>
                  <h3 className="text-sm font-bold text-[var(--text-primary)] m-0 group-hover:text-[var(--accent)]">
                    {hub.title}
                  </h3>
                  <p className="mt-1 text-xs text-[var(--text-secondary)] m-0 leading-relaxed">
                    {hub.desc}
                  </p>
                </div>
                <span className="mt-3 inline-flex items-center gap-1 text-xs font-semibold text-[var(--accent)]">
                  Mở trung tâm
                  <ArrowRight className="h-3.5 w-3.5" />
                </span>
              </Link>
            );
          })}
        </div>
      </section>

      <section className="space-y-6">
        <h2 className="text-lg font-bold m-0">
          Lộ trình {curriculum.courses.length} Module ({stageGroups.length} Giai đoạn)
        </h2>
        {stageGroups.map((group) => (
          <div key={group.stage} className="space-y-3">
            <h3 className="text-sm font-bold text-[var(--accent)] border-b border-[var(--border-color)] pb-1.5 m-0">
              {group.stageTitle}
            </h3>
            <div className="grid gap-4 md:grid-cols-2">
              {group.courses.map((course) => {
                const courseLessons = curriculum.lessons
                  .filter((l) => l.course === course.id)
                  .sort((a, b) => a.order - b.order);
                const mandatoryInCourse = courseLessons.filter((l) => !l.isSupplementary);
                const optionalCount = courseLessons.length - mandatoryInCourse.length;
                const doneCount = mandatoryInCourse.filter((l) => completedIds.has(l.id)).length;
                const pct =
                  course.mandatoryCount > 0
                    ? Math.round((doneCount / course.mandatoryCount) * 100)
                    : 0;
                const firstCourseLesson = courseLessons[0];

                return (
                  <div
                    key={course.id}
                    className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 flex flex-col justify-between"
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <h4 className="text-base font-bold m-0">{course.title}</h4>
                        <span className="text-xs font-mono text-[var(--text-muted)] shrink-0">
                          {doneCount}/{course.mandatoryCount} cốt lõi
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs text-[var(--text-secondary)]">{course.description}</p>
                      {optionalCount > 0 && (
                        <p className="mt-1 text-[11px] text-[var(--text-muted)] m-0">
                          Kèm {optionalCount} bài tùy chọn mở rộng (không bắt buộc)
                        </p>
                      )}
                      <div className="mt-3 h-2 w-full rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                        <div className="h-full bg-[var(--accent)] transition-all" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                    {firstCourseLesson && (
                      <div className="mt-4">
                        <Link
                          to={`/lesson/${firstCourseLesson.id}`}
                          className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--accent)] hover:underline"
                        >
                          Mở bài đầu module
                          <ArrowRight className="h-3.5 w-3.5" />
                        </Link>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))}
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
                  <li
                    key={item.lessonId}
                    className="flex items-center justify-between gap-2 border-b border-[var(--border-color)] pb-2"
                  >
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

        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 flex flex-col justify-between space-y-3">
          <div>
            <h2 className="text-base font-bold m-0 mb-2">Kiểm tra tổng hợp và Sao lưu tiến độ</h2>
            <p className="text-xs text-[var(--text-secondary)] m-0 leading-relaxed">
              Thử sức với các bộ câu hỏi tổng hợp kiến thức theo chủ đề hoặc xuất file JSON để sao lưu tiến độ,
              ghi chú và bookmark học tập của bạn.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <Link
              to="/assessments"
              className="rounded-lg bg-[var(--accent)] px-3.5 py-2 font-semibold text-white hover:opacity-90"
            >
              Làm bài kiểm tra tổng hợp
            </Link>
            <Link
              to="/backup"
              className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-3.5 py-2 font-medium hover:border-[var(--accent)]"
            >
              Xuất / Nhập dữ liệu học tập
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
};
