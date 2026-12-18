import React, { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { db } from '../../storage/db';
import type { CourseMeta } from '../../types/curriculum';

const lessonsOf = (courseId: string) =>
  curriculum.lessons.filter((l) => l.course === courseId).sort((a, b) => a.order - b.order);

const CourseRow: React.FC<{ course: CourseMeta; done: number; feature?: boolean }> = ({ course, done, feature }) => {
  const total = lessonsOf(course.id).length;
  return (
    <Link
      to={`/course/${course.id}`}
      className={`group flex items-start gap-4 rounded-xl px-4 py-4 transition-colors hover:bg-[var(--bg-surface)] sm:px-5 ${
        feature ? 'border border-[var(--border-color)] bg-[var(--bg-surface)] py-5 hover:border-[var(--accent)]' : ''
      }`}
    >
      <span className="block min-w-0 flex-1">
        <span className={`block font-semibold text-[var(--text-primary)] ${feature ? 'text-[1.2rem]' : 'text-[1.02rem]'}`}>
          {course.shortTitle}
        </span>
        <span className="mt-1 block line-clamp-2 text-[0.88rem] leading-relaxed text-[var(--text-secondary)]">{course.description}</span>
        <span className="mt-2 block text-[0.78rem] text-[var(--text-muted)]">
          {total} bài
          {done > 0 && (
            <span>
              {' · '}đã học {done}
            </span>
          )}
          {course.textbook && <span>{' · '}theo giáo trình trên lớp</span>}
        </span>
      </span>
      <ArrowRight
        className="mt-1 h-4 w-4 shrink-0 text-[var(--text-muted)] transition-transform group-hover:translate-x-0.5 group-hover:text-[var(--accent)]"
        aria-hidden="true"
      />
    </Link>
  );
};

export const HomePage: React.FC = () => {
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []);

  const doneByCourse = useMemo(() => {
    const m = new Map<string, number>();
    for (const p of allProgress ?? []) {
      if (p.completionState === 'COMPLETED') m.set(p.courseId, (m.get(p.courseId) ?? 0) + 1);
    }
    return m;
  }, [allProgress]);

  const last = prefs?.lastLessonId ? curriculum.lessons.find((l) => l.id === prefs.lastLessonId) : undefined;
  const lastProgress = last ? allProgress?.find((p) => p.lessonId === last.id) : undefined;
  const lastCourse = last ? curriculum.courses.find((c) => c.id === last.course) : undefined;

  const stages = useMemo(() => {
    const map = new Map<number, { stage: number; title: string; courses: CourseMeta[] }>();
    for (const c of [...curriculum.courses].sort((a, b) => a.order - b.order)) {
      const g = map.get(c.stage) ?? { stage: c.stage, title: c.stageTitle, courses: [] };
      g.courses.push(c);
      map.set(c.stage, g);
    }
    return [...map.values()].sort((a, b) => a.stage - b.stage);
  }, []);

  const [classStage, ...selfStudy] = stages;

  return (
    <div className="mx-auto w-full max-w-[46rem] px-5 pb-24 pt-10 sm:px-8 sm:pt-16">
      <header className="mb-10">
        <h1 className="m-0 text-[2rem] font-semibold leading-tight tracking-[-0.02em] sm:text-[2.5rem]">Học AI cùng Tùng</h1>
        <p className="m-0 mt-3 max-w-[36rem] font-[family-name:var(--font-reading)] text-[1.1rem] leading-relaxed text-[var(--text-secondary)]">
          Bài giảng tiếng Việt về xử lý ảnh, học máy và học sâu. Mỗi bài đi từ trực giác tới công thức, tính tay trên những con
          số nhỏ, rồi cho bạn tự xoay núm trên mô phỏng.
        </p>
      </header>

      {last && (
        <section aria-labelledby="tiep-tuc" className="mb-12">
          <h2 id="tiep-tuc" className="sr-only">
            Tiếp tục
          </h2>
          <Link
            to={`/lesson/${last.id}`}
            aria-label={`Tiếp tục học: ${last.title}`}
            className="group block rounded-2xl bg-[var(--accent)] px-5 py-5 text-white transition-colors hover:bg-[var(--accent-strong)] dark:text-[#10172a] sm:px-6"
          >
            <span className="text-[0.78rem] font-medium opacity-80">
              Đọc tiếp · {lastCourse?.shortTitle}
            </span>
            <span className="mt-1 flex items-center justify-between gap-4">
              <span className="text-[1.2rem] font-semibold leading-snug">{last.title}</span>
              <ArrowRight className="h-5 w-5 shrink-0 transition-transform group-hover:translate-x-1" aria-hidden="true" />
            </span>
            {lastProgress && lastProgress.readingPosition > 0.02 && lastProgress.completionState !== 'COMPLETED' && (
              <span className="mt-3 block h-1 overflow-hidden rounded-full bg-white/25 dark:bg-black/20" aria-hidden="true">
                <span
                  className="block h-full rounded-full bg-white dark:bg-[#10172a]"
                  style={{ width: `${Math.round(lastProgress.readingPosition * 100)}%` }}
                />
              </span>
            )}
          </Link>
        </section>
      )}

      {classStage && (
        <section aria-labelledby="mon-tren-lop" className="mb-12">
          <h2 id="mon-tren-lop" className="m-0 mb-3 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
            {classStage.title}
          </h2>
          <div className="space-y-3">
            {classStage.courses.map((c) => (
              <CourseRow key={c.id} course={c} done={doneByCourse.get(c.id) ?? 0} feature />
            ))}
          </div>
        </section>
      )}

      <section aria-labelledby="tu-hoc">
        <h2 id="tu-hoc" className="m-0 text-[1.35rem] font-semibold tracking-[-0.01em]">
          Lộ trình tự học
        </h2>
        <p className="m-0 mt-1 text-[0.9rem] text-[var(--text-secondary)]">
          Từ Python và dữ liệu tới học máy, học sâu và đưa mô hình vào sử dụng.
        </p>
        {selfStudy.map((g) => (
          <div key={g.stage} className="mt-8">
            <h3 className="m-0 mb-1 px-4 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)] sm:px-5">
              {g.title.replace(/^Giai đoạn \d+:\s*/, '')}
            </h3>
            <div className="-mx-1 divide-y divide-[var(--border-color)]">
              {g.courses.map((c) => (
                <CourseRow key={c.id} course={c} done={doneByCourse.get(c.id) ?? 0} />
              ))}
            </div>
          </div>
        ))}
      </section>
    </div>
  );
};
