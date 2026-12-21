import React, { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, Check, FlaskConical } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { db } from '../../storage/db';
import type { CourseMeta, LessonMeta } from '../../types/curriculum';

const lessonsOf = (courseId: string) =>
  curriculum.lessons.filter((l) => l.course === courseId).sort((a, b) => a.order - b.order);

const courseById = (id: string) => curriculum.courses.find((c) => c.id === id);
const lessonById = (id: string) => curriculum.lessons.find((l) => l.id === id);

/** Shortcuts for learners who already know where they want to go. */
const JUMPS: { lessonId: string; label: string }[] = [
  { lessonId: 'llm-01', label: 'Muốn hiểu LLM' },
  { lessonId: 'agt-01', label: 'Muốn làm việc với AI Agent' },
  { lessonId: 'hns-01', label: 'Chuẩn bị xây agent harness' },
];

const PathStep: React.FC<{ course: CourseMeta; done: number; isLast: boolean }> = ({ course, done, isLast }) => {
  const lessons = lessonsOf(course.id);
  const minutes = lessons.reduce((s, l) => s + l.estimatedMinutes, 0);
  const finished = lessons.length > 0 && done >= lessons.length;
  return (
    <li className="relative flex gap-4 pb-7 last:pb-0">
      {!isLast && <span className="absolute bottom-0 left-[0.95rem] top-9 w-px bg-[var(--border-strong)]" aria-hidden="true" />}
      <span
        className={`relative z-[1] flex h-[1.9rem] w-[1.9rem] shrink-0 items-center justify-center rounded-full text-[0.85rem] font-semibold ${
          finished
            ? 'bg-[var(--success)] text-white dark:text-[#10172a]'
            : done > 0
              ? 'bg-[var(--accent)] text-white dark:text-[#10172a]'
              : 'border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
        }`}
        aria-hidden="true"
      >
        {finished ? <Check className="h-4 w-4" /> : course.pathStep}
      </span>
      <Link to={`/course/${course.id}`} className="group block min-w-0 flex-1 pt-0.5">
        <span className="flex items-center gap-2">
          <span className="text-[1.08rem] font-semibold text-[var(--text-primary)] group-hover:text-[var(--accent)]">{course.title}</span>
          <ArrowRight
            className="h-4 w-4 shrink-0 text-[var(--text-muted)] transition-transform group-hover:translate-x-0.5 group-hover:text-[var(--accent)]"
            aria-hidden="true"
          />
        </span>
        <span className="mt-0.5 block text-[0.92rem] leading-relaxed text-[var(--text-secondary)]">{course.pathBlurb ?? course.description}</span>
        <span className="mt-1 block text-[0.78rem] text-[var(--text-muted)]">
          {lessons.length} bài · khoảng {minutes} phút
          {done > 0 && !finished && ` · đã học ${done}`}
          {finished && ' · đã học xong'}
        </span>
      </Link>
    </li>
  );
};

const LessonRow: React.FC<{ lesson: LessonMeta; hint?: string }> = ({ lesson, hint }) => {
  const course = courseById(lesson.course);
  return (
    <Link to={`/lesson/${lesson.id}`} className="group -mx-3 flex items-baseline gap-3 rounded-lg px-3 py-2.5 transition-colors hover:bg-[var(--bg-surface)]">
      <span className="min-w-0 flex-1">
        {hint && <span className="block text-[0.75rem] font-medium text-[var(--text-muted)]">{hint}</span>}
        <span className="block font-medium leading-snug text-[var(--text-primary)] group-hover:text-[var(--accent)]">{lesson.title}</span>
        <span className="mt-0.5 block text-[0.78rem] text-[var(--text-muted)]">
          {course?.shortTitle} · {lesson.estimatedMinutes} phút
        </span>
      </span>
      <ArrowRight className="h-4 w-4 shrink-0 self-center text-[var(--text-muted)] group-hover:text-[var(--accent)]" aria-hidden="true" />
    </Link>
  );
};

const SectionTitle: React.FC<{ id: string; children: React.ReactNode }> = ({ id, children }) => (
  <h2 id={id} className="m-0 mb-3 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
    {children}
  </h2>
);

export const HomePage: React.FC = () => {
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []);

  const progressById = useMemo(() => new Map((allProgress ?? []).map((p) => [p.lessonId, p])), [allProgress]);
  const doneByCourse = useMemo(() => {
    const m = new Map<string, number>();
    for (const p of allProgress ?? []) {
      if (p.completionState === 'COMPLETED') m.set(p.courseId, (m.get(p.courseId) ?? 0) + 1);
    }
    return m;
  }, [allProgress]);

  const pathCourses = useMemo(
    () =>
      curriculum.courses
        .filter((c) => c.pathStep && lessonsOf(c.id).length > 0)
        .sort((a, b) => (a.pathStep ?? 0) - (b.pathStep ?? 0)),
    [],
  );
  const classCourses = curriculum.courses.filter((c) => c.stage === 0);
  const libraryStages = useMemo(() => {
    const map = new Map<number, { title: string; courses: CourseMeta[] }>();
    for (const c of [...curriculum.courses].sort((a, b) => a.order - b.order)) {
      if (c.pathStep || c.stage === 0) continue;
      const g = map.get(c.stage) ?? { title: c.stageTitle.replace(/^Giai đoạn \d+:\s*/, ''), courses: [] };
      g.courses.push(c);
      map.set(c.stage, g);
    }
    return [...map.values()];
  }, []);

  const last = prefs?.lastLessonId ? lessonById(prefs.lastLessonId) : undefined;
  const lastProgress = last ? progressById.get(last.id) : undefined;
  const lastCourse = last ? courseById(last.course) : undefined;
  const hasProgress = (allProgress?.length ?? 0) > 0;
  const firstLesson = pathCourses[0] ? lessonsOf(pathCourses[0].id)[0] : undefined;

  // Five minutes: short lessons along the path that are not finished yet, in path order.
  const quickReads = useMemo(() => {
    const picks: LessonMeta[] = [];
    for (const c of pathCourses) {
      const next = lessonsOf(c.id).find(
        (l) => l.estimatedMinutes <= 6 && progressById.get(l.id)?.completionState !== 'COMPLETED' && l.id !== last?.id,
      );
      if (next) picks.push(next);
      if (picks.length === 3) break;
    }
    return picks;
  }, [pathCourses, progressById, last?.id]);

  const jumps = JUMPS.map((j) => ({ ...j, lesson: lessonById(j.lessonId) })).filter((j) => j.lesson);

  return (
    <div className="mx-auto w-full max-w-[46rem] px-5 pb-24 pt-10 sm:px-8 sm:pt-16">
      <header className="mb-10">
        <h1 className="m-0 text-[2rem] font-semibold leading-tight tracking-[-0.02em] sm:text-[2.5rem]">Học AI cùng Tùng</h1>
        <p className="m-0 mt-3 max-w-[36rem] font-[family-name:var(--font-reading)] text-[1.1rem] leading-relaxed text-[var(--text-secondary)]">
          Bài giảng tiếng Việt ngắn, cho sinh viên muốn hiểu bản chất AI và làm việc được với nó: từ học máy cơ bản tới LLM, AI
          Agent và cách xây phần mềm bao quanh một agent.
        </p>
      </header>

      {last ? (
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
      ) : (
        !hasProgress &&
        firstLesson && (
          <section aria-labelledby="bat-dau" className="mb-12 rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] px-5 py-5 sm:px-6">
            <h2 id="bat-dau" className="m-0 text-[1.05rem] font-semibold">
              Mới bắt đầu?
            </h2>
            <p className="m-0 mt-1.5 text-[0.92rem] leading-relaxed text-[var(--text-secondary)]">
              Đi theo lộ trình bên dưới từ bước 1. Bài đầu tiên chỉ mất {firstLesson.estimatedMinutes} phút và không cần biết gì trước.
            </p>
            <Link
              to={`/lesson/${firstLesson.id}`}
              className="mt-4 inline-flex items-center gap-2 rounded-full bg-[var(--accent)] px-5 py-2.5 text-[0.9rem] font-semibold text-white transition-colors hover:bg-[var(--accent-strong)] dark:text-[#10172a]"
            >
              Đọc bài đầu tiên
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Link>
          </section>
        )
      )}

      {pathCourses.length > 0 && (
        <section aria-labelledby="lo-trinh" className="mb-12">
          <SectionTitle id="lo-trinh">Lộ trình</SectionTitle>
          <ol className="m-0 list-none p-0">
            {pathCourses.map((c, i) => (
              <PathStep key={c.id} course={c} done={doneByCourse.get(c.id) ?? 0} isLast={i === pathCourses.length - 1} />
            ))}
          </ol>
        </section>
      )}

      {(quickReads.length > 0 || jumps.length > 0) && (
        <div className="mb-12 grid gap-10 sm:grid-cols-2 sm:gap-8">
          {quickReads.length > 0 && (
            <section aria-labelledby="nam-phut">
              <SectionTitle id="nam-phut">Có 5 phút?</SectionTitle>
              <div>
                {quickReads.map((l) => (
                  <LessonRow key={l.id} lesson={l} />
                ))}
              </div>
            </section>
          )}
          {jumps.length > 0 && (
            <section aria-labelledby="di-thang">
              <SectionTitle id="di-thang">Đi thẳng tới</SectionTitle>
              <div>
                {jumps.map((j) => (
                  <LessonRow key={j.lessonId} lesson={j.lesson!} hint={j.label} />
                ))}
              </div>
            </section>
          )}
        </div>
      )}

      <section aria-labelledby="mo-phong" className="mb-12">
        <Link
          to="/playground"
          className="group flex items-start gap-4 rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] px-5 py-4 transition-colors hover:border-[var(--accent)]"
        >
          <FlaskConical className="mt-0.5 h-5 w-5 shrink-0 text-[var(--accent)]" aria-hidden="true" />
          <span className="min-w-0 flex-1">
            <span id="mo-phong" className="block font-semibold text-[var(--text-primary)]">
              Phòng mô phỏng
            </span>
            <span className="mt-0.5 block text-[0.9rem] leading-relaxed text-[var(--text-secondary)]">
              Tự tay xoay núm: tách token, chỉnh temperature, xem RAG tìm tài liệu, chạy từng bước một agent và gỡ lỗi một harness. Chạy
              ngay trên trình duyệt, không gọi mô hình thật.
            </span>
          </span>
          <ArrowRight className="mt-1 h-4 w-4 shrink-0 text-[var(--text-muted)] group-hover:text-[var(--accent)]" aria-hidden="true" />
        </Link>
      </section>

      {classCourses.length > 0 && (
        <section aria-labelledby="mon-tren-lop" className="mb-12">
          <SectionTitle id="mon-tren-lop">Môn học trên lớp</SectionTitle>
          {classCourses.map((c) => (
            <Link
              key={c.id}
              to={`/course/${c.id}`}
              className="group -mx-3 flex items-start gap-4 rounded-lg px-3 py-2.5 transition-colors hover:bg-[var(--bg-surface)]"
            >
              <span className="min-w-0 flex-1">
                <span className="block font-semibold text-[var(--text-primary)] group-hover:text-[var(--accent)]">{c.shortTitle}</span>
                <span className="mt-0.5 block text-[0.88rem] leading-relaxed text-[var(--text-secondary)]">{c.description}</span>
                <span className="mt-1 block text-[0.78rem] text-[var(--text-muted)]">
                  {lessonsOf(c.id).length} bài · theo giáo trình trên lớp
                  {(doneByCourse.get(c.id) ?? 0) > 0 && ` · đã học ${doneByCourse.get(c.id)}`}
                </span>
              </span>
              <ArrowRight className="mt-1 h-4 w-4 shrink-0 text-[var(--text-muted)] group-hover:text-[var(--accent)]" aria-hidden="true" />
            </Link>
          ))}
        </section>
      )}

      {libraryStages.length > 0 && (
        <section aria-labelledby="thuc-hanh-code">
          <SectionTitle id="thuc-hanh-code">Thực hành có code</SectionTitle>
          <p className="m-0 mb-4 text-[0.9rem] leading-relaxed text-[var(--text-secondary)]">
            Các module dài hơn với code Python đã chạy thật, notebook và bài tập. Dùng khi bạn muốn tự tay làm, sau khi đã hiểu ý tưởng ở lộ
            trình chính.
          </p>
          <div className="grid gap-x-8 gap-y-6 sm:grid-cols-2">
            {libraryStages.map((g) => (
              <div key={g.title}>
                <h3 className="m-0 mb-1 text-[0.82rem] font-semibold text-[var(--text-primary)]">{g.title}</h3>
                <ul className="m-0 list-none p-0">
                  {g.courses.map((c) => (
                    <li key={c.id}>
                      <Link
                        to={`/course/${c.id}`}
                        className="flex items-baseline justify-between gap-3 py-1 text-[0.9rem] text-[var(--text-secondary)] hover:text-[var(--accent)]"
                      >
                        <span>{c.shortTitle}</span>
                        <span className="shrink-0 text-[0.76rem] tabular-nums text-[var(--text-muted)]">
                          {(doneByCourse.get(c.id) ?? 0) > 0 ? `${doneByCourse.get(c.id)}/` : ''}
                          {lessonsOf(c.id).length} bài
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
};
