import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, BookmarkCheck, FlaskConical, ImageIcon, Pin, Search, X } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { togglePinnedCourse, usePinnedCourses } from '../../lib/pinnedCourses';
import { stripVietnameseAccents } from '../../lib/text';
import { db } from '../../storage/db';
import type { CourseMeta, LessonMeta } from '../../types/curriculum';
import { CourseGlyph } from './CourseGlyph';

const LESSONS_BY_COURSE = new Map<string, LessonMeta[]>();
for (const l of [...curriculum.lessons].sort((a, b) => a.order - b.order)) {
  const list = LESSONS_BY_COURSE.get(l.course) ?? [];
  list.push(l);
  LESSONS_BY_COURSE.set(l.course, list);
}
const COURSE_OF_LESSON = new Map(curriculum.lessons.map((l) => [l.id, l.course]));
const COURSES = new Map<string, CourseMeta>(curriculum.courses.map((c) => [c.id, c]));
const lessonsOf = (courseId: string) => LESSONS_BY_COURSE.get(courseId) ?? [];
const lessonById = (id: string) => curriculum.lessons.find((l) => l.id === id);

const norm = stripVietnameseAccents;
const COURSE_HAY = new Map(
  curriculum.courses.map((c) => [
    c.id,
    norm([c.shortTitle, c.title, c.englishTitle, ...(c.aliases ?? [])].join(' | ')),
  ]),
);
const LESSON_HAY = new Map(
  curriculum.lessons.map((l) => [l.id, norm([l.title, l.englishTitle, ...l.tags].join(' | '))]),
);

/** Courses and lessons whose names hold every word typed; title hits rank first. */
function filterCatalog(query: string): { courses: CourseMeta[]; lessons: LessonMeta[] } {
  const q = norm(query.trim());
  if (!q) return { courses: [], lessons: [] };
  const tokens = q.split(/\s+/).filter(Boolean);
  const courses = curriculum.courses
    .filter((c) => tokens.every((t) => COURSE_HAY.get(c.id)!.includes(t)))
    .sort((a, b) => Number(norm(b.shortTitle).includes(q)) - Number(norm(a.shortTitle).includes(q)));
  const scored: { l: LessonMeta; s: number }[] = [];
  for (const l of curriculum.lessons) {
    const hay = LESSON_HAY.get(l.id)!;
    if (!tokens.every((t) => hay.includes(t))) continue;
    const title = norm(`${l.title} ${l.englishTitle}`);
    scored.push({ l, s: (title.includes(q) ? 4 : 0) + tokens.filter((t) => title.includes(t)).length });
  }
  scored.sort((a, b) => b.s - a.s || a.l.order - b.l.order);
  return { courses, lessons: scored.slice(0, 8).map((x) => x.l) };
}

const GroupTitle: React.FC<{ id: string; children: React.ReactNode; note?: string }> = ({ id, children, note }) => (
  <div className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
    <h2 id={id} className="m-0 scroll-mt-[calc(var(--header-h)+1rem)] text-[0.8rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
      {children}
    </h2>
    {note && <p className="m-0 text-[0.8rem] text-[var(--text-muted)]">{note}</p>}
  </div>
);

const CourseItem: React.FC<{ course: CourseMeta; done: number; pinned: boolean }> = ({ course, done, pinned }) => {
  const lessons = lessonsOf(course.id);
  const total = lessons.length;
  const finished = total > 0 && done >= total;
  const meta = [
    `${total} bài`,
    course.pathStep ? `bước ${course.pathStep}` : null,
    course.textbook ? 'giáo trình' : null,
    finished ? 'đã học xong' : done > 0 ? `đã học ${done}` : null,
  ].filter(Boolean);
  // Phones: two columns, glyph above the title, no blurb, so every course fits in a short scroll.
  // Wider screens: glyph beside the title and a one-line blurb.
  return (
    <li className="group relative flex flex-col gap-1.5 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-2.5 transition-colors hover:border-[var(--accent)] sm:flex-row sm:items-start sm:gap-3 sm:py-3 sm:pr-10">
      <CourseGlyph courseId={course.id} className="h-8 w-8 shrink-0 text-[var(--text-secondary)] sm:mt-0.5 sm:h-10 sm:w-10" />
      <div className="min-w-0 flex-1">
        <Link
          to={`/course/${course.id}`}
          data-testid="home-course"
          className="block text-[0.95rem] font-semibold leading-snug text-[var(--text-primary)] after:absolute after:inset-0 after:rounded-xl after:content-[''] group-hover:text-[var(--accent)] sm:text-base"
        >
          {course.shortTitle}
        </Link>
        {(course.blurb ?? course.pathBlurb) && (
          <p className="m-0 mt-0.5 hidden text-[0.86rem] leading-snug text-[var(--text-secondary)] sm:line-clamp-2">
            {course.blurb ?? course.pathBlurb}
          </p>
        )}
        <p className="m-0 mt-0.5 text-[0.76rem] text-[var(--text-muted)] sm:mt-1">{meta.join(' · ')}</p>
        {done > 0 && !finished && (
          <span className="mt-1.5 block h-1 w-full max-w-[10rem] overflow-hidden rounded-full bg-[var(--bg-subtle)]" aria-hidden="true">
            <span className="block h-full rounded-full bg-[var(--success)]" style={{ width: `${Math.round((done / total) * 100)}%` }} />
          </span>
        )}
      </div>
      <button
        type="button"
        onClick={() => togglePinnedCourse(course.id)}
        aria-pressed={pinned}
        aria-label={pinned ? `Bỏ ghim ${course.shortTitle}` : `Ghim ${course.shortTitle} lên đầu`}
        title={pinned ? 'Bỏ ghim' : 'Ghim lên đầu'}
        className={`absolute right-1 top-1 z-[1] inline-flex h-9 w-9 items-center justify-center rounded-full transition-colors hover:bg-[var(--bg-subtle)] sm:right-1.5 sm:top-2 ${
          pinned ? 'text-[var(--accent)]' : 'text-[var(--text-muted)] opacity-60 group-hover:opacity-100 focus-visible:opacity-100'
        }`}
      >
        <Pin className={`h-4 w-4 ${pinned ? 'fill-current' : ''}`} aria-hidden="true" />
      </button>
    </li>
  );
};

const PRACTICE: { to: string; title: string; text: string; icon: React.ReactNode }[] = [
  {
    to: '/playground',
    title: 'Phòng mô phỏng',
    text: 'Đổi tham số và xem token, RAG, agent, harness chạy từng bước. Chạy trên trình duyệt, không gọi mô hình thật.',
    icon: <FlaskConical className="h-5 w-5" aria-hidden="true" />,
  },
  {
    to: '/lab',
    title: 'Phòng thí nghiệm ảnh',
    text: 'Lọc, cân bằng histogram, tách ngưỡng trên ảnh mẫu hoặc ảnh của bạn. Ảnh không rời máy.',
    icon: <ImageIcon className="h-5 w-5" aria-hidden="true" />,
  },
  {
    to: '/review',
    title: 'Ôn tập và bài đã lưu',
    text: 'Bài cần ôn lại, ghi chú và dấu trang của bạn.',
    icon: <BookmarkCheck className="h-5 w-5" aria-hidden="true" />,
  },
];

export const HomePage: React.FC = () => {
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []);
  const pinned = usePinnedCourses();
  const [query, setQuery] = useState('');

  const progressById = useMemo(() => new Map((allProgress ?? []).map((p) => [p.lessonId, p])), [allProgress]);
  // Counted through the current curriculum, so a lesson that moved course is counted where it is now.
  const doneByCourse = useMemo(() => {
    const m = new Map<string, number>();
    for (const p of allProgress ?? []) {
      const course = COURSE_OF_LESSON.get(p.lessonId);
      if (course && p.completionState === 'COMPLETED') m.set(course, (m.get(course) ?? 0) + 1);
    }
    return m;
  }, [allProgress]);

  // Pinned courses first, then courses with lessons opened, most recent first.
  const mine = useMemo(() => {
    const recent = new Map<string, string>();
    for (const p of allProgress ?? []) {
      const course = COURSE_OF_LESSON.get(p.lessonId);
      if (!course) continue;
      if ((recent.get(course) ?? '') < p.lastOpenedAt) recent.set(course, p.lastOpenedAt);
    }
    const byRecent = [...recent.entries()].sort((a, b) => b[1].localeCompare(a[1])).map(([c]) => c);
    const ids = [...pinned.filter((c) => COURSES.has(c)), ...byRecent];
    return [...new Set(ids)].slice(0, 6).map((id) => COURSES.get(id)!);
  }, [allProgress, pinned]);

  const last = prefs?.lastLessonId ? lessonById(prefs.lastLessonId) : undefined;
  const lastProgress = last ? progressById.get(last.id) : undefined;
  const lastCourse = last ? COURSES.get(last.course) : undefined;
  const hasProgress = (allProgress?.length ?? 0) > 0;
  const firstLesson = lessonsOf('ai-basics')[0];

  const found = useMemo(() => filterCatalog(query), [query]);
  const searching = query.trim().length > 0;
  const pinnedSet = new Set(pinned);

  const renderCourses = (list: CourseMeta[]) => (
    <ul className="m-0 grid list-none grid-cols-2 gap-2 p-0 sm:gap-2.5 lg:grid-cols-3">
      {list.map((c) => (
        <CourseItem key={c.id} course={c} done={doneByCourse.get(c.id) ?? 0} pinned={pinnedSet.has(c.id)} />
      ))}
    </ul>
  );

  return (
    <div className="mx-auto w-full max-w-[72rem] px-4 pb-20 pt-6 sm:px-8 sm:pt-10">
      <header className="mb-5 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div className="min-w-0">
          <h1 className="m-0 text-[1.7rem] font-semibold leading-tight tracking-[-0.02em] sm:text-[2.1rem]">Học AI cùng Tùng</h1>
          <p className="m-0 mt-1.5 max-w-[34rem] text-[0.95rem] leading-relaxed text-[var(--text-secondary)]">
            Bài giảng tiếng Việt ngắn, nhiều hình, từ học máy tới agent. Chọn một môn để bắt đầu.
          </p>
        </div>

        {last ? (
          <Link
            to={`/lesson/${last.id}`}
            aria-label={`Tiếp tục học: ${last.title}`}
            className="group flex min-w-0 items-center gap-3 rounded-xl bg-[var(--accent)] px-4 py-3 text-[var(--on-accent)] transition-colors hover:bg-[var(--accent-strong)] lg:max-w-[28rem]"
          >
            <span className="min-w-0 flex-1">
              <span className="block text-[0.74rem] font-medium opacity-85">Đang học · {lastCourse?.shortTitle}</span>
              <span className="block truncate font-semibold leading-snug">{last.title}</span>
              {lastProgress && lastProgress.readingPosition > 0.02 && lastProgress.completionState !== 'COMPLETED' && (
                <span className="mt-1.5 block h-1 overflow-hidden rounded-full bg-white/25 dark:bg-black/20" aria-hidden="true">
                  <span
                    className="block h-full rounded-full bg-white dark:bg-[#10172a]"
                    style={{ width: `${Math.round(lastProgress.readingPosition * 100)}%` }}
                  />
                </span>
              )}
            </span>
            <span className="flex shrink-0 items-center gap-1 text-[0.86rem] font-semibold">
              Tiếp tục
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" aria-hidden="true" />
            </span>
          </Link>
        ) : (
          !hasProgress &&
          firstLesson && (
            <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2.5 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] px-4 py-3 lg:max-w-[28rem]">
              <span className="min-w-0 flex-1 basis-[13rem] text-[0.88rem] leading-snug text-[var(--text-secondary)]">
                Mới học AI? Bắt đầu từ <span className="font-medium text-[var(--text-primary)]">{firstLesson.title}</span>, {firstLesson.estimatedMinutes} phút.
              </span>
              <Link
                to={`/lesson/${firstLesson.id}`}
                className="inline-flex shrink-0 items-center gap-1 rounded-full bg-[var(--accent)] px-3.5 py-2 text-[0.84rem] font-semibold text-[var(--on-accent)] hover:bg-[var(--accent-strong)]"
              >
                Đọc bài đầu tiên
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
            </div>
          )
        )}
      </header>

      <div className="relative mb-7">
        <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" aria-hidden="true" />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Tìm môn hoặc bài: XLA, KNN, RAG, harness..."
          aria-label="Tìm môn hoặc bài học"
          data-testid="home-filter"
          className="h-11 w-full rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] pl-10 pr-10 text-[0.95rem] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none [&::-webkit-search-cancel-button]:hidden"
        />
        {searching && (
          <button
            type="button"
            onClick={() => setQuery('')}
            aria-label="Xóa ô tìm"
            className="absolute right-1.5 top-1/2 inline-flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full text-[var(--text-muted)] hover:bg-[var(--bg-subtle)]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>

      {searching ? (
        <div aria-live="polite">
          {found.courses.length > 0 && (
            <section aria-labelledby="ket-qua-mon" className="mb-7">
              <GroupTitle id="ket-qua-mon">Môn học</GroupTitle>
              {renderCourses(found.courses)}
            </section>
          )}
          {found.lessons.length > 0 && (
            <section aria-labelledby="ket-qua-bai" className="mb-7">
              <GroupTitle id="ket-qua-bai">Bài học</GroupTitle>
              <ul className="m-0 grid list-none gap-x-6 p-0 sm:grid-cols-2">
                {found.lessons.map((l) => (
                  <li key={l.id}>
                    <Link
                      to={`/lesson/${l.id}`}
                      className="group -mx-2 flex items-baseline gap-2 rounded-lg px-2 py-2 hover:bg-[var(--bg-subtle)]"
                    >
                      <span className="min-w-0 flex-1">
                        <span className="block font-medium leading-snug text-[var(--text-primary)] group-hover:text-[var(--accent)]">{l.title}</span>
                        <span className="block text-[0.76rem] text-[var(--text-muted)]">
                          {COURSES.get(l.course)?.shortTitle} · {l.estimatedMinutes} phút
                        </span>
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            </section>
          )}
          {found.courses.length === 0 && found.lessons.length === 0 && (
            <p className="m-0 mb-4 text-[0.92rem] text-[var(--text-secondary)]">Không có môn hay tên bài nào khớp.</p>
          )}
          <Link
            to={`/search?q=${encodeURIComponent(query.trim())}`}
            className="inline-flex items-center gap-1.5 text-[0.9rem] font-medium text-[var(--accent)] hover:underline"
          >
            Tìm “{query.trim()}” trong nội dung các bài
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Link>
        </div>
      ) : (
        <>
          {/* Phones and tablets show the groups one under another: a row of jumps saves a long scroll.
              On phones it stays one line and scrolls sideways inside itself, so the first course stays on screen. */}
          <nav
            aria-label="Nhảy tới nhóm môn"
            className="-mx-4 -mt-3 mb-5 flex gap-1.5 overflow-x-auto px-4 pb-1 [scrollbar-width:none] sm:mx-0 sm:mb-7 sm:flex-wrap sm:overflow-visible sm:px-0 lg:hidden"
          >
            {curriculum.homeGroups.map((g) => (
              <button
                key={g.id}
                type="button"
                onClick={() => document.getElementById(`nhom-${g.id}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                className="shrink-0 whitespace-nowrap rounded-full border border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-1.5 text-[0.82rem] font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--text-primary)]"
              >
                {g.title}
              </button>
            ))}
          </nav>

          {mine.length > 0 && (
            <section aria-labelledby="mon-cua-ban" className="mb-8">
              <GroupTitle id="mon-cua-ban" note="Môn bạn đã ghim hoặc đang đọc">
                Môn của bạn
              </GroupTitle>
              {renderCourses(mine)}
            </section>
          )}

          {curriculum.homeGroups.map((g) => {
            const list = g.courses.map((id) => COURSES.get(id)).filter((c): c is CourseMeta => Boolean(c) && lessonsOf(c!.id).length > 0);
            if (!list.length) return null;
            return (
              <section key={g.id} aria-labelledby={`nhom-${g.id}`} className="mb-8">
                <GroupTitle id={`nhom-${g.id}`} note={g.note}>
                  {g.title}
                </GroupTitle>
                {renderCourses(list)}
              </section>
            );
          })}

          <section aria-labelledby="thuc-hanh" className="mb-4">
            <GroupTitle id="thuc-hanh">Thực hành và ôn tập</GroupTitle>
            <ul className="m-0 grid list-none gap-2.5 p-0 sm:grid-cols-2 lg:grid-cols-3">
              {PRACTICE.map((p) => (
                <li key={p.to}>
                  <Link
                    to={p.to}
                    className="group flex h-full items-start gap-3 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] px-3.5 py-3 transition-colors hover:border-[var(--accent)]"
                  >
                    <span className="mt-0.5 text-[var(--accent)]">{p.icon}</span>
                    <span className="min-w-0 flex-1">
                      <span className="block font-semibold leading-snug text-[var(--text-primary)] group-hover:text-[var(--accent)]">{p.title}</span>
                      <span className="mt-0.5 block text-[0.86rem] leading-snug text-[var(--text-secondary)]">{p.text}</span>
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
};
