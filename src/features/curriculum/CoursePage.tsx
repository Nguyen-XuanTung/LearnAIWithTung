import React, { useMemo } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, Check, FlaskConical, PenLine } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { type StudyPath, courseHasPaths, formatStudyTime, lessonsOnPath, setStudyPath, useStudyPath } from '../../lib/studyPath';
import { db } from '../../storage/db';
import type { CourseChapter, LessonMeta } from '../../types/curriculum';
import type { LessonProgressRecord } from '../../types/progress';

/** "3" -> "Chương 3", "3.4" -> "Mục 3.4", "Phụ lục A" stays as written. */
const chapterLabel = (chapter: string) =>
  /^\d+$/.test(chapter) ? `Chương ${chapter}` : /^\d/.test(chapter) ? `Mục ${chapter}` : chapter;

const Status: React.FC<{ rec?: LessonProgressRecord }> = ({ rec }) => {
  if (rec?.completionState === 'COMPLETED') {
    return (
      <span className="inline-flex items-center gap-1 text-[var(--success)]">
        <Check className="h-3.5 w-3.5" aria-hidden="true" />
        Đã học
      </span>
    );
  }
  if (rec) return <span>Đang đọc</span>;
  return null;
};

const LessonLink: React.FC<{
  lesson: LessonMeta;
  number?: string;
  chapter?: string;
  pages?: string;
  rec?: LessonProgressRecord;
  compact?: boolean;
  /** Mark a lesson outside the core path in the full path. */
  later?: boolean;
}> = ({ lesson, number, chapter, pages, rec, compact, later }) => (
  <Link
    to={`/lesson/${lesson.id}`}
    className={`group -mx-4 flex gap-4 rounded-xl px-4 transition-colors hover:bg-[var(--bg-surface)] ${compact ? 'py-2.5' : 'py-4'}`}
  >
    {number && (
      <span className="w-7 shrink-0 pt-0.5 text-right text-[0.85rem] tabular-nums text-[var(--text-muted)]">{number}</span>
    )}
    <span className="min-w-0 flex-1">
      <span className="block font-semibold leading-snug text-[var(--text-primary)] group-hover:text-[var(--accent)]">{lesson.title}</span>
      {lesson.lede && !compact && (
        <span className="mt-1 block text-[0.88rem] leading-relaxed text-[var(--text-secondary)]">{lesson.lede}</span>
      )}
      <span className="mt-1.5 block text-[0.76rem] text-[var(--text-muted)]">
        {[
          chapter ? chapterLabel(chapter) : null,
          pages ? `tr. ${pages}` : null,
          compact || !pages ? `${lesson.estimatedMinutes} phút` : null,
          later ? 'đọc sau' : lesson.isSupplementary && lesson.core === undefined ? 'Không bắt buộc' : null,
        ]
          .filter(Boolean)
          .join(' · ')}
        {rec && (
          <>
            {' · '}
            <Status rec={rec} />
          </>
        )}
      </span>
    </span>
  </Link>
);

/** One textbook chapter: folded unless it holds the lesson to read next, so the page opens short. */
const ChapterSection: React.FC<{
  chapter: CourseChapter;
  byId: Map<string, LessonMeta>;
  progressMap: Map<string, LessonProgressRecord>;
  open: boolean;
  path: StudyPath | null;
}> = ({ chapter, byId, progressMap, open, path }) => {
  const allLessons = chapter.lessons.map((id) => byId.get(id)).filter((l): l is LessonMeta => Boolean(l));
  const exercise = chapter.exercises ? byId.get(chapter.exercises) : undefined;
  const lessons = path ? lessonsOnPath(allLessons, path) : allLessons;
  const later = path === 'core' ? allLessons.filter((l) => l.core === false) : [];
  const start = path ? allLessons.find((l) => l.core) : undefined;
  const all = exercise ? [...allLessons, exercise] : allLessons;
  const done = all.filter((l) => progressMap.get(l.id)?.completionState === 'COMPLETED').length;
  const kind = /^\d+$/.test(chapter.id) ? 'Chương' : 'Phụ lục';
  const countLabel =
    path === 'core'
      ? lessons.length > 0
        ? `${lessons.length} bài cốt lõi${later.length ? `, ${later.length} bài đọc sau` : ''}`
        : `${later.length} bài đọc khi cần`
      : `${allLessons.length} bài`;
  return (
    <details className="chapter group border-b border-[var(--border-color)]" open={open}>
      <summary className="flex cursor-pointer list-none items-start gap-4 py-5 [&::-webkit-details-marker]:hidden">
        <span className="w-[3.6rem] shrink-0 text-[var(--text-muted)]" aria-label={`${kind} ${chapter.id}`}>
          <span className="block whitespace-nowrap text-[0.68rem] font-semibold uppercase tracking-[0.06em]">{kind}</span>
          <span className="block text-[1.6rem] font-semibold leading-none tabular-nums text-[var(--text-secondary)]">
            {chapter.id}
          </span>
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-[1.08rem] font-semibold leading-snug text-[var(--text-primary)] group-hover:text-[var(--accent)]">
            {chapter.title}
          </span>
          <span className="mt-1 block text-[0.8rem] text-[var(--text-muted)]">
            {countLabel} · tr. {chapter.pages}
            {done > 0 && ` · đã học ${done}/${all.length}`}
          </span>
        </span>
        <span aria-hidden="true" className="chapter-chevron mt-1.5 h-2 w-2 shrink-0 border-b-2 border-r-2 border-[var(--text-muted)]" />
      </summary>
      <div className="pb-7 sm:pl-[5.6rem]">
        <p className="m-0 font-[family-name:var(--font-reading)] text-[1rem] leading-relaxed text-[var(--text-secondary)]">{chapter.summary}</p>
        {chapter.goals.length > 0 && (
          <div className="mt-4">
            <p className="m-0 text-[0.8rem] font-semibold text-[var(--text-primary)]">Học xong chương này, bạn cần hiểu</p>
            <ul className="m-0 mt-2 list-none space-y-1.5 p-0 text-[0.9rem] leading-relaxed text-[var(--text-secondary)]">
              {chapter.goals.map((g) => (
                <li key={g} className="flex gap-2.5">
                  <Check className="mt-1 h-4 w-4 shrink-0 text-[var(--accent)]" aria-hidden="true" />
                  <span>{g}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {path === 'full' && start && start.id !== allLessons[0]?.id && (
          <p className="m-0 mt-4 text-[0.88rem] text-[var(--text-secondary)]">
            Nên bắt đầu từ{' '}
            <Link to={`/lesson/${start.id}`} className="font-medium text-[var(--accent)] hover:underline">
              {start.title}
            </Link>
            ; các bài đánh dấu đọc sau có thể để lần đọc thứ hai.
          </p>
        )}
        {lessons.length > 0 && (
          <ol className="m-0 mt-4 list-none p-0">
            {lessons.map((l, i) => (
              <li key={l.id}>
                <LessonLink
                  lesson={l}
                  number={`${i + 1}`}
                  chapter={l.section}
                  pages={l.pages}
                  rec={progressMap.get(l.id)}
                  compact
                  later={path === 'full' && l.core === false}
                />
              </li>
            ))}
          </ol>
        )}
        {later.length > 0 && (
          <div className="mt-4" data-testid="read-later">
            <p className="m-0 text-[0.8rem] font-semibold text-[var(--text-primary)]">
              {lessons.length > 0 ? 'Đọc sau, khi đã nắm các bài trên' : 'Đọc khi cần'}
            </p>
            <ul className="m-0 mt-1 list-none p-0">
              {later.map((l) => (
                <li key={l.id}>
                  <LessonLink lesson={l} chapter={l.section} pages={l.pages} rec={progressMap.get(l.id)} compact />
                </li>
              ))}
            </ul>
          </div>
        )}
        {(exercise || chapter.lab) && (
          <div className="mt-3 flex flex-wrap gap-2.5">
            {exercise && (
              <Link
                to={`/lesson/${exercise.id}`}
                className="inline-flex items-center gap-2 rounded-full border border-[var(--border-strong)] px-4 py-2 text-[0.86rem] font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                <PenLine className="h-4 w-4" aria-hidden="true" />
                {exercise.title}
                {progressMap.get(exercise.id)?.completionState === 'COMPLETED' && <Check className="h-3.5 w-3.5 text-[var(--success)]" aria-label="Đã học" />}
              </Link>
            )}
            {chapter.lab && (
              <Link
                to={`/lab?${chapter.lab}`}
                className="inline-flex items-center gap-2 rounded-full border border-[var(--border-strong)] px-4 py-2 text-[0.86rem] font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent)] hover:text-[var(--accent)]"
              >
                <FlaskConical className="h-4 w-4" aria-hidden="true" />
                Thực hành trên ảnh
              </Link>
            )}
          </div>
        )}
      </div>
    </details>
  );
};

/** Lesson to textbook section and page, for opening the book next to the website. */
const BookMap: React.FC<{ chapters: CourseChapter[]; byId: Map<string, LessonMeta> }> = ({ chapters, byId }) => (
  <details className="mt-10 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] px-4 py-3">
    <summary className="cursor-pointer text-[0.9rem] font-semibold text-[var(--text-primary)]">Bảng đối chiếu bài học với giáo trình</summary>
    <div className="table-wrap mt-3 overflow-x-auto">
      <table className="w-full text-left text-[0.84rem]">
        <thead className="text-[var(--text-muted)]">
          <tr>
            <th className="py-1.5 pr-3 font-medium">Bài trên web</th>
            <th className="py-1.5 pr-3 font-medium">Mục</th>
            <th className="py-1.5 font-medium">Trang</th>
          </tr>
        </thead>
        <tbody>
          {chapters.flatMap((ch) =>
            [...ch.lessons, ...(ch.exercises ? [ch.exercises] : [])].map((id) => {
              const l = byId.get(id);
              if (!l) return null;
              return (
                <tr key={id} className="border-t border-[var(--border-color)] align-top">
                  <td className="py-1.5 pr-3">
                    <Link to={`/lesson/${l.id}`} className="text-[var(--text-primary)] hover:text-[var(--accent)]">
                      {l.title}
                    </Link>
                  </td>
                  <td className="py-1.5 pr-3 whitespace-nowrap text-[var(--text-secondary)]">{l.section ?? `Chương ${ch.id}`}</td>
                  <td className="py-1.5 whitespace-nowrap text-[var(--text-secondary)]">{l.pages ?? ch.pages}</td>
                </tr>
              );
            }),
          )}
        </tbody>
      </table>
    </div>
  </details>
);

/** Choice between the core path and the full path; both read the same lessons. */
const PathSwitch: React.FC<{ path: StudyPath; lessons: LessonMeta[] }> = ({ path, lessons }) => {
  const core = lessonsOnPath(lessons, 'core');
  const minutes = (ls: LessonMeta[]) => ls.reduce((sum, l) => sum + l.estimatedMinutes, 0);
  const options: { id: StudyPath; title: string; detail: string; text: string }[] = [
    {
      id: 'core',
      title: 'Cốt lõi',
      detail: `${core.length} bài, khoảng ${formatStudyTime(minutes(core))}`,
      text: 'Những bài cần để hiểu từng chương khi học lần đầu.',
    },
    {
      id: 'full',
      title: 'Đầy đủ',
      detail: `${lessons.length} bài, khoảng ${formatStudyTime(minutes(lessons))}`,
      text: 'Cả giáo trình theo thứ tự sách, thêm bài tập chương, phụ lục và các mục sâu hơn.',
    },
  ];
  return (
    <fieldset className="mt-7 min-w-0 border-0 p-0">
      <legend className="p-0 text-[0.82rem] font-semibold text-[var(--text-primary)]">Cách học</legend>
      <div className="mt-2 grid gap-2.5 sm:grid-cols-2">
        {options.map((o) => (
          <label
            key={o.id}
            className={`cursor-pointer rounded-xl border px-4 py-3 transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-[var(--accent)] ${
              path === o.id ? 'border-[var(--accent)] bg-[var(--accent-soft)]' : 'border-[var(--border-color)] hover:border-[var(--border-strong)]'
            }`}
          >
            <input type="radio" name="study-path" value={o.id} className="sr-only" checked={path === o.id} onChange={() => setStudyPath(o.id)} />
            <span className="block text-[0.95rem] font-semibold text-[var(--text-primary)]">
              {o.title}
              <span className="font-normal text-[var(--text-muted)]"> · {o.detail}</span>
            </span>
            <span className="mt-1 block text-[0.85rem] leading-snug text-[var(--text-secondary)]">{o.text}</span>
          </label>
        ))}
      </div>
      <p className="m-0 mt-2 text-[0.78rem] leading-relaxed text-[var(--text-muted)]">
        Cách chia này là của trang web để bạn học nhanh, không phải phạm vi thi. Phạm vi thi hãy hỏi giảng viên.
      </p>
    </fieldset>
  );
};

/** Consecutive lessons with the same part form one group; lessons without a part form one unnamed group. */
function groupByPart(lessons: LessonMeta[]): { part: string; lessons: LessonMeta[] }[] {
  const groups: { part: string; lessons: LessonMeta[] }[] = [];
  for (const l of lessons) {
    const part = l.part ?? '';
    const last = groups[groups.length - 1];
    if (last && last.part === part) last.lessons.push(l);
    else groups.push({ part, lessons: [l] });
  }
  return groups;
}

export const CoursePage: React.FC = () => {
  const { courseId } = useParams<{ courseId: string }>();
  const course = curriculum.courses.find((c) => c.id === courseId);
  const allProgress = useLiveQuery(() => (course ? db.lessonProgress.where('courseId').equals(course.id).toArray() : []), [course?.id]);
  const progressMap = useMemo(() => new Map((allProgress ?? []).map((p) => [p.lessonId, p])), [allProgress]);
  const studyPath = useStudyPath();

  if (!course) {
    return (
      <div className="mx-auto max-w-xl px-5 py-16 text-center">
        <h1 className="text-2xl font-semibold">Không tìm thấy môn học</h1>
        <Link to="/" className="mt-6 inline-block font-medium text-[var(--accent)]">
          Về trang chủ
        </Link>
      </div>
    );
  }

  const lessons = curriculum.lessons.filter((l) => l.course === course.id).sort((a, b) => a.order - b.order);
  const byId = new Map(lessons.map((l) => [l.id, l]));
  const path = courseHasPaths(lessons) ? studyPath : null;
  const pathLessons = path ? lessonsOnPath(lessons, path) : lessons;
  // Continue the lesson opened most recently if it is unfinished, else the first unfinished one.
  const recent = lessons
    .map((l) => ({ l, p: progressMap.get(l.id) }))
    .filter((x) => x.p && x.p.completionState !== 'COMPLETED')
    .sort((a, b) => (b.p!.lastOpenedAt > a.p!.lastOpenedAt ? 1 : -1))[0]?.l;
  const next = recent ?? pathLessons.find((l) => progressMap.get(l.id)?.completionState !== 'COMPLETED') ?? pathLessons[0];
  const started = lessons.some((l) => progressMap.has(l.id));
  const title = course.title.replace(/^Module \d+:\s*/, '');
  const totalMinutes = lessons.reduce((sum, l) => sum + l.estimatedMinutes, 0);
  const doneCount = lessons.filter((l) => progressMap.get(l.id)?.completionState === 'COMPLETED').length;

  return (
    <div className="mx-auto w-full max-w-[46rem] px-5 pb-24 pt-8 sm:px-8 sm:pt-12">
      <nav aria-label="Vị trí" className="mb-4 text-[0.82rem] text-[var(--text-muted)]">
        <Link to="/" className="hover:text-[var(--accent)]">
          Môn học
        </Link>
      </nav>
      <header className="mb-10">
        <h1 className="m-0 text-[2rem] font-semibold leading-tight tracking-[-0.02em] sm:text-[2.4rem]">{title}</h1>
        <p className="m-0 mt-3 font-[family-name:var(--font-reading)] text-[1.08rem] leading-relaxed text-[var(--text-secondary)]">
          {course.description}
        </p>
        {course.outcomes && course.outcomes.length > 0 && (
          <div className="mt-6">
            <p className="m-0 text-[0.82rem] font-semibold text-[var(--text-primary)]">Học xong khóa này, bạn có thể</p>
            <ul className="m-0 mt-2 list-none space-y-1.5 p-0 text-[0.92rem] leading-relaxed text-[var(--text-secondary)]">
              {course.outcomes.map((o) => (
                <li key={o} className="flex gap-2.5">
                  <Check className="mt-1 h-4 w-4 shrink-0 text-[var(--accent)]" aria-hidden="true" />
                  <span>{o}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
        {course.courseNote && (
          <p className="m-0 mt-5 border-l-2 border-[var(--accent)] pl-3 text-[0.9rem] leading-relaxed text-[var(--text-secondary)]">
            {course.courseNote}
          </p>
        )}
        {!course.outline && !course.chapters && lessons.length > 0 && (
          <p className="m-0 mt-5 text-[0.82rem] text-[var(--text-muted)]">
            {lessons.length} bài, khoảng {totalMinutes} phút đọc
            {doneCount > 0 && ` · đã học ${doneCount}/${lessons.length}`}
          </p>
        )}
        {course.textbook && (
          <p className="m-0 mt-4 text-[0.88rem] leading-relaxed text-[var(--text-secondary)]">
            Sách đối chiếu: {course.textbook}. Số trang ghi dưới mỗi bài để bạn mở sách ra đọc song song.
            {course.id === 'image-processing' && (
              <>
                {' '}
                <Link to="/lab" className="inline-flex items-center gap-1 font-medium text-[var(--accent)] hover:underline">
                  <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
                  Phòng thí nghiệm ảnh
                </Link>{' '}
                để thử các phép xử lý trên ảnh mẫu hoặc ảnh của bạn.
              </>
            )}
          </p>
        )}
        {path && <PathSwitch path={path} lessons={lessons} />}
        {course.chapters && (
          <p className="m-0 mt-4 text-[0.82rem] text-[var(--text-muted)]">
            {course.chapters.length} chương, {lessons.length} bài
            {doneCount > 0 && ` · đã học ${doneCount}/${lessons.length}`}
          </p>
        )}
        {next && (
          <Link
            to={`/lesson/${next.id}`}
            className="mt-6 inline-flex items-center gap-2 rounded-full bg-[var(--accent)] px-5 py-2.5 text-[0.9rem] font-semibold text-white transition-colors hover:bg-[var(--accent-strong)] dark:text-[#10172a]"
          >
            {started ? 'Học tiếp' : 'Bắt đầu'}: {next.title}
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Link>
        )}
      </header>

      {course.chapters ? (
        <section aria-label="Các chương">
          <h2 className="m-0 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">Theo chương của giáo trình</h2>
          <div className="mt-2 border-t border-[var(--border-color)]">
            {course.chapters.map((ch) => (
              <ChapterSection
                key={ch.id}
                chapter={ch}
                byId={byId}
                progressMap={progressMap}
                open={Boolean(next && (ch.lessons.includes(next.id) || ch.exercises === next.id))}
                path={path}
              />
            ))}
          </div>
          <BookMap chapters={course.chapters} byId={byId} />
        </section>
      ) : course.outline && course.outline.length > 0 ? (
        <section aria-labelledby="noi-dung-mon">
          <h2 id="noi-dung-mon" className="m-0 mb-2 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
            Theo mục lục giáo trình
          </h2>
          <ol className="m-0 list-none divide-y divide-[var(--border-color)] p-0">
            {course.outline.map((item) => {
              const lesson = item.lessonId ? byId.get(item.lessonId) : undefined;
              return (
                <li key={`${item.chapter}-${item.title}`}>
                  {lesson ? (
                    <LessonLink lesson={lesson} chapter={item.chapter} pages={item.pages} rec={progressMap.get(lesson.id)} />
                  ) : (
                    <div className="py-3.5">
                      <span className="block text-[var(--text-muted)]">{item.title}</span>
                      <span className="mt-1 block text-[0.76rem] text-[var(--text-muted)]">
                        {chapterLabel(item.chapter)} · tr. {item.pages} · Đang soạn
                      </span>
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
        </section>
      ) : (
        <section aria-labelledby="noi-dung-mon">
          <h2 id="noi-dung-mon" className="sr-only">
            Các bài trong khóa
          </h2>
          {groupByPart(lessons).map((g, gi) => (
            <div key={`${g.part}-${gi}`} className="mb-8">
              <h3 className="m-0 mb-1 flex items-baseline gap-2 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
                {g.part ? (
                  <>
                    <span>Phần {gi + 1}</span>
                    <span aria-hidden="true">·</span>
                    <span>{g.part}</span>
                  </>
                ) : (
                  <span>{lessons.length} bài</span>
                )}
              </h3>
              <ol className="m-0 list-none divide-y divide-[var(--border-color)] p-0">
                {g.lessons.map((l) => (
                  <li key={l.id}>
                    <LessonLink lesson={l} number={String(lessons.indexOf(l) + 1)} rec={progressMap.get(l.id)} />
                  </li>
                ))}
              </ol>
            </div>
          ))}
        </section>
      )}
    </div>
  );
};
