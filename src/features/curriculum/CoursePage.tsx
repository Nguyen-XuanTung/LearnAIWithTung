import React, { useMemo } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowRight, Check } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { db } from '../../storage/db';
import type { LessonMeta } from '../../types/curriculum';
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

const LessonLink: React.FC<{ lesson: LessonMeta; number?: string; chapter?: string; pages?: string; rec?: LessonProgressRecord }> = ({
  lesson,
  number,
  chapter,
  pages,
  rec,
}) => (
  <Link
    to={`/lesson/${lesson.id}`}
    className="group -mx-4 flex gap-4 rounded-xl px-4 py-4 transition-colors hover:bg-[var(--bg-surface)]"
  >
    {number && (
      <span className="w-7 shrink-0 pt-0.5 text-right text-[0.85rem] tabular-nums text-[var(--text-muted)]">{number}</span>
    )}
    <span className="min-w-0 flex-1">
      <span className="block font-semibold leading-snug text-[var(--text-primary)] group-hover:text-[var(--accent)]">{lesson.title}</span>
      {lesson.lede && <span className="mt-1 block text-[0.88rem] leading-relaxed text-[var(--text-secondary)]">{lesson.lede}</span>}
      <span className="mt-1.5 block text-[0.76rem] text-[var(--text-muted)]">
        {[
          chapter ? chapterLabel(chapter) : null,
          pages ? `tr. ${pages}` : `${lesson.estimatedMinutes} phút`,
          lesson.isSupplementary ? 'Không bắt buộc' : null,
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
  // Continue the lesson opened most recently if it is unfinished, else the first unfinished one.
  const recent = lessons
    .map((l) => ({ l, p: progressMap.get(l.id) }))
    .filter((x) => x.p && x.p.completionState !== 'COMPLETED')
    .sort((a, b) => (b.p!.lastOpenedAt > a.p!.lastOpenedAt ? 1 : -1))[0]?.l;
  const next = recent ?? lessons.find((l) => progressMap.get(l.id)?.completionState !== 'COMPLETED') ?? lessons[0];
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
        {!course.outline && lessons.length > 0 && (
          <p className="m-0 mt-5 text-[0.82rem] text-[var(--text-muted)]">
            {lessons.length} bài, khoảng {totalMinutes} phút đọc
            {doneCount > 0 && ` · đã học ${doneCount}/${lessons.length}`}
          </p>
        )}
        {course.textbook && (
          <p className="m-0 mt-4 border-l-2 border-[var(--border-strong)] pl-3 text-[0.88rem] text-[var(--text-secondary)]">
            Sách đối chiếu: {course.textbook}. Số trang ghi dưới mỗi bài để bạn mở sách ra đọc song song.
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

      {course.outline && course.outline.length > 0 ? (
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
