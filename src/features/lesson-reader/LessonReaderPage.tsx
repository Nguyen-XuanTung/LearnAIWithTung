import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Link, useParams } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { ArrowLeft, ArrowRight, Bookmark, BookmarkCheck, Check, FlaskConical, ListTree, RotateCcw, X } from 'lucide-react';
import { assetPath, curriculum, loadExamplePayload, loadLessonPayload } from '../../lib/contentLoader';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';
import type { HeadingItem, LessonMeta, LessonPayload, VerifiedExamplePayload } from '../../types/curriculum';
import type { LessonProgressRecord } from '../../types/progress';
import { PlaygroundHost } from '../../visualizations/PlaygroundHost';
import { LessonNotesPanel } from '../notes/LessonNotesPanel';
import { LEGACY_XLA } from '../../storage/legacyXla';
import { lessonsOnPath, useStudyPath } from '../../lib/studyPath';
import { toolsForLesson } from '../lab/labTools';
import { useActiveStudyTimer } from '../progress/useActiveStudyTimer';
import { ExercisePanel } from '../quizzes/ExercisePanel';
import { QuizPanel } from '../quizzes/QuizPanel';
import { CodeExamplePanel } from './CodeExamplePanel';
import { ImageSizeContext } from './imageSizes';
import { LessonExampleContext, MarkdownView } from './MarkdownView';

const READ_LINE = 120;

function useActiveHeading(headings: HeadingItem[], deps: unknown[]): string {
  const [active, setActive] = useState('');
  useEffect(() => {
    if (headings.length === 0) return undefined;
    let frame = 0;
    const update = () => {
      frame = 0;
      let current = '';
      for (const h of headings) {
        const el = document.getElementById(h.id);
        if (el && el.getBoundingClientRect().top <= READ_LINE) current = h.id;
      }
      setActive(current);
    };
    const onScroll = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };
    update();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [headings, ...deps]);
  return active;
}

function scrollToHeading(id: string) {
  document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

const Toc: React.FC<{ headings: HeadingItem[]; active: string; onPick?: () => void }> = ({ headings, active, onPick }) => (
  <ol className="m-0 list-none space-y-0.5 p-0 text-[0.84rem] leading-snug">
    {headings.map((h) => (
      <li key={h.id} className={h.level === 3 ? 'pl-3' : ''}>
        <button
          type="button"
          onClick={() => {
            scrollToHeading(h.id);
            onPick?.();
          }}
          className={`block w-full rounded-md border-l-2 px-3 py-1.5 text-left transition-colors ${
            active === h.id
              ? 'border-[var(--accent)] font-semibold text-[var(--text-primary)]'
              : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
          }`}
        >
          {h.text}
        </button>
      </li>
    ))}
  </ol>
);

/** All lessons of the course, grouped by part, with the current one marked. */
const CourseMap: React.FC<{
  lessons: LessonMeta[];
  currentId: string;
  progress: Map<string, LessonProgressRecord>;
  onPick?: () => void;
}> = ({ lessons, currentId, progress, onPick }) => {
  let lastPart: string | undefined;
  let partNo = 0;
  return (
    <ol className="m-0 list-none p-0 text-[0.84rem] leading-snug">
      {lessons.map((l, i) => {
        const showPart = Boolean(l.part) && l.part !== lastPart;
        if (showPart) partNo += 1;
        lastPart = l.part;
        const done = progress.get(l.id)?.completionState === 'COMPLETED';
        const current = l.id === currentId;
        return (
          <li key={l.id}>
            {showPart && (
              <p className="m-0 mb-1 mt-4 px-3 text-[0.68rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)] first:mt-0">
                {/^(Chương|Phụ lục)\b/.test(l.part ?? '') ? l.part : `Phần ${partNo} · ${l.part}`}
              </p>
            )}
            <Link
              to={`/lesson/${l.id}`}
              onClick={onPick}
              aria-current={current ? 'page' : undefined}
              className={`flex gap-2 rounded-md px-3 py-1.5 transition-colors ${
                current
                  ? 'bg-[var(--accent-soft)] font-semibold text-[var(--text-primary)]'
                  : 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]'
              }`}
            >
              <span className="w-5 shrink-0 text-right tabular-nums text-[var(--text-muted)]">
                {done ? <Check className="ml-auto h-3.5 w-3.5 translate-y-0.5 text-[var(--success)]" aria-label="Đã học" /> : i + 1}
              </span>
              <span className="min-w-0">{l.title}</span>
            </Link>
          </li>
        );
      })}
    </ol>
  );
};

export const LessonReaderPage: React.FC = () => {
  const { lessonId } = useParams<{ lessonId: string }>();
  const [lesson, setLesson] = useState<LessonPayload | null>(null);
  const [example, setExample] = useState<VerifiedExamplePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [tocOpen, setTocOpen] = useState(false);
  const [sheetTab, setSheetTab] = useState<'lesson' | 'course'>('lesson');
  const [resume, setResume] = useState<{ id: string; text: string } | null>(null);
  const [progressRatio, setProgressRatio] = useState(0);
  const [headerSlot, setHeaderSlot] = useState<HTMLElement | null>(null);
  useEffect(() => setHeaderSlot(document.getElementById('header-page-slot')), []);
  const resumeChecked = useRef<string | null>(null);
  const studyPath = useStudyPath();

  const meta = curriculum.lessons.find((l) => l.id === lessonId || l.slug === lessonId);
  const resolvedId = meta?.id;

  const progress = useLiveQuery(() => (resolvedId ? db.lessonProgress.get(resolvedId) : undefined), [resolvedId]);
  const bookmarks = useLiveQuery(
    () => (resolvedId ? db.bookmarks.where('lessonId').equals(resolvedId).toArray() : []),
    [resolvedId],
  );

  const courseProgress = useLiveQuery(
    () => (meta ? db.lessonProgress.where('courseId').equals(meta.course).toArray() : []),
    [meta?.course],
  );
  const courseProgressMap = useMemo(() => new Map((courseProgress ?? []).map((p) => [p.lessonId, p])), [courseProgress]);

  useActiveStudyTimer(resolvedId);

  useEffect(() => {
    let active = true;
    setTocOpen(false);
    setResume(null);
    resumeChecked.current = null;
    if (!resolvedId || !meta) {
      setLesson(null);
      setExample(null);
      setLoading(false);
      return undefined;
    }
    setLoading(true);
    Promise.all([loadLessonPayload(resolvedId), loadExamplePayload(resolvedId), db.lessonProgress.get(resolvedId)]).then(
      ([lData, eData, before]) => {
        if (!active) return;
        setLesson(lData);
        setExample(eData);
        setLoading(false);
        window.scrollTo({ top: 0 });
        // Offer to continue only when the learner had read a real part of the lesson before.
        if (lData && before && before.lastViewedSection && before.readingPosition > 0.08 && before.readingPosition < 0.97) {
          const h = [...lData.headings, ...lData.extraHeadings].find((x) => x.id === before.lastViewedSection);
          if (h) setResume({ id: h.id, text: h.text });
        }
        resumeChecked.current = resolvedId;
        void progressRepo.markLessonOpened(meta.id, meta.course);
      },
    );
    return () => {
      active = false;
    };
  }, [resolvedId, meta]);

  const headings = useMemo(() => lesson?.headings.filter((h) => h.level === 2) ?? [], [lesson]);
  const activeHeading = useActiveHeading(headings, [loading]);

  // Save reading position (ratio + current section) shortly after scrolling stops.
  useEffect(() => {
    if (!lesson || !meta) return undefined;
    let timeoutId: number | undefined;
    const onScroll = () => {
      const doc = document.documentElement;
      const ratio = Math.max(0, Math.min(1, window.scrollY / Math.max(1, doc.scrollHeight - window.innerHeight)));
      setProgressRatio(ratio);
      window.clearTimeout(timeoutId);
      timeoutId = window.setTimeout(() => {
        let current = '';
        for (const h of lesson.headings) {
          const el = document.getElementById(h.id);
          if (el && el.getBoundingClientRect().top <= READ_LINE) current = h.id;
        }
        void progressRepo.saveReadingPosition(meta.id, meta.course, ratio, current);
      }, 700);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.clearTimeout(timeoutId);
    };
  }, [lesson, meta]);

  if (!meta) {
    return (
      <div className="mx-auto max-w-xl px-5 py-16 text-center">
        <h1 className="text-2xl font-semibold">Không tìm thấy bài học</h1>
        <p className="mt-2 text-[var(--text-secondary)]">
          Không có bài nào mang mã <code>{lessonId}</code>.
        </p>
        <Link to="/" className="mt-6 inline-block font-medium text-[var(--accent)]">
          Về trang chủ
        </Link>
      </div>
    );
  }

  const course = curriculum.courses.find((c) => c.id === meta.course);
  // On the core path, a core lesson's neighbours are the core lessons; a "đọc sau" lesson keeps its
  // neighbours in book order.
  const allCourseLessons = curriculum.lessons.filter((l) => l.course === meta.course).sort((a, b) => a.order - b.order);
  const courseLessons = studyPath === 'core' && meta.core === true ? lessonsOnPath(allCourseLessons, 'core') : allCourseLessons;
  const idx = courseLessons.findIndex((l) => l.id === meta.id);
  const prevLesson = idx > 0 ? courseLessons[idx - 1] : null;
  const nextLesson = idx >= 0 && idx < courseLessons.length - 1 ? courseLessons[idx + 1] : null;

  const isCompleted = progress?.completionState === 'COMPLETED';
  const legacySource = progress?.migratedFrom ? LEGACY_XLA[progress.migratedFrom]?.oldTitle : undefined;
  const isBookmarked = Boolean(bookmarks?.some((b) => b.kind === 'lesson'));
  const isBookmarkedCode = Boolean(bookmarks?.some((b) => b.kind === 'code'));
  const needsReview = Boolean(progress?.needsReview);
  const isLecture = lesson?.format === 'lecture';
  // One number on the home, course and lesson pages: the study time of the main reading path.
  const minutes = meta.estimatedMinutes;
  const bodyEmbedsDiagram = Boolean(lesson?.body.includes(`${meta.id}.svg`));

  const toggleComplete = () =>
    progressRepo.setCompletionState(meta.id, meta.course, isCompleted ? 'IN_PROGRESS' : 'COMPLETED');
  const toggleReview = () =>
    progressRepo.setUnderstandingAndReview(
      meta.id,
      meta.course,
      progress?.understanding ?? 'learning',
      !needsReview,
      !needsReview ? 'needs_review' : null,
    );

  return (
    <>
      <div className="pointer-events-none fixed inset-x-0 top-[var(--header-h)] z-30 h-[2px]" aria-hidden="true">
        <div className="h-full bg-[var(--accent)] transition-[width] duration-150" style={{ width: `${progressRatio * 100}%` }} />
      </div>

      <div className="mx-auto w-full max-w-[88rem] px-5 pb-24 pt-8 sm:px-8 sm:pt-12 xl:grid xl:grid-cols-[minmax(0,1fr)_42rem_minmax(0,1fr)] xl:gap-10 xl:px-10">
        <aside className="hidden xl:block" aria-label="Các bài trong khóa">
          <div className="sticky top-[calc(var(--header-h)+2.5rem)] ml-auto mr-6 max-h-[calc(100vh-var(--header-h)-4rem)] max-w-[16rem] overflow-y-auto pb-6 pt-[11.5rem]">
            <Link
              to={`/course/${meta.course}`}
              className="mb-2 block px-3 text-[0.72rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)] hover:text-[var(--accent)]"
            >
              {course?.shortTitle ?? course?.title}
            </Link>
            <CourseMap lessons={allCourseLessons} currentId={meta.id} progress={courseProgressMap} />
          </div>
        </aside>

        <article className="mx-auto w-full min-w-0 max-w-[42rem]">
          <header className="mb-10">
            <nav aria-label="Vị trí" className="mb-4 text-[0.82rem] text-[var(--text-muted)]">
              <Link to={`/course/${meta.course}`} className="hover:text-[var(--accent)]">
                {course?.shortTitle ?? course?.title}
              </Link>
              {meta.part && <span>{' · '}{meta.part}</span>}
              {idx >= 0 && (
                <span>
                  {' · '}Bài {idx + 1}/{courseLessons.length}
                  {courseLessons.length !== allCourseLessons.length && ' cốt lõi'}
                </span>
              )}
            </nav>
            <h1 className="m-0 text-[1.9rem] font-semibold leading-[1.2] tracking-[-0.02em] text-[var(--text-primary)] sm:text-[2.35rem]">
              {meta.title}
            </h1>
            {meta.lede && (
              <p className="m-0 mt-4 font-[family-name:var(--font-reading)] text-[1.12rem] leading-relaxed text-[var(--text-secondary)] sm:text-[1.2rem]">
                {meta.lede}
              </p>
            )}
            <div className="mt-6 flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-[var(--border-color)] pt-4 text-[0.82rem] text-[var(--text-muted)]">
              <span>{minutes} phút</span>
              {meta.pages && course?.textbook && (
                <span>
                  Giáo trình {meta.section ? `mục ${meta.section}, ` : ''}tr. {meta.pages}
                </span>
              )}
              {meta.core === false && <span data-testid="read-later-label">Đọc sau, ngoài lộ trình cốt lõi</span>}
              {toolsForLesson(meta.id).map((t) => (
                <Link
                  key={t.id}
                  to={`/lab?tool=${t.id}`}
                  className="inline-flex items-center gap-1 font-medium text-[var(--accent)] hover:underline"
                  data-testid="lesson-lab-link"
                >
                  <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
                  Thử công cụ {t.label}
                </Link>
              ))}
              {isCompleted && (
                <span className="inline-flex items-center gap-1 text-[var(--success)]">
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  {legacySource ? 'Đã học ở bản trước' : 'Đã học'}
                </span>
              )}
              <button
                type="button"
                onClick={() => progressRepo.toggleBookmark(meta.id, 'lesson', meta.id, meta.title)}
                aria-pressed={isBookmarked}
                className={`ml-auto inline-flex items-center gap-1.5 rounded-md px-2 py-1 font-medium transition-colors ${
                  isBookmarked ? 'text-[var(--accent)]' : 'hover:text-[var(--text-primary)]'
                }`}
              >
                {isBookmarked ? <BookmarkCheck className="h-4 w-4" aria-hidden="true" /> : <Bookmark className="h-4 w-4" aria-hidden="true" />}
                {isBookmarked ? 'Đã lưu' : 'Lưu bài'}
              </button>
            </div>
          </header>

          {resume && (
            <div className="mb-8 flex items-center gap-3 rounded-xl bg-[var(--accent-soft)] px-4 py-3 text-[0.88rem]">
              <RotateCcw className="h-4 w-4 shrink-0 text-[var(--accent)]" aria-hidden="true" />
              <p className="m-0 flex-1 text-[var(--text-secondary)]">
                Lần trước bạn đọc tới mục <strong className="text-[var(--text-primary)]">{resume.text}</strong>.
              </p>
              <button
                type="button"
                className="shrink-0 font-semibold text-[var(--accent)]"
                onClick={() => {
                  scrollToHeading(resume.id);
                  setResume(null);
                }}
              >
                Đọc tiếp
              </button>
              <button type="button" aria-label="Bỏ qua" className="shrink-0 text-[var(--text-muted)]" onClick={() => setResume(null)}>
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {loading ? (
            <div className="space-y-3" aria-busy="true">
              {[0, 1, 2, 3].map((i) => (
                <div key={i} className="h-4 animate-pulse rounded bg-[var(--bg-subtle)]" style={{ width: `${92 - i * 9}%` }} />
              ))}
            </div>
          ) : !lesson ? (
            <p className="text-[var(--text-secondary)]">Nội dung bài này chưa được biên soạn.</p>
          ) : (
            <LessonExampleContext.Provider value={example}>
              {!isLecture && lesson.diagramUrl && !bodyEmbedsDiagram && (
                <figure className="mb-8">
                  <img
                    src={assetPath(lesson.diagramUrl)}
                    alt={`Sơ đồ minh họa cho bài ${lesson.title}`}
                    className="mx-auto h-auto max-h-80 w-auto max-w-full"
                    loading="lazy"
                  />
                </figure>
              )}

              <ImageSizeContext.Provider value={lesson.imageSizes ?? {}}>
                <MarkdownView markdown={lesson.body} />
              </ImageSizeContext.Provider>

              {!isLecture && meta.playground && <PlaygroundHost playgroundId={meta.playground} />}
              {!isLecture && meta.extraPlaygrounds?.map((pgId) => <PlaygroundHost key={pgId} playgroundId={pgId} />)}

              {lesson.extra && (
                <details className="group my-10 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)]">
                  <summary className="cursor-pointer list-none px-5 py-4 font-semibold text-[var(--text-primary)] [&::-webkit-details-marker]:hidden">
                    Đọc thêm
                    <span className="ml-2 font-normal text-[var(--text-muted)]">Phần mở rộng, không bắt buộc</span>
                  </summary>
                  <div className="border-t border-[var(--border-color)] px-5 py-5">
                    <ImageSizeContext.Provider value={lesson.imageSizes ?? {}}>
                      <MarkdownView markdown={lesson.extra} />
                    </ImageSizeContext.Provider>
                  </div>
                </details>
              )}

              <div className="mt-14 space-y-2">
                {lesson.quizzes.length > 0 && (
                  <QuizPanel
                    key={`quiz-${meta.id}`}
                    lessonId={meta.id}
                    questions={lesson.quizzes}
                    // V3 lectures end with their own self-check, so the old quiz folds under one line.
                    // The image-processing course keeps the layout the owner accepted.
                    folded={isLecture && meta.course !== 'image-processing'}
                    onSubmitted={(score, total, missedIds) => {
                      void progressRepo.recordQuizAttempt(meta.id, meta.course, score, total, missedIds);
                    }}
                    onMarkCompletedSuggested={() => {
                      void progressRepo.setCompletionState(meta.id, meta.course, 'COMPLETED');
                    }}
                  />
                )}

                {meta.libraries && meta.libraries.length > 0 && (
                  <p className="m-0 mt-8 flex flex-wrap items-baseline gap-x-2 gap-y-1 text-[0.82rem] text-[var(--text-muted)]">
                    <span>Thư viện dùng trong bài:</span>
                    {meta.libraries.map((lib) => (
                      <Link
                        key={lib}
                        to={`/libraries?q=${encodeURIComponent(lib)}`}
                        className="font-[family-name:var(--font-mono)] text-[0.8rem] text-[var(--text-secondary)] underline decoration-[var(--border-strong)] underline-offset-4 hover:text-[var(--accent)]"
                      >
                        {lib}
                      </Link>
                    ))}
                  </p>
                )}

                {example &&
                  (isLecture ? (
                    <details className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)]">
                      <summary className="cursor-pointer list-none px-5 py-4 font-semibold [&::-webkit-details-marker]:hidden">
                        Mã nguồn đầy đủ
                        <span className="ml-2 font-normal text-[var(--text-muted)]">
                          {example.fileName}, đã chạy và kiểm tra kết quả
                        </span>
                      </summary>
                      <div className="border-t border-[var(--border-color)] p-3 sm:p-4">
                        <CodeExamplePanel
                          key={`code-${meta.id}`}
                          lessonId={meta.id}
                          courseId={meta.course}
                          example={example}
                          hasNotebook={lesson.hasNotebook}
                          isBookmarked={isBookmarkedCode}
                          onToggleBookmark={() => progressRepo.toggleBookmark(meta.id, 'code', `${meta.id}-code`, `Code: ${meta.title}`)}
                        />
                      </div>
                    </details>
                  ) : (
                    <CodeExamplePanel
                      key={`code-${meta.id}`}
                      lessonId={meta.id}
                      courseId={meta.course}
                      example={example}
                      hasNotebook={lesson.hasNotebook}
                      isBookmarked={isBookmarkedCode}
                      onToggleBookmark={() => progressRepo.toggleBookmark(meta.id, 'code', `${meta.id}-code`, `Code: ${meta.title}`)}
                    />
                  ))}

                {lesson.exercises.length > 0 &&
                  (isLecture ? (
                    <details className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)]">
                      <summary className="cursor-pointer list-none px-5 py-4 font-semibold [&::-webkit-details-marker]:hidden">
                        Bài tập lập trình
                        <span className="ml-2 font-normal text-[var(--text-muted)]">{lesson.exercises.length} bài, có gợi ý và lời giải</span>
                      </summary>
                      <div className="border-t border-[var(--border-color)] p-3 sm:p-4">
                        <ExercisePanel
                          key={`ex-${meta.id}`}
                          exercises={lesson.exercises}
                          completedIds={progress?.completedExercises ?? []}
                          onToggleDone={(exId) => void progressRepo.toggleExerciseDone(meta.id, meta.course, exId)}
                        />
                      </div>
                    </details>
                  ) : (
                    <ExercisePanel
                      key={`ex-${meta.id}`}
                      exercises={lesson.exercises}
                      completedIds={progress?.completedExercises ?? []}
                      onToggleDone={(exId) => void progressRepo.toggleExerciseDone(meta.id, meta.course, exId)}
                    />
                  ))}

                <LessonNotesPanel key={`notes-${meta.id}`} lessonId={meta.id} />
              </div>

              <div className="mt-10 flex flex-wrap items-center gap-3 border-t border-[var(--border-color)] pt-8">
                <button
                  type="button"
                  onClick={toggleComplete}
                  aria-pressed={isCompleted}
                  className={`inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-[0.9rem] font-semibold transition-colors ${
                    isCompleted
                      ? 'bg-[var(--success-soft)] text-[var(--success)]'
                      : 'bg-[var(--accent)] text-[var(--on-accent)] hover:bg-[var(--accent-strong)]'
                  }`}
                >
                  <Check className="h-4 w-4" aria-hidden="true" />
                  {isCompleted ? 'Đã học xong bài này' : 'Đánh dấu đã học'}
                </button>
                {isCompleted && legacySource && (
                  <p className="m-0 basis-full text-[0.82rem] text-[var(--text-muted)]" data-testid="legacy-completion">
                    Bài được đánh dấu vì bạn đã học xong bài «{legacySource}» ở bản trước của khóa, bài đó có dạy nội dung này. Bản này viết lại kỹ hơn; muốn học lại từ đầu thì bấm nút trên để bỏ đánh dấu.
                  </p>
                )}
                <button
                  type="button"
                  onClick={toggleReview}
                  aria-pressed={needsReview}
                  className={`rounded-full px-4 py-2.5 text-[0.88rem] font-medium transition-colors ${
                    needsReview ? 'bg-[var(--warning-soft)] text-[var(--warning)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {needsReview ? 'Đã thêm vào danh sách ôn' : 'Cần ôn lại'}
                </button>
              </div>
            </LessonExampleContext.Provider>
          )}

          <nav aria-label="Bài trước và bài sau" className="mt-10 grid gap-3 sm:grid-cols-2">
            {prevLesson ? (
              <Link
                to={`/lesson/${prevLesson.id}`}
                className="group rounded-xl border border-[var(--border-color)] px-4 py-3 transition-colors hover:border-[var(--accent)]"
              >
                <span className="flex items-center gap-1.5 text-[0.75rem] text-[var(--text-muted)]">
                  <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" /> Bài trước
                </span>
                <span className="mt-0.5 block font-medium text-[var(--text-primary)]">{prevLesson.title}</span>
              </Link>
            ) : (
              <span className="hidden sm:block" />
            )}
            {nextLesson && (
              <Link
                to={`/lesson/${nextLesson.id}`}
                className="group rounded-xl border border-[var(--border-color)] px-4 py-3 text-right transition-colors hover:border-[var(--accent)]"
              >
                <span className="flex items-center justify-end gap-1.5 text-[0.75rem] text-[var(--text-muted)]">
                  Bài sau <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </span>
                <span className="mt-0.5 block font-medium text-[var(--text-primary)]">{nextLesson.title}</span>
              </Link>
            )}
          </nav>
        </article>

        {headings.length > 1 && (
          <aside className="hidden xl:block" aria-label="Mục lục bài">
            <div className="sticky top-[calc(var(--header-h)+2.5rem)] ml-16 max-h-[calc(100vh-var(--header-h)-4rem)] max-w-[15rem] overflow-y-auto pt-[11.5rem]">
              <p className="m-0 mb-2 px-3 text-[0.72rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">Trong bài</p>
              <Toc headings={headings} active={activeHeading} />
            </div>
          </aside>
        )}
      </div>

      {!loading && (
        <>
          {/* In the sticky header, not floating: a floating button covered figures and formulas on phones. */}
          {headerSlot &&
            createPortal(
              <button
                type="button"
                onClick={() => {
                  setSheetTab(headings.length > 1 ? 'lesson' : 'course');
                  setTocOpen(true);
                }}
                className="inline-flex h-9 items-center gap-1 whitespace-nowrap rounded-full px-2 text-[0.84rem] font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)] xl:hidden"
                aria-haspopup="dialog"
                title="Mục lục"
              >
                <ListTree className="h-[1.1rem] w-[1.1rem] shrink-0" aria-hidden="true" />
                <span className="max-[379px]:sr-only">Mục lục</span>
              </button>,
              headerSlot,
            )}
          {tocOpen && (
            <div className="fixed inset-0 z-50 xl:hidden" role="dialog" aria-modal="true" aria-label="Mục lục bài">
              <button type="button" className="absolute inset-0 bg-black/30" aria-label="Đóng mục lục" onClick={() => setTocOpen(false)} />
              <div className="absolute inset-x-0 bottom-0 max-h-[75vh] overflow-y-auto rounded-t-2xl bg-[var(--bg-surface)] px-3 pb-8 pt-3 shadow-2xl">
                <div className="mx-auto mb-3 h-1 w-10 rounded-full bg-[var(--border-strong)]" aria-hidden="true" />
                <div className="mb-2 flex items-center justify-between px-3">
                  <p className="m-0 font-semibold">{meta.title}</p>
                  <button type="button" onClick={() => setTocOpen(false)} aria-label="Đóng" className="p-1 text-[var(--text-muted)]">
                    <X className="h-5 w-5" />
                  </button>
                </div>
                <div className="mb-3 flex gap-1 px-3" role="tablist" aria-label="Mục lục">
                  {headings.length > 1 && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={sheetTab === 'lesson'}
                      onClick={() => setSheetTab('lesson')}
                      className={`rounded-full px-3 py-1 text-[0.82rem] font-medium ${
                        sheetTab === 'lesson' ? 'bg-[var(--accent-soft)] text-[var(--accent)]' : 'text-[var(--text-secondary)]'
                      }`}
                    >
                      Trong bài
                    </button>
                  )}
                  <button
                    type="button"
                    role="tab"
                    aria-selected={sheetTab === 'course'}
                    onClick={() => setSheetTab('course')}
                    className={`rounded-full px-3 py-1 text-[0.82rem] font-medium ${
                      sheetTab === 'course' ? 'bg-[var(--accent-soft)] text-[var(--accent)]' : 'text-[var(--text-secondary)]'
                    }`}
                  >
                    Cả khóa
                  </button>
                </div>
                {sheetTab === 'lesson' && headings.length > 1 ? (
                  <Toc headings={headings} active={activeHeading} onPick={() => setTocOpen(false)} />
                ) : (
                  <CourseMap
                    lessons={allCourseLessons}
                    currentId={meta.id}
                    progress={courseProgressMap}
                    onPick={() => setTocOpen(false)}
                  />
                )}
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
};
