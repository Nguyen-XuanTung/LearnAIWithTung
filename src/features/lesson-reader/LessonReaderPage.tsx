import React, { useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  ArrowLeft,
  ArrowRight,
  Bookmark,
  BookOpen,
  ChevronDown,
  ChevronUp,
  CheckCircle2,
  Clock,
  Flag,
  Layers,
  Target,
} from 'lucide-react';
import {
  assetPath,
  curriculum,
  loadExamplePayload,
  loadLessonPayload,
} from '../../lib/contentLoader';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';
import type { LearningTier, LessonPayload, VerifiedExamplePayload } from '../../types/curriculum';
import type { UnderstandingLevel } from '../../types/progress';
import { PlaygroundHost } from '../../visualizations/PlaygroundHost';
import { LessonNotesPanel } from '../notes/LessonNotesPanel';
import { useActiveStudyTimer } from '../progress/useActiveStudyTimer';
import { ExercisePanel } from '../quizzes/ExercisePanel';
import { QuizPanel } from '../quizzes/QuizPanel';
import { CodeExamplePanel } from './CodeExamplePanel';
import { MarkdownView } from './MarkdownView';

export const LessonReaderPage: React.FC = () => {
  const { lessonId } = useParams<{ lessonId: string }>();
  const [lesson, setLesson] = useState<LessonPayload | null>(null);
  const [example, setExample] = useState<VerifiedExamplePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeHeading, setActiveHeading] = useState<string>('');
  const [learningMode, setLearningMode] = useState<LearningTier>('quick');
  const [deepExpanded, setDeepExpanded] = useState(false);

  const meta = curriculum.lessons.find((l) => l.id === lessonId || l.slug === lessonId);
  const resolvedId = meta?.id;

  const progress = useLiveQuery(
    () => (resolvedId ? db.lessonProgress.get(resolvedId) : undefined),
    [resolvedId],
  );
  const bookmarks = useLiveQuery(
    () => (resolvedId ? db.bookmarks.where('lessonId').equals(resolvedId).toArray() : []),
    [resolvedId],
  );

  useActiveStudyTimer(resolvedId);

  useEffect(() => {
    let active = true;
    setDeepExpanded(false);
    setActiveHeading('');
    if (!resolvedId) {
      setLesson(null);
      setExample(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    Promise.all([
      loadLessonPayload(resolvedId),
      loadExamplePayload(resolvedId),
      progressRepo.getPreferences().catch(() => null),
    ]).then(([lData, eData, prefs]) => {
      if (!active) return;
      const preferred = prefs?.defaultLearningMode;
      const initialMode: LearningTier =
        preferred === 'practice' || preferred === 'deep' || preferred === 'quick'
          ? preferred
          : 'quick';
      setLearningMode(initialMode);
      setDeepExpanded(initialMode === 'deep');
      setLesson(lData);
      setExample(eData);
      setLoading(false);
      if (meta) {
        void progressRepo.markLessonOpened(meta.id, meta.course);
      }
    });
    return () => {
      active = false;
    };
  }, [resolvedId, meta]);

  const visibleHeadings = useMemo(() => {
    if (!lesson) return [];
    const { quick, practice, summary, deep } = lesson.tierHeadings;
    if (learningMode === 'quick') return [...quick, ...summary];
    if (learningMode === 'deep') {
      return [...quick, ...practice, ...summary, ...deep];
    }
    return [...quick, ...practice, ...summary, ...(deepExpanded ? deep : [])];
  }, [lesson, learningMode, deepExpanded]);

  // Track reading position and active heading
  useEffect(() => {
    if (!lesson || !meta) return;
    let timeoutId: number | undefined;

    const handleScroll = () => {
      const doc = document.documentElement;
      const maxScroll = Math.max(1, doc.scrollHeight - window.innerHeight);
      const ratio = Math.max(0, Math.min(1, window.scrollY / maxScroll));

      let currentHeading = '';
      for (const h of visibleHeadings) {
        const el = document.getElementById(h.id);
        if (el && el.getBoundingClientRect().top <= 130) {
          currentHeading = h.id;
        }
      }
      if (currentHeading) setActiveHeading(currentHeading);

      window.clearTimeout(timeoutId);
      timeoutId = window.setTimeout(() => {
        void progressRepo.saveReadingPosition(meta.id, meta.course, ratio, currentHeading);
      }, 600);
    };

    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', handleScroll);
      window.clearTimeout(timeoutId);
    };
  }, [lesson, meta, visibleHeadings]);

  if (!meta) {
    return (
      <div className="mx-auto max-w-2xl py-12 text-center">
        <h1 className="text-2xl font-bold">Không tìm thấy bài học</h1>
        <p className="mt-2 text-sm text-[var(--text-secondary)]">
          Mã bài học <code>{lessonId}</code> không tồn tại trong chương trình.
        </p>
        <Link
          to="/"
          className="mt-4 inline-block rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-medium text-white"
        >
          Về trang tổng quan
        </Link>
      </div>
    );
  }

  if (loading) {
    return <div className="py-12 text-center text-sm text-[var(--text-muted)]">Đang tải bài giảng...</div>;
  }

  const allLessons = curriculum.lessons;
  const curIdx = allLessons.findIndex((l) => l.id === meta.id);
  const prevLesson = curIdx > 0 ? allLessons[curIdx - 1] : null;
  const nextLesson = curIdx >= 0 && curIdx < allLessons.length - 1 ? allLessons[curIdx + 1] : null;
  const courseMeta = curriculum.courses.find((c) => c.id === meta.course);

  const isCompleted = progress?.completionState === 'COMPLETED';
  const isBookmarkedLesson = Boolean(bookmarks?.some((b) => b.kind === 'lesson'));
  const isBookmarkedCode = Boolean(bookmarks?.some((b) => b.kind === 'code'));
  const needsReview = Boolean(progress?.needsReview);
  const quickMinutes = lesson?.readingStats.quickMinutes ?? 4;
  const practiceMinutes = lesson?.readingStats.practiceMinutes ?? meta.estimatedMinutes;
  const deepMinutes =
    lesson?.readingStats.deepMinutes ?? Math.max(practiceMinutes + 3, meta.estimatedMinutes);
  const displayedMinutes =
    learningMode === 'quick'
      ? quickMinutes
      : learningMode === 'deep'
        ? deepMinutes
        : practiceMinutes;
  const markdownEmbedsDiagram = Boolean(lesson?.tiers.quick.includes(`${meta.id}.svg`));

  const handleToggleComplete = async () => {
    await progressRepo.setCompletionState(
      meta.id,
      meta.course,
      isCompleted ? 'IN_PROGRESS' : 'COMPLETED',
    );
  };

  const handleToggleReview = async () => {
    await progressRepo.setUnderstandingAndReview(
      meta.id,
      meta.course,
      progress?.understanding ?? 'learning',
      !needsReview,
      !needsReview ? 'needs_review' : null,
    );
  };

  const handleUnderstanding = async (lvl: UnderstandingLevel) => {
    await progressRepo.setUnderstandingAndReview(
      meta.id,
      meta.course,
      lvl,
      lvl === 'unsure' ? true : needsReview,
      lvl === 'unsure' ? 'not_understood' : progress?.reviewReason ?? null,
    );
  };

  return (
    <div className="flex min-w-0 gap-8 items-start">
      <article className="min-w-0 max-w-full flex-1">
        <div className="mb-6 border-b border-[var(--border-color)] pb-5">
          <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)] mb-2">
            <span>{courseMeta?.title}</span>
            <span>/</span>
            <span className="font-mono uppercase">{meta.id}</span>
            {meta.isSupplementary && (
              <span className="rounded bg-[var(--warning-soft)] px-2 py-0.5 font-medium text-[var(--warning)]">
                Tùy chọn (Không bắt buộc)
              </span>
            )}
          </div>

          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-[var(--text-primary)] m-0">
            {meta.title}
          </h1>
          <p className="mt-1 text-sm text-[var(--text-muted)]">{meta.englishTitle}</p>

          <div className="mt-4 flex flex-wrap items-center gap-3 text-xs">
            <span className="inline-flex items-center gap-1 rounded-full bg-[var(--bg-subtle)] px-3 py-1">
              <Clock className="h-3.5 w-3.5" />
              {displayedMinutes} phút
            </span>
            <span className="inline-flex items-center gap-1 rounded-full bg-[var(--bg-subtle)] px-3 py-1 capitalize">
              <BookOpen className="h-3.5 w-3.5" />
              {meta.difficulty}
            </span>
            <button
              type="button"
              onClick={() => progressRepo.toggleBookmark(meta.id, 'lesson', meta.id, meta.title)}
              className={`inline-flex items-center gap-1 rounded-full border px-3 py-1 ${
                isBookmarkedLesson
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]'
                  : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
              }`}
            >
              <Bookmark className="h-3.5 w-3.5" />
              {isBookmarkedLesson ? 'Đã lưu bài' : 'Lưu bài học'}
            </button>
            <button
              type="button"
              onClick={handleToggleReview}
              className={`inline-flex items-center gap-1 rounded-full border px-3 py-1 ${
                needsReview
                  ? 'border-[var(--warning)] bg-[var(--warning-soft)] text-[var(--warning)]'
                  : 'border-[var(--border-color)] bg-[var(--bg-surface)]'
              }`}
            >
              <Flag className="h-3.5 w-3.5" />
              {needsReview ? 'Đang trong danh sách ôn' : 'Đánh dấu cần ôn'}
            </button>
          </div>

          {meta.libraries && meta.libraries.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs text-[var(--text-secondary)]">
              <span className="inline-flex items-center gap-1 font-medium">
                <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
                Thư viện chính:
              </span>
              {meta.libraries.map((lib) => (
                <Link
                  key={lib}
                  to={`/libraries?q=${encodeURIComponent(lib)}`}
                  className="rounded-md border border-[var(--border-color)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[11px] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                >
                  {lib}
                </Link>
              ))}
            </div>
          )}

          {meta.objectives && meta.objectives.length > 0 && (
            <div className="mt-3 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/70 p-3 text-xs">
              <p className="inline-flex items-center gap-1.5 font-semibold text-[var(--text-primary)] m-0 mb-1.5">
                <Target className="h-3.5 w-3.5 text-[var(--accent)]" />
                Sau bài học này bạn có thể:
              </p>
              <ul className="m-0 pl-4 space-y-0.5 text-[var(--text-secondary)]">
                {meta.objectives.map((obj, idx) => (
                  <li key={idx}>{obj}</li>
                ))}
              </ul>
            </div>
          )}

          {meta.prerequisites.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs text-[var(--text-secondary)]">
              <span className="font-medium">Kiến thức liên quan trước đó:</span>
              {meta.prerequisites.map((preId) => {
                const pre = allLessons.find((x) => x.id === preId);
                return (
                  <Link
                    key={preId}
                    to={`/lesson/${preId}`}
                    className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2 py-0.5 hover:border-[var(--accent)]"
                  >
                    {pre ? `${pre.id.toUpperCase()}: ${pre.title}` : preId}
                  </Link>
                );
              })}
            </div>
          )}
        </div>

        {!lesson ? (
          <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] p-6 text-sm text-[var(--text-secondary)]">
            Nội dung bài học <code>{meta.id}</code> chưa được biên dịch vào gói nội dung.
          </div>
        ) : (
          <>
            {!markdownEmbedsDiagram && (
              <figure className="my-6 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
                <img
                  src={assetPath(lesson.diagramUrl)}
                  alt={`Sơ đồ minh họa cho bài ${lesson.title}`}
                  className="mx-auto max-h-80 w-auto max-w-full h-auto"
                  loading="lazy"
                />
                <figcaption className="mt-2 text-center text-xs text-[var(--text-muted)]">
                  Hình minh họa trực quan: {lesson.title}
                </figcaption>
              </figure>
            )}

            <div
              role="tablist"
              aria-label="Chế độ học bài"
              className="my-5 flex flex-wrap items-center gap-2 rounded-xl border border-[var(--border-color)] bg-[var(--bg-subtle)] p-2"
            >
              {(
                [
                  { id: 'quick', label: `Học nhanh (${quickMinutes} phút)` },
                  { id: 'practice', label: `Thực hành (${practiceMinutes} phút)` },
                  { id: 'deep', label: `Chuyên sâu (${deepMinutes} phút)` },
                ] as const
              ).map((tab) => {
                const selected = learningMode === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    onClick={() => {
                      setLearningMode(tab.id);
                      if (tab.id === 'deep') setDeepExpanded(true);
                    }}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                      selected
                        ? 'bg-[var(--accent)] text-white shadow-xs'
                        : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            <MarkdownView markdown={lesson.tiers.quick} />

            {learningMode === 'quick' ? (
              <>
                <MarkdownView markdown={lesson.tiers.summary} />
                <div className="my-6 rounded-xl border border-[var(--border-color)] bg-[var(--bg-subtle)] p-4 flex flex-wrap items-center justify-between gap-3">
                  <p className="text-xs sm:text-sm text-[var(--text-secondary)] m-0">
                    Muốn xem chi tiết thư viện, workflow chống leakage, phân tích output và AI coding prompt?
                  </p>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setLearningMode('practice')}
                      className="rounded-lg bg-[var(--accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90"
                    >
                      Mở chế độ Thực hành
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setLearningMode('deep');
                        setDeepExpanded(true);
                      }}
                      className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] px-3.5 py-1.5 text-xs font-semibold text-[var(--text-primary)] hover:border-[var(--accent)]"
                    >
                      Mở chế độ Chuyên sâu
                    </button>
                  </div>
                </div>
              </>
            ) : (
              <>
                <MarkdownView markdown={lesson.tiers.practice} />
                <MarkdownView markdown={lesson.tiers.summary} />
              </>
            )}

            {meta.playground && <PlaygroundHost playgroundId={meta.playground} />}
            {meta.extraPlaygrounds?.map((pgId) => (
              <PlaygroundHost key={pgId} playgroundId={pgId} />
            ))}

            <CodeExamplePanel
              key={`code-${meta.id}`}
              lessonId={meta.id}
              courseId={meta.course}
              example={example}
              hasNotebook={lesson.hasNotebook}
              isBookmarked={isBookmarkedCode}
              onToggleBookmark={() =>
                progressRepo.toggleBookmark(meta.id, 'code', `${meta.id}-code`, `Code: ${meta.title}`)
              }
            />

            {learningMode === 'practice' && (
              <section
                id="deep-dive-section"
                aria-label="Chế độ Chuyên sâu"
                className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] overflow-hidden"
              >
                <button
                  type="button"
                  aria-expanded={deepExpanded}
                  onClick={() => setDeepExpanded((prev) => !prev)}
                  className="flex w-full items-center justify-between gap-3 bg-[var(--bg-subtle)] px-5 py-3.5 text-left hover:opacity-90"
                >
                  <span>
                    <span className="block text-sm font-bold text-[var(--text-primary)]">
                      Kiến thức chuyên sâu (Toán nâng cao và tài liệu nghiên cứu tùy chọn)
                    </span>
                    <span className="block text-xs text-[var(--text-muted)] mt-0.5">
                      {deepExpanded
                        ? 'Nhấn để thu gọn phần kiến thức chuyên sâu'
                        : 'Không bắt buộc để hoàn thành lộ trình thực hành'}
                    </span>
                  </span>
                  {deepExpanded ? (
                    <ChevronUp className="h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
                  ) : (
                    <ChevronDown className="h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
                  )}
                </button>
                {deepExpanded && (
                  <div className="p-5 border-t border-[var(--border-color)]">
                    <MarkdownView markdown={lesson.tiers.deep} />
                  </div>
                )}
              </section>
            )}

            {learningMode === 'deep' && (
              <section
                id="deep-dive-section"
                aria-label="Chế độ Chuyên sâu"
                className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5"
              >
                <div className="mb-4 rounded-lg border border-dashed border-[var(--border-color)] bg-[var(--bg-subtle)] px-3 py-2 text-xs text-[var(--text-secondary)]">
                  Phần mở rộng chuyên sâu này không bắt buộc để hoàn thành bài học thực hành.
                </div>
                <MarkdownView markdown={lesson.tiers.deep} />
              </section>
            )}

            <QuizPanel
              key={`quiz-${meta.id}`}
              lessonId={meta.id}
              questions={lesson.quizzes}
              onSubmitted={(score, total, missedIds) => {
                void progressRepo.recordQuizAttempt(meta.id, meta.course, score, total, missedIds);
              }}
              onMarkCompletedSuggested={() => {
                void progressRepo.setCompletionState(meta.id, meta.course, 'COMPLETED');
              }}
            />

            <ExercisePanel
              key={`ex-${meta.id}`}
              exercises={lesson.exercises}
              completedIds={progress?.completedExercises ?? []}
              onToggleDone={(exId) => {
                void progressRepo.toggleExerciseDone(meta.id, meta.course, exId);
              }}
            />

            <LessonNotesPanel key={`notes-${meta.id}`} lessonId={meta.id} />
          </>
        )}

        <div className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold">Mức độ tự đánh giá:</span>
              {(
                [
                  { id: 'unsure', label: 'Chưa hiểu' },
                  { id: 'learning', label: 'Đang nắm dần' },
                  { id: 'solid', label: 'Đã hiểu rõ' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleUnderstanding(item.id)}
                  className={`rounded-md border px-2.5 py-1 ${
                    progress?.understanding === item.id
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                      : 'border-[var(--border-color)]'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleToggleComplete}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition ${
                isCompleted
                  ? 'bg-[var(--success)] text-white'
                  : 'border border-[var(--accent)] text-[var(--accent)] hover:bg-[var(--accent-soft)]'
              }`}
            >
              <CheckCircle2 className="h-4 w-4" />
              {isCompleted ? 'Đã hoàn thành bài học' : 'Đánh dấu đã học'}
            </button>
          </div>
        </div>

        <nav
          aria-label="Điều hướng bài trước và bài sau"
          className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-[var(--border-color)] pt-6"
        >
          {prevLesson ? (
            <Link
              to={`/lesson/${prevLesson.id}`}
              className="flex items-center gap-2 rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] px-4 py-2.5 text-sm hover:border-[var(--accent)]"
            >
              <ArrowLeft className="h-4 w-4" />
              <span>
                <span className="block text-[11px] text-[var(--text-muted)]">Bài trước</span>
                <span className="font-medium">{prevLesson.title}</span>
              </span>
            </Link>
          ) : (
            <div />
          )}

          {nextLesson && (
            <Link
              to={`/lesson/${nextLesson.id}`}
              className="flex items-center gap-2 rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] px-4 py-2.5 text-sm text-right hover:border-[var(--accent)]"
            >
              <span>
                <span className="block text-[11px] text-[var(--text-muted)]">Bài sau</span>
                <span className="font-medium">{nextLesson.title}</span>
              </span>
              <ArrowRight className="h-4 w-4" />
            </Link>
          )}
        </nav>
      </article>

      {lesson && visibleHeadings.length > 0 && (
        <aside className="hidden xl:block w-64 shrink-0 sticky top-20 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
          <p className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2 m-0">
            Trong bài này
          </p>
          <ul className="space-y-1.5 text-xs m-0 p-0 list-none">
            {visibleHeadings.map((h) => (
              <li key={h.id} className={h.level === 3 ? 'pl-3' : ''}>
                <button
                  type="button"
                  onClick={() => {
                    document.getElementById(h.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                    setActiveHeading(h.id);
                  }}
                  className={`block w-full text-left rounded px-2 py-1 transition ${
                    activeHeading === h.id
                      ? 'bg-[var(--accent-soft)] font-semibold text-[var(--accent)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {h.text}
                </button>
              </li>
            ))}
          </ul>
        </aside>
      )}
    </div>
  );
};
