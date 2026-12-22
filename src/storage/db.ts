import Dexie, { type Table } from 'dexie';
import curriculumManifest from '../generated/curriculum-manifest.json';
import type {
  BookmarkRecord,
  LessonProgressRecord,
  NoteRecord,
  QuizAttemptRecord,
  StudySessionRecord,
  UserPreferences,
} from '../types/progress';
import { type LegacyArchiveRecord, migrateLegacyXla } from './legacyXla';

export const CURRENT_DB_SCHEMA_VERSION = 4;

const LESSON_TO_V2_COURSE = new Map<string, string>(
  (curriculumManifest.lessons as Array<{ id: string; course: string }>).map((l) => [l.id, l.course]),
);

const LEGACY_COURSE_FALLBACK: Record<string, string> = {
  foundations: 'python-practical',
  'machine-learning': 'ml-fundamentals',
  'natural-language-processing': 'nlp',
};

export function resolveMigratedCourseId(lessonId: string, existingCourseId: string): string {
  return LESSON_TO_V2_COURSE.get(lessonId) ?? LEGACY_COURSE_FALLBACK[existingCourseId] ?? existingCourseId;
}

export class LearnAIWithTungDB extends Dexie {
  lessonProgress!: Table<LessonProgressRecord, string>;
  notes!: Table<NoteRecord, number>;
  bookmarks!: Table<BookmarkRecord, number>;
  quizAttempts!: Table<QuizAttemptRecord, number>;
  studySessions!: Table<StudySessionRecord, number>;
  preferences!: Table<UserPreferences, string>;
  legacyArchive!: Table<LegacyArchiveRecord, string>;

  constructor(name = 'LearnAIWithTungDB') {
    super(name);
    this.version(1).stores({
      lessonProgress: 'lessonId, courseId, completionState, needsReview, lastOpenedAt',
      notes: '++id, lessonId, [lessonId+sectionId], updatedAt',
      bookmarks: '++id, lessonId, kind, [lessonId+kind+targetId], createdAt',
      quizAttempts: '++id, lessonId, submittedAt',
      studySessions: '++id, lessonId, date, [lessonId+date]',
      preferences: 'id',
    });
    this.version(2)
      .stores({
        lessonProgress: 'lessonId, courseId, completionState, needsReview, nextReviewDate, lastOpenedAt',
        notes: '++id, lessonId, [lessonId+sectionId], updatedAt',
        bookmarks: '++id, lessonId, kind, [lessonId+kind+targetId], createdAt',
        quizAttempts: '++id, lessonId, submittedAt',
        studySessions: '++id, lessonId, date, [lessonId+date]',
        preferences: 'id',
      })
      .upgrade(async (tx) => {
        await tx
          .table('lessonProgress')
          .toCollection()
          .modify((rec: Partial<LessonProgressRecord>) => {
            if (rec.reviewIntervalDays === undefined) rec.reviewIntervalDays = 3;
            if (rec.nextReviewDate === undefined) rec.nextReviewDate = null;
          });
      });
    this.version(3)
      .stores({
        lessonProgress: 'lessonId, courseId, completionState, needsReview, nextReviewDate, lastOpenedAt',
        notes: '++id, lessonId, [lessonId+sectionId], updatedAt',
        bookmarks: '++id, lessonId, kind, [lessonId+kind+targetId], createdAt',
        quizAttempts: '++id, lessonId, submittedAt',
        studySessions: '++id, lessonId, date, [lessonId+date]',
        preferences: 'id',
      })
      .upgrade(async (tx) => {
        await tx
          .table('lessonProgress')
          .toCollection()
          .modify((rec: Partial<LessonProgressRecord>) => {
            if (rec.lessonId && rec.courseId) {
              rec.courseId = resolveMigratedCourseId(rec.lessonId, rec.courseId);
            }
          });
        await tx
          .table('preferences')
          .toCollection()
          .modify((pref: Partial<UserPreferences>) => {
            if (!pref.defaultLearningMode) {
              pref.defaultLearningMode = 'quick';
            }
          });
      });
    // v4: the Xử lý ảnh course was rewritten from 14 to 52 lessons. Every database older than v4 holds
    // data of the 14-lesson course, so this runs exactly once per browser, on that data.
    this.version(4)
      .stores({
        lessonProgress: 'lessonId, courseId, completionState, needsReview, nextReviewDate, lastOpenedAt',
        notes: '++id, lessonId, [lessonId+sectionId], updatedAt',
        bookmarks: '++id, lessonId, kind, [lessonId+kind+targetId], createdAt',
        quizAttempts: '++id, lessonId, submittedAt',
        studySessions: '++id, lessonId, date, [lessonId+date]',
        preferences: 'id',
        legacyArchive: 'key, oldLessonId',
      })
      .upgrade(async (tx) => {
        await applyLegacyXlaMigration({
          lessonProgress: tx.table('lessonProgress'),
          notes: tx.table('notes'),
          bookmarks: tx.table('bookmarks'),
          preferences: tx.table('preferences'),
          legacyArchive: tx.table('legacyArchive'),
        });
      });
  }
}

interface MigrationTables {
  lessonProgress: Table<LessonProgressRecord, string>;
  notes: Table<NoteRecord, number>;
  bookmarks: Table<BookmarkRecord, number>;
  preferences: Table<UserPreferences, string>;
  legacyArchive: Table<LegacyArchiveRecord, string>;
}

/** Applies migrateLegacyXla to the stored tables. Safe to run more than once. */
export async function applyLegacyXlaMigration(t: MigrationTables, now = new Date().toISOString()): Promise<number> {
  const [lessonProgress, notes, bookmarks, prefs, archive] = await Promise.all([
    t.lessonProgress.toArray(),
    t.notes.toArray(),
    t.bookmarks.toArray(),
    t.preferences.get('default'),
    t.legacyArchive.toArray(),
  ]);
  const result = migrateLegacyXla({ lessonProgress, notes, bookmarks, lastLessonId: prefs?.lastLessonId ?? null }, archive, now);
  if (result.archive.length) await t.legacyArchive.bulkPut(result.archive);

  const keptProgress = new Set(result.data.lessonProgress.map((p) => p.lessonId));
  const removedProgress = lessonProgress.filter((p) => !keptProgress.has(p.lessonId)).map((p) => p.lessonId);
  if (removedProgress.length) await t.lessonProgress.bulkDelete(removedProgress);
  await t.lessonProgress.bulkPut(result.data.lessonProgress);

  await t.notes.bulkPut(result.data.notes);

  const keptBookmarks = new Set(result.data.bookmarks.map((b) => b.id));
  const removedBookmarks = bookmarks.filter((b) => !keptBookmarks.has(b.id)).map((b) => b.id as number);
  if (removedBookmarks.length) await t.bookmarks.bulkDelete(removedBookmarks);
  await t.bookmarks.bulkPut(result.data.bookmarks);

  if (prefs && prefs.lastLessonId !== result.data.lastLessonId) {
    await t.preferences.put({ ...prefs, lastLessonId: result.data.lastLessonId });
  }
  return result.archive.length;
}

export const db = new LearnAIWithTungDB();

export const DEFAULT_PREFERENCES: UserPreferences = {
  id: 'default',
  theme: 'system',
  fontSizePx: 17,
  focusMode: false,
  reviewIntervalDays: 3,
  studyGoalMinutesPerDay: 45,
  studyPlanDays: null,
  lastLessonId: null,
  defaultLearningMode: 'quick',
};
