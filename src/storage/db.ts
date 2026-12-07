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

export const CURRENT_DB_SCHEMA_VERSION = 3;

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
  }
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
