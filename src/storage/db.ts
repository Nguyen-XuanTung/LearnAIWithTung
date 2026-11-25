import Dexie, { type Table } from 'dexie';
import type {
  BookmarkRecord,
  LessonProgressRecord,
  NoteRecord,
  QuizAttemptRecord,
  StudySessionRecord,
  UserPreferences,
} from '../types/progress';

export const CURRENT_DB_SCHEMA_VERSION = 2;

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
};
