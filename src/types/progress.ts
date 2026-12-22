
export type CompletionState = 'NOT_STARTED' | 'IN_PROGRESS' | 'COMPLETED';
export type UnderstandingLevel = 'unsure' | 'learning' | 'solid';
export type ReviewReason = 'not_understood' | 'needs_review' | 'more_practice' | 'quiz_missed';
export type ThemePreference = 'light' | 'dark' | 'system';

export interface LessonProgressRecord {
  lessonId: string;
  courseId: string;
  firstOpenedAt: string;
  lastOpenedAt: string;
  completedAt: string | null;
  readingPosition: number;
  lastViewedSection: string;
  completionState: CompletionState;
  quizAttempts: number;
  bestQuizScore: number | null;
  lastQuizScore: number | null;
  completedExercises: string[];
  understanding: UnderstandingLevel;
  needsReview: boolean;
  reviewReason: ReviewReason | null;
  nextReviewDate: string | null;
  reviewIntervalDays: number;
  /** Completion carried over from this lesson of the first Xử lý ảnh course (src/storage/legacyXla.ts). */
  migratedFrom?: string;
}

export interface NoteRecord {
  id?: number;
  lessonId: string;
  sectionId: string;
  content: string;
  updatedAt: string;
}

export interface BookmarkRecord {
  id?: number;
  lessonId: string;
  kind: 'lesson' | 'formula' | 'code' | 'section';
  targetId: string;
  title: string;
  createdAt: string;
}

export interface QuizAttemptRecord {
  id?: number;
  lessonId: string;
  score: number;
  total: number;
  missedQuestionIds: string[];
  submittedAt: string;
}

export interface StudySessionRecord {
  id?: number;
  lessonId: string;
  date: string;
  activeSeconds: number;
}

export interface UserPreferences {
  id: string;
  theme: ThemePreference;
  fontSizePx: number;
  focusMode: boolean;
  reviewIntervalDays: number;
  studyGoalMinutesPerDay: number;
  studyPlanDays: 30 | 60 | 90 | 180 | null;
  lastLessonId: string | null;
  /** Legacy v2 field, no longer read: lessons have a single reading flow. */
  defaultLearningMode?: 'quick' | 'practice' | 'deep';
}

export interface BackupPayloadV1 {
  schemaVersion: 1;
  app: 'LearnAIWithTung';
  exportedAt: string;
  lessonProgress: LessonProgressRecord[];
  notes: NoteRecord[];
  bookmarks: BookmarkRecord[];
  quizAttempts: QuizAttemptRecord[];
  studySessions: StudySessionRecord[];
  preferences: UserPreferences | null;
  /** 2 for backups exported after the Xử lý ảnh rewrite; absent in older backups. */
  contentVersion?: number;
  /** Records kept from the first Xử lý ảnh course, see src/storage/legacyXla.ts. */
  legacyArchive?: Array<{
    key: string;
    oldLessonId: string;
    kind: 'progress' | 'note' | 'bookmark';
    record: LessonProgressRecord | NoteRecord | BookmarkRecord;
    archivedAt: string;
  }>;
}
