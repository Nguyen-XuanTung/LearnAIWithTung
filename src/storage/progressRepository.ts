import { addDaysIso, todayDateStr } from '../lib/text';
import type {
  BookmarkRecord,
  CompletionState,
  LessonProgressRecord,
  NoteRecord,
  ReviewReason,
  UnderstandingLevel,
  UserPreferences,
} from '../types/progress';
import { DEFAULT_PREFERENCES, type LearnAIWithTungDB, db } from './db';

export class ProgressRepository {
  private database: LearnAIWithTungDB;

  constructor(database: LearnAIWithTungDB = db) {
    this.database = database;
  }

  async getPreferences(): Promise<UserPreferences> {
    const row = await this.database.preferences.get('default');
    if (row) return row;
    await this.database.preferences.put(DEFAULT_PREFERENCES);
    return DEFAULT_PREFERENCES;
  }

  async updatePreferences(patch: Partial<UserPreferences>): Promise<UserPreferences> {
    const current = await this.getPreferences();
    const updated: UserPreferences = { ...current, ...patch, id: 'default' };
    await this.database.preferences.put(updated);
    return updated;
  }

  async getLessonProgress(lessonId: string): Promise<LessonProgressRecord | undefined> {
    return this.database.lessonProgress.get(lessonId);
  }

  async getAllProgress(): Promise<LessonProgressRecord[]> {
    return this.database.lessonProgress.toArray();
  }

  async markLessonOpened(lessonId: string, courseId: string): Promise<LessonProgressRecord> {
    const now = new Date().toISOString();
    const existing = await this.database.lessonProgress.get(lessonId);
    const prefs = await this.getPreferences();
    await this.updatePreferences({ lastLessonId: lessonId });

    if (existing) {
      const updated: LessonProgressRecord = {
        ...existing,
        lastOpenedAt: now,
        completionState:
          existing.completionState === 'NOT_STARTED' ? 'IN_PROGRESS' : existing.completionState,
      };
      await this.database.lessonProgress.put(updated);
      return updated;
    }

    const created: LessonProgressRecord = {
      lessonId,
      courseId,
      firstOpenedAt: now,
      lastOpenedAt: now,
      completedAt: null,
      readingPosition: 0,
      lastViewedSection: '',
      completionState: 'IN_PROGRESS',
      quizAttempts: 0,
      bestQuizScore: null,
      lastQuizScore: null,
      completedExercises: [],
      understanding: 'learning',
      needsReview: false,
      reviewReason: null,
      nextReviewDate: null,
      reviewIntervalDays: prefs.reviewIntervalDays,
    };
    await this.database.lessonProgress.put(created);
    return created;
  }

  async saveReadingPosition(
    lessonId: string,
    courseId: string,
    readingPosition: number,
    lastViewedSection: string,
  ): Promise<void> {
    const rec =
      (await this.database.lessonProgress.get(lessonId)) ??
      (await this.markLessonOpened(lessonId, courseId));
    await this.database.lessonProgress.put({
      ...rec,
      readingPosition: Math.max(0, Math.min(1, readingPosition)),
      lastViewedSection,
      lastOpenedAt: new Date().toISOString(),
    });
  }

  async setCompletionState(
    lessonId: string,
    courseId: string,
    state: CompletionState,
  ): Promise<LessonProgressRecord> {
    const rec =
      (await this.database.lessonProgress.get(lessonId)) ??
      (await this.markLessonOpened(lessonId, courseId));
    const now = new Date().toISOString();
    const updated: LessonProgressRecord = {
      ...rec,
      completionState: state,
      completedAt: state === 'COMPLETED' ? (rec.completedAt ?? now) : null,
      lastOpenedAt: now,
    };
    await this.database.lessonProgress.put(updated);
    return updated;
  }

  async setUnderstandingAndReview(
    lessonId: string,
    courseId: string,
    understanding: UnderstandingLevel,
    needsReview: boolean,
    reviewReason: ReviewReason | null,
    intervalDays?: number,
  ): Promise<LessonProgressRecord> {
    const rec =
      (await this.database.lessonProgress.get(lessonId)) ??
      (await this.markLessonOpened(lessonId, courseId));
    const prefs = await this.getPreferences();
    const days = intervalDays ?? rec.reviewIntervalDays ?? prefs.reviewIntervalDays;
    const updated: LessonProgressRecord = {
      ...rec,
      understanding,
      needsReview,
      reviewReason: needsReview ? (reviewReason ?? 'needs_review') : null,
      reviewIntervalDays: days,
      nextReviewDate: needsReview ? addDaysIso(new Date(), days) : null,
      lastOpenedAt: new Date().toISOString(),
    };
    await this.database.lessonProgress.put(updated);
    return updated;
  }

  async toggleExerciseDone(lessonId: string, courseId: string, exerciseId: string): Promise<string[]> {
    const rec =
      (await this.database.lessonProgress.get(lessonId)) ??
      (await this.markLessonOpened(lessonId, courseId));
    const exists = rec.completedExercises.includes(exerciseId);
    const next = exists
      ? rec.completedExercises.filter((x) => x !== exerciseId)
      : [...rec.completedExercises, exerciseId];
    await this.database.lessonProgress.put({
      ...rec,
      completedExercises: next,
      lastOpenedAt: new Date().toISOString(),
    });
    return next;
  }

  async recordQuizAttempt(
    lessonId: string,
    courseId: string,
    score: number,
    total: number,
    missedQuestionIds: string[],
  ): Promise<LessonProgressRecord> {
    const rec =
      (await this.database.lessonProgress.get(lessonId)) ??
      (await this.markLessonOpened(lessonId, courseId));
    const pct = total > 0 ? Math.round((score / total) * 100) : 0;
    const now = new Date().toISOString();
    await this.database.quizAttempts.add({
      lessonId,
      score,
      total,
      missedQuestionIds,
      submittedAt: now,
    });
    const prefs = await this.getPreferences();
    const shouldFlagReview = missedQuestionIds.length > 0;
    const updated: LessonProgressRecord = {
      ...rec,
      quizAttempts: rec.quizAttempts + 1,
      lastQuizScore: pct,
      bestQuizScore: rec.bestQuizScore === null ? pct : Math.max(rec.bestQuizScore, pct),
      needsReview: shouldFlagReview ? true : rec.needsReview,
      reviewReason: shouldFlagReview ? 'quiz_missed' : rec.reviewReason,
      nextReviewDate: shouldFlagReview
        ? addDaysIso(new Date(), rec.reviewIntervalDays || prefs.reviewIntervalDays)
        : rec.nextReviewDate,
      lastOpenedAt: now,
    };
    await this.database.lessonProgress.put(updated);
    return updated;
  }

  async saveNote(lessonId: string, sectionId: string, content: string): Promise<void> {
    const existing = await this.database.notes
      .where('[lessonId+sectionId]')
      .equals([lessonId, sectionId])
      .first();
    const now = new Date().toISOString();
    if (!content.trim()) {
      if (existing?.id !== undefined) {
        await this.database.notes.delete(existing.id);
      }
      return;
    }
    if (existing?.id !== undefined) {
      await this.database.notes.update(existing.id, { content, updatedAt: now });
    } else {
      await this.database.notes.add({ lessonId, sectionId, content, updatedAt: now });
    }
  }

  async deleteNote(id: number): Promise<void> {
    await this.database.notes.delete(id);
  }

  async getNotesForLesson(lessonId: string): Promise<NoteRecord[]> {
    return this.database.notes.where('lessonId').equals(lessonId).toArray();
  }

  async getAllNotes(): Promise<NoteRecord[]> {
    return this.database.notes.orderBy('updatedAt').reverse().toArray();
  }

  async toggleBookmark(
    lessonId: string,
    kind: BookmarkRecord['kind'],
    targetId: string,
    title: string,
  ): Promise<boolean> {
    const existing = await this.database.bookmarks
      .where('[lessonId+kind+targetId]')
      .equals([lessonId, kind, targetId])
      .first();
    if (existing?.id !== undefined) {
      await this.database.bookmarks.delete(existing.id);
      return false;
    }
    await this.database.bookmarks.add({
      lessonId,
      kind,
      targetId,
      title,
      createdAt: new Date().toISOString(),
    });
    return true;
  }

  async getAllBookmarks(): Promise<BookmarkRecord[]> {
    return this.database.bookmarks.orderBy('createdAt').reverse().toArray();
  }

  async addActiveStudySeconds(lessonId: string, deltaSeconds: number): Promise<void> {
    if (deltaSeconds <= 0 || deltaSeconds > 120) return;
    const date = todayDateStr();
    const existing = await this.database.studySessions
      .where('[lessonId+date]')
      .equals([lessonId, date])
      .first();
    if (existing?.id !== undefined) {
      await this.database.studySessions.update(existing.id, {
        activeSeconds: existing.activeSeconds + deltaSeconds,
      });
    } else {
      await this.database.studySessions.add({ lessonId, date, activeSeconds: deltaSeconds });
    }
  }

  async getTotalStudySeconds(): Promise<number> {
    const all = await this.database.studySessions.toArray();
    return all.reduce((sum, row) => sum + row.activeSeconds, 0);
  }

  async resetAllData(): Promise<void> {
    await this.database.transaction(
      'rw',
      [
        this.database.lessonProgress,
        this.database.notes,
        this.database.bookmarks,
        this.database.quizAttempts,
        this.database.studySessions,
        this.database.preferences,
        this.database.legacyArchive,
      ],
      async () => {
        await this.database.legacyArchive.clear();
        await this.database.lessonProgress.clear();
        await this.database.notes.clear();
        await this.database.bookmarks.clear();
        await this.database.quizAttempts.clear();
        await this.database.studySessions.clear();
        await this.database.preferences.put(DEFAULT_PREFERENCES);
      },
    );
  }
}

export const progressRepo = new ProgressRepository();
