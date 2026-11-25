import { describe, expect, it } from 'vitest';
import Dexie from 'dexie';
import { LearnAIWithTungDB } from '../../src/storage/db';

describe('Dexie schema v1 -> v2 migration', () => {
  it('upgrades existing v1 lessonProgress records with default review fields without data loss', async () => {
    const dbName = `mig-test-${Math.random().toString(36).slice(2)}`;
    const v1 = new Dexie(dbName);
    v1.version(1).stores({
      lessonProgress: 'lessonId, courseId, completionState, needsReview, lastOpenedAt',
      notes: '++id, lessonId, [lessonId+sectionId], updatedAt',
      bookmarks: '++id, lessonId, kind, [lessonId+kind+targetId], createdAt',
      quizAttempts: '++id, lessonId, submittedAt',
      studySessions: '++id, lessonId, date, [lessonId+date]',
      preferences: 'id',
    });
    await v1.open();
    await v1.table('lessonProgress').put({
      lessonId: 'fnd-01',
      courseId: 'foundations',
      firstOpenedAt: '2026-11-25T01:00:00Z',
      lastOpenedAt: '2026-11-25T01:10:00Z',
      completedAt: '2026-11-25T01:10:00Z',
      readingPosition: 1,
      lastViewedSection: 'tom-tat',
      completionState: 'COMPLETED',
      quizAttempts: 1,
      bestQuizScore: 100,
      lastQuizScore: 100,
      completedExercises: ['fnd-01-ex1'],
      understanding: 'solid',
      needsReview: false,
      reviewReason: null,
    });
    v1.close();

    const v2 = new LearnAIWithTungDB(dbName);
    await v2.open();
    const migrated = await v2.lessonProgress.get('fnd-01');
    expect(migrated?.completionState).toBe('COMPLETED');
    expect(migrated?.reviewIntervalDays).toBe(3);
    expect(migrated?.nextReviewDate).toBeNull();
    v2.close();
  });
});
