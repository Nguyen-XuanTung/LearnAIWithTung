import { describe, expect, it } from 'vitest';
import Dexie from 'dexie';
import { LearnAIWithTungDB, resolveMigratedCourseId } from '../../src/storage/db';
import { applyBackupImport, validateBackupJsonText } from '../../src/storage/backupService';

describe('Dexie schema v1 -> v2 -> v3 migration and v1 backup compatibility', () => {
  it('upgrades existing v1 lessonProgress records, backfills review fields, and remaps legacy courseIds without data loss', async () => {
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
    await v1.table('lessonProgress').bulkPut([
      {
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
      },
      {
        lessonId: 'ml-03',
        courseId: 'machine-learning',
        firstOpenedAt: '2026-11-25T02:00:00Z',
        lastOpenedAt: '2026-11-25T02:10:00Z',
        completedAt: '2026-11-25T02:10:00Z',
        readingPosition: 1,
        lastViewedSection: 'tom-tat',
        completionState: 'COMPLETED',
        quizAttempts: 1,
        bestQuizScore: 100,
        lastQuizScore: 100,
        completedExercises: ['ml-03-ex1'],
        understanding: 'solid',
        needsReview: false,
        reviewReason: null,
      },
    ]);
    v1.close();

    const v3 = new LearnAIWithTungDB(dbName);
    await v3.open();
    const migratedFnd = await v3.lessonProgress.get('fnd-01');
    const migratedMl = await v3.lessonProgress.get('ml-03');
    expect(migratedFnd?.completionState).toBe('COMPLETED');
    expect(migratedFnd?.courseId).toBe('python-practical');
    expect(migratedFnd?.reviewIntervalDays).toBe(3);
    expect(migratedFnd?.nextReviewDate).toBeNull();

    expect(migratedMl?.completionState).toBe('COMPLETED');
    expect(migratedMl?.courseId).toBe('ml-fundamentals');
    v3.close();
  });

  it('remaps legacy courseId values when importing a v1 backup JSON payload', async () => {
    expect(resolveMigratedCourseId('nlp-01', 'natural-language-processing')).toBe('nlp');
    expect(resolveMigratedCourseId('fnd-08', 'foundations')).toBe('data-science');

    const dbName = `backup-mig-${Math.random().toString(36).slice(2)}`;
    const db = new LearnAIWithTungDB(dbName);
    const v1Payload = JSON.stringify({
      app: 'LearnAIWithTung',
      schemaVersion: 1,
      exportedAt: '2026-11-25T00:00:00Z',
      lessonProgress: [
        {
          lessonId: 'nlp-01',
          courseId: 'natural-language-processing',
          firstOpenedAt: '2026-11-25T00:00:00Z',
          lastOpenedAt: '2026-11-25T00:00:00Z',
          completedAt: '2026-11-25T00:00:00Z',
          readingPosition: 1,
          lastViewedSection: 'tom-tat',
          completionState: 'COMPLETED',
          quizAttempts: 1,
          bestQuizScore: 80,
          lastQuizScore: 80,
          completedExercises: ['nlp-01-ex1'],
          understanding: 'solid',
          needsReview: false,
          reviewReason: null,
        },
      ],
      notes: [],
      bookmarks: [],
    });

    const validation = validateBackupJsonText(v1Payload);
    expect(validation.valid).toBe(true);
    await applyBackupImport(validation.payload!, 'replace', db);
    const restored = await db.lessonProgress.get('nlp-01');
    expect(restored?.courseId).toBe('nlp');
    expect(restored?.completionState).toBe('COMPLETED');
    db.close();
  });
});
