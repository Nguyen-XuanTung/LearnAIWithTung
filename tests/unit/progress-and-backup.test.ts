import { describe, expect, it, beforeEach } from 'vitest';
import { LearnAIWithTungDB } from '../../src/storage/db';
import { ProgressRepository } from '../../src/storage/progressRepository';
import {
  applyBackupImport,
  exportBackupPayload,
  MAX_BACKUP_BYTES,
  validateBackupJsonText,
} from '../../src/storage/backupService';

describe('ProgressRepository and BackupService', () => {
  let db: LearnAIWithTungDB;
  let repo: ProgressRepository;

  beforeEach(async () => {
    db = new LearnAIWithTungDB(`test-db-${Math.random().toString(36).slice(2)}`);
    repo = new ProgressRepository(db);
  });

  it('starts new user at clean zero state', async () => {
    const progress = await repo.getAllProgress();
    const notes = await repo.getAllNotes();
    const bookmarks = await repo.getAllBookmarks();
    const totalSec = await repo.getTotalStudySeconds();
    expect(progress).toEqual([]);
    expect(notes).toEqual([]);
    expect(bookmarks).toEqual([]);
    expect(totalSec).toBe(0);
  });

  it('tracks opening, explicit completion, quiz review flagging, notes, and bookmarks', async () => {
    await repo.markLessonOpened('fnd-01', 'foundations');
    let rec = await repo.getLessonProgress('fnd-01');
    expect(rec?.completionState).toBe('IN_PROGRESS');

    await repo.recordQuizAttempt('fnd-01', 'foundations', 2, 3, ['fnd-01-q2']);
    rec = await repo.getLessonProgress('fnd-01');
    expect(rec?.bestQuizScore).toBe(67);
    expect(rec?.needsReview).toBe(true);
    expect(rec?.reviewReason).toBe('quiz_missed');

    await repo.setCompletionState('fnd-01', 'foundations', 'COMPLETED');
    rec = await repo.getLessonProgress('fnd-01');
    expect(rec?.completionState).toBe('COMPLETED');
    expect(rec?.completedAt).not.toBeNull();

    await repo.saveNote('fnd-01', 'general', 'Ghi chú ôn tập');
    expect((await repo.getNotesForLesson('fnd-01'))[0].content).toBe('Ghi chú ôn tập');

    const added = await repo.toggleBookmark('fnd-01', 'lesson', 'fnd-01', 'Python cho ML');
    expect(added).toBe(true);
    expect((await repo.getAllBookmarks()).length).toBe(1);
  });

  it('exports valid JSON backup, rejects invalid/oversized JSON without data loss, and restores cleanly', async () => {
    await repo.setCompletionState('fnd-01', 'foundations', 'COMPLETED');
    const backup = await exportBackupPayload(db);
    const jsonText = JSON.stringify(backup);

    const validPreview = validateBackupJsonText(jsonText);
    expect(validPreview.valid).toBe(true);
    expect(validPreview.completedCount).toBe(1);

    const badJson = validateBackupJsonText('{broken json');
    expect(badJson.valid).toBe(false);

    const protoPoison = validateBackupJsonText('{"app":"LearnAIWithTung","schemaVersion":1,"__proto__":{"polluted":true},"lessonProgress":[],"notes":[],"bookmarks":[]}');
    expect(protoPoison.valid).toBe(false);

    const huge = 'a'.repeat(MAX_BACKUP_BYTES + 10);
    expect(validateBackupJsonText(huge).valid).toBe(false);

    // Existing progress stays intact after rejected imports
    expect((await repo.getLessonProgress('fnd-01'))?.completionState).toBe('COMPLETED');

    await repo.resetAllData();
    expect((await repo.getAllProgress()).length).toBe(0);

    await applyBackupImport(validPreview.payload!, 'replace', db);
    expect((await repo.getLessonProgress('fnd-01'))?.completionState).toBe('COMPLETED');
  });

  it('persists resume lastLessonId, toggles review queue & bookmarks, merges backup safely, and rejects corrupt nested items', async () => {
    await repo.markLessonOpened('ml-03', 'machine-learning');
    expect((await repo.getPreferences()).lastLessonId).toBe('ml-03');

    await repo.setUnderstandingAndReview('ml-03', 'machine-learning', 'unsure', true, 'not_understood');
    let rec = await repo.getLessonProgress('ml-03');
    expect(rec?.needsReview).toBe(true);
    expect(rec?.reviewReason).toBe('not_understood');

    await repo.setUnderstandingAndReview('ml-03', 'machine-learning', 'solid', false, null);
    rec = await repo.getLessonProgress('ml-03');
    expect(rec?.needsReview).toBe(false);
    expect(rec?.nextReviewDate).toBeNull();

    await repo.saveNote('ml-03', 'general', 'Ghi chú ban đầu');
    await repo.saveNote('ml-03', 'general', '   ');
    expect(await repo.getNotesForLesson('ml-03')).toEqual([]);

    expect(await repo.toggleBookmark('ml-03', 'lesson', 'ml-03', 'Linear Regression')).toBe(true);
    expect(await repo.toggleBookmark('ml-03', 'lesson', 'ml-03', 'Linear Regression')).toBe(false);

    await repo.recordQuizAttempt('ml-03', 'machine-learning', 3, 4, ['ml-03-q2']);
    await repo.addActiveStudySeconds('ml-03', 45);
    const exported = await exportBackupPayload(db);

    // Reject backup with invalid nested bookmark/note/quizAttempt item
    const badNoteJson = JSON.stringify({
      ...exported,
      notes: [{ lessonId: 123, sectionId: 'general', content: 'bad', updatedAt: '2026-01-01' }],
    });
    expect(validateBackupJsonText(badNoteJson).valid).toBe(false);

    const badAttemptJson = JSON.stringify({
      ...exported,
      quizAttempts: [{ lessonId: 'ml-03', score: 'not-a-number', total: 4, missedQuestionIds: [], submittedAt: '2026-01-01' }],
    });
    expect(validateBackupJsonText(badAttemptJson).valid).toBe(false);

    // Merge mode combines non-overlapping records without losing local completed state
    await repo.resetAllData();
    await repo.setCompletionState('fnd-01', 'foundations', 'COMPLETED');
    const preview = validateBackupJsonText(JSON.stringify(exported));
    expect(preview.valid).toBe(true);
    await applyBackupImport(preview.payload!, 'merge', db);

    expect((await repo.getLessonProgress('fnd-01'))?.completionState).toBe('COMPLETED');
    expect((await repo.getLessonProgress('ml-03'))?.bestQuizScore).toBe(75);
    expect(await repo.getTotalStudySeconds()).toBe(45);
  });
});
