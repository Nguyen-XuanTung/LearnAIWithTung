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
});
