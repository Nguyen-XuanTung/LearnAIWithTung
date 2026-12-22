import { describe, expect, it } from 'vitest';
import Dexie from 'dexie';
import { LearnAIWithTungDB, applyLegacyXlaMigration } from '../../src/storage/db';
import { LEGACY_XLA, XLA_CONTENT_VERSION, migrateLegacyXla, type LegacyData } from '../../src/storage/legacyXla';
import { applyBackupImport, exportBackupPayload, validateBackupJsonText } from '../../src/storage/backupService';
import curriculumManifest from '../../src/generated/curriculum-manifest.json';
import type { BookmarkRecord, LessonProgressRecord, NoteRecord } from '../../src/types/progress';

const T0 = '2026-11-20T08:00:00.000Z';
const T1 = '2026-11-21T09:30:00.000Z';
const NOW = '2026-12-22T00:00:00.000Z';

function rec(lessonId: string, patch: Partial<LessonProgressRecord> = {}): LessonProgressRecord {
  return {
    lessonId,
    courseId: 'image-processing',
    firstOpenedAt: T0,
    lastOpenedAt: T1,
    completedAt: T1,
    readingPosition: 1,
    lastViewedSection: 'tu-lam-tren-giay',
    completionState: 'COMPLETED',
    quizAttempts: 0,
    bestQuizScore: null,
    lastQuizScore: null,
    completedExercises: [],
    understanding: 'solid',
    needsReview: false,
    reviewReason: null,
    nextReviewDate: null,
    reviewIntervalDays: 3,
    ...patch,
  };
}

/** Data a learner of the 14-lesson course could have. */
function oldCourseData(): LegacyData {
  return {
    lessonProgress: [
      rec('xla-01', { quizAttempts: 2, bestQuizScore: 83, lastQuizScore: 67, needsReview: true, reviewReason: 'quiz_missed', nextReviewDate: '2026-11-24' }),
      rec('xla-10'),
      rec('xla-06'),
      rec('xla-12', { completionState: 'IN_PROGRESS', completedAt: null, readingPosition: 0.4 }),
      rec('ml-03', { courseId: 'ml-fundamentals' }),
    ],
    notes: [
      { id: 1, lessonId: 'xla-01', sectionId: 'general', content: 'f(x, y): x là hàng, y là cột', updatedAt: T1 },
      { id: 2, lessonId: 'xla-10', sectionId: 'general', content: 'HSI: H là góc', updatedAt: T1 },
      { id: 3, lessonId: 'xla-12', sectionId: 'general', content: 'Otsu: ngưỡng ở thung lũng', updatedAt: T1 },
      { id: 4, lessonId: 'ml-03', sectionId: 'general', content: 'không liên quan', updatedAt: T1 },
    ],
    bookmarks: [
      { id: 1, lessonId: 'xla-01', kind: 'lesson', targetId: 'xla-01', title: 'Ảnh số, lấy mẫu và lượng tử hóa', createdAt: T0 },
      { id: 2, lessonId: 'xla-01', kind: 'code', targetId: 'xla-01-code', title: 'Code: Ảnh số', createdAt: T0 },
      { id: 3, lessonId: 'xla-18', kind: 'lesson', targetId: 'xla-18', title: 'Lấy mẫu và độ phân giải', createdAt: T1 },
      { id: 4, lessonId: 'xla-10', kind: 'lesson', targetId: 'xla-10', title: 'Ảnh màu và các hệ màu', createdAt: T0 },
    ],
    lastLessonId: 'xla-01',
  };
}

const byId = (rows: LessonProgressRecord[]) => new Map(rows.map((r) => [r.lessonId, r]));

describe('legacy Xử lý ảnh mapping', () => {
  it('names only lessons that exist, in the image-processing course', () => {
    const lessons = new Map(
      (curriculumManifest.lessons as Array<{ id: string; course: string }>).map((l) => [l.id, l.course]),
    );
    expect(Object.keys(LEGACY_XLA)).toHaveLength(14);
    for (const [oldId, entry] of Object.entries(LEGACY_XLA)) {
      expect(lessons.get(oldId)).toBe('image-processing');
      for (const id of entry.alsoCovers) expect(lessons.get(id)).toBe('image-processing');
      if (!entry.sameIdFits) expect(entry.alsoCovers.length).toBeGreaterThan(0);
    }
  });
});

describe('migrateLegacyXla', () => {
  const first = migrateLegacyXla(oldCourseData(), [], NOW);
  const p = byId(first.data.lessonProgress);

  it('does not mark the new xla-01 (chapter 2 exercises) complete, but keeps its quiz statistics', () => {
    const r = p.get('xla-01')!;
    expect(r.completionState).toBe('NOT_STARTED');
    expect(r.completedAt).toBeNull();
    expect(r.readingPosition).toBe(0);
    expect(r.lastViewedSection).toBe('');
    expect([r.quizAttempts, r.bestQuizScore, r.lastQuizScore]).toEqual([2, 83, 67]);
    expect([r.needsReview, r.reviewReason]).toEqual([true, 'quiz_missed']);
    expect(r.migratedFrom).toBeUndefined();
  });

  it('carries completion to the lessons that teach what the old lesson taught, and says where it came from', () => {
    for (const id of ['xla-18', 'xla-19', 'xla-20']) {
      expect(p.get(id)).toMatchObject({ completionState: 'COMPLETED', completedAt: T1, migratedFrom: 'xla-01', readingPosition: 0 });
    }
    for (const id of ['xla-10', 'xla-33', 'xla-34', 'xla-35']) {
      expect(p.get(id)).toMatchObject({ completionState: 'COMPLETED', migratedFrom: 'xla-10' });
    }
    expect(p.get('xla-06')).toMatchObject({ completionState: 'COMPLETED', migratedFrom: 'xla-06' });
    // Topics the old lessons only summarised get nothing.
    for (const id of ['xla-01', 'xla-36', 'xla-37', 'xla-50']) expect(p.get(id)?.completionState ?? 'NOT_STARTED').not.toBe('COMPLETED');
  });

  it('leaves unfinished lessons and other courses alone', () => {
    expect(p.get('xla-12')).toEqual(rec('xla-12', { completionState: 'IN_PROGRESS', completedAt: null, readingPosition: 0.4 }));
    expect(p.get('ml-03')).toEqual(rec('ml-03', { courseId: 'ml-fundamentals' }));
    expect(p.has('xla-24')).toBe(false);
  });

  it('keeps every note text unchanged, labelled with the old lesson when its topic moved', () => {
    const notes = new Map(first.data.notes.map((n) => [n.id, n]));
    expect(notes.get(1)).toMatchObject({ lessonId: 'xla-18', sectionId: 'legacy-xla-01-general', content: 'f(x, y): x là hàng, y là cột' });
    expect(notes.get(2)).toMatchObject({ lessonId: 'xla-10', sectionId: 'legacy-xla-10-general', content: 'HSI: H là góc' });
    expect(notes.get(3)).toMatchObject({ lessonId: 'xla-12', sectionId: 'general' });
    expect(notes.get(4)).toMatchObject({ lessonId: 'ml-03', sectionId: 'general' });
    expect(first.data.notes).toHaveLength(4);
  });

  it('moves bookmarks of the changed lesson without duplicating one that already exists', () => {
    const bms = first.data.bookmarks;
    expect(bms.filter((b) => b.lessonId === 'xla-01')).toHaveLength(0);
    expect(bms.filter((b) => b.lessonId === 'xla-18' && b.kind === 'lesson')).toHaveLength(1);
    expect(bms.find((b) => b.kind === 'code')).toMatchObject({ lessonId: 'xla-18', targetId: 'xla-18-code' });
    expect(bms.find((b) => b.lessonId === 'xla-10')).toMatchObject({ targetId: 'xla-10' });
    expect(first.data.lastLessonId).toBe('xla-18');
  });

  it('archives every record it changed or dropped, so nothing disappears', () => {
    const keys = first.archive.map((a) => a.key).sort();
    expect(keys).toEqual([
      'bookmark:xla-01:code:xla-01-code',
      'bookmark:xla-01:lesson:xla-01',
      'note:xla-01:general',
      'note:xla-10:general',
      'progress:xla-01:xla-01',
    ]);
    const archivedProgress = first.archive.find((a) => a.kind === 'progress')!.record as LessonProgressRecord;
    expect(archivedProgress).toEqual(oldCourseData().lessonProgress[0]);
    // Every original bookmark is either still listed or archived.
    const listed = new Set(first.data.bookmarks.map((b) => b.id));
    const archivedIds = new Set(first.archive.filter((a) => a.kind === 'bookmark').map((a) => (a.record as BookmarkRecord).id));
    for (const b of oldCourseData().bookmarks) expect(listed.has(b.id) || archivedIds.has(b.id)).toBe(true);
  });

  it('changes nothing when run again, however many times', () => {
    let data = first.data;
    let archive = first.archive;
    for (let i = 0; i < 3; i++) {
      const again = migrateLegacyXla(data, archive, `2026-12-2${3 + i}T00:00:00.000Z`);
      expect(again.archive).toEqual([]);
      expect(again.data).toEqual(data);
      data = again.data;
      archive = [...archive, ...again.archive];
    }
  });

  it('does not touch progress made in the new course after the migration', () => {
    const later = structuredClone(first.data);
    const x01 = later.lessonProgress.find((r) => r.lessonId === 'xla-01')!;
    Object.assign(x01, { completionState: 'COMPLETED', completedAt: NOW, readingPosition: 1 });
    later.notes.push({ id: 9, lessonId: 'xla-01', sectionId: 'general', content: 'ghi chú mới', updatedAt: NOW });
    const again = migrateLegacyXla(later, first.archive, NOW);
    expect(again.data).toEqual(later);
    expect(again.archive).toEqual([]);
  });
});

const V3_STORES = {
  lessonProgress: 'lessonId, courseId, completionState, needsReview, nextReviewDate, lastOpenedAt',
  notes: '++id, lessonId, [lessonId+sectionId], updatedAt',
  bookmarks: '++id, lessonId, kind, [lessonId+kind+targetId], createdAt',
  quizAttempts: '++id, lessonId, submittedAt',
  studySessions: '++id, lessonId, date, [lessonId+date]',
  preferences: 'id',
};

async function seedV3(name: string): Promise<void> {
  const v3 = new Dexie(name);
  v3.version(3).stores(V3_STORES);
  await v3.open();
  const data = oldCourseData();
  await v3.table('lessonProgress').bulkPut(data.lessonProgress);
  await v3.table('notes').bulkAdd(data.notes);
  await v3.table('bookmarks').bulkAdd(data.bookmarks);
  await v3.table('quizAttempts').add({ lessonId: 'xla-01', score: 5, total: 6, missedQuestionIds: ['xla-01-q4'], submittedAt: T1 });
  await v3.table('studySessions').add({ lessonId: 'xla-01', date: '2026-11-21', activeSeconds: 600 });
  await v3.table('preferences').put({ id: 'default', theme: 'system', fontSizePx: 17, focusMode: false, reviewIntervalDays: 3, studyGoalMinutesPerDay: 45, studyPlanDays: null, lastLessonId: 'xla-01' });
  v3.close();
}

async function snapshot(db: LearnAIWithTungDB) {
  return {
    progress: await db.lessonProgress.orderBy('lessonId').toArray(),
    notes: await db.notes.orderBy('id').toArray(),
    bookmarks: await db.bookmarks.orderBy('id').toArray(),
    quizAttempts: await db.quizAttempts.toArray(),
    studySessions: await db.studySessions.toArray(),
    archive: await db.legacyArchive.orderBy('key').toArray(),
    prefs: await db.preferences.get('default'),
  };
}

describe('IndexedDB upgrade v3 -> v4', () => {
  it('migrates a v3 database once, keeps quiz and study history, and is stable on reopen and rerun', async () => {
    const name = `xla-upgrade-${Math.random().toString(36).slice(2)}`;
    await seedV3(name);

    const db = new LearnAIWithTungDB(name);
    await db.open();
    const after = await snapshot(db);
    expect(after.progress.find((r) => r.lessonId === 'xla-19')).toMatchObject({ completionState: 'COMPLETED', migratedFrom: 'xla-01' });
    expect(after.progress.find((r) => r.lessonId === 'xla-01')?.completionState).toBe('NOT_STARTED');
    expect(after.notes.find((n) => n.id === 1)).toMatchObject({ lessonId: 'xla-18', sectionId: 'legacy-xla-01-general' });
    expect(after.bookmarks).toHaveLength(3);
    expect(after.archive).toHaveLength(5);
    expect(after.quizAttempts).toHaveLength(1);
    expect(after.studySessions).toHaveLength(1);
    expect(after.prefs?.lastLessonId).toBe('xla-18');
    db.close();

    const reopened = new LearnAIWithTungDB(name);
    await reopened.open();
    expect(await snapshot(reopened)).toEqual(after);

    // Running the migration by hand again must not change or duplicate anything.
    await applyLegacyXlaMigration(reopened, '2026-12-30T00:00:00.000Z');
    await applyLegacyXlaMigration(reopened, '2026-12-31T00:00:00.000Z');
    expect(await snapshot(reopened)).toEqual(after);
    reopened.close();
  });

  it('starts a new browser with an empty archive', async () => {
    const db = new LearnAIWithTungDB(`xla-fresh-${Math.random().toString(36).slice(2)}`);
    await db.open();
    expect(await db.legacyArchive.count()).toBe(0);
    db.close();
  });
});

describe('backups across the rewrite', () => {
  const oldBackup = () => {
    const data = oldCourseData();
    return JSON.stringify({
      schemaVersion: 1,
      app: 'LearnAIWithTung',
      exportedAt: '2026-11-30T00:00:00.000Z',
      lessonProgress: data.lessonProgress,
      notes: data.notes,
      bookmarks: data.bookmarks,
      quizAttempts: [],
      studySessions: [],
      preferences: null,
    });
  };

  it('migrates an old backup on import, and importing it twice adds nothing', async () => {
    const db = new LearnAIWithTungDB(`xla-import-${Math.random().toString(36).slice(2)}`);
    await db.open();
    const preview = validateBackupJsonText(oldBackup());
    expect(preview.valid).toBe(true);
    await applyBackupImport(preview.payload!, 'merge', db);
    const once = await snapshot(db);
    expect(once.progress.find((r) => r.lessonId === 'xla-20')).toMatchObject({ completionState: 'COMPLETED', migratedFrom: 'xla-01' });
    expect(once.progress.find((r) => r.lessonId === 'xla-01')?.completionState).toBe('NOT_STARTED');
    expect(once.notes.map((n: NoteRecord) => n.content).sort()).toEqual(oldCourseData().notes.map((n) => n.content).sort());
    expect(once.archive).toHaveLength(5);

    await applyBackupImport(validateBackupJsonText(oldBackup()).payload!, 'merge', db);
    const twice = await snapshot(db);
    expect(twice.progress).toEqual(once.progress);
    expect(twice.notes.map(({ id: _id, ...n }) => n)).toEqual(once.notes.map(({ id: _id, ...n }) => n));
    expect(twice.bookmarks).toHaveLength(once.bookmarks.length);
    expect(twice.archive).toEqual(once.archive);
    db.close();
  });

  it('exports the content version and archive, and a new backup round-trips unchanged', async () => {
    const name = `xla-roundtrip-${Math.random().toString(36).slice(2)}`;
    await seedV3(name);
    const db = new LearnAIWithTungDB(name);
    await db.open();
    const before = await snapshot(db);
    const payload = await exportBackupPayload(db);
    expect(payload.contentVersion).toBe(XLA_CONTENT_VERSION);
    expect(payload.legacyArchive).toHaveLength(5);

    const preview = validateBackupJsonText(JSON.stringify(payload));
    await applyBackupImport(preview.payload!, 'replace', db);
    const after = await snapshot(db);
    expect(after.progress).toEqual(before.progress);
    expect(after.archive).toEqual(before.archive);
    expect(after.notes.map(({ id: _id, ...n }) => n)).toEqual(before.notes.map(({ id: _id, ...n }) => n));
    db.close();
  });
});
