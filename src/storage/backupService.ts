import type { BackupPayloadV1, LessonProgressRecord } from '../types/progress';
import { type LearnAIWithTungDB, db, resolveMigratedCourseId } from './db';
import { type LegacyArchiveRecord, XLA_CONTENT_VERSION, migrateLegacyXla } from './legacyXla';

export const MAX_BACKUP_BYTES = 5 * 1024 * 1024; // 5 MB

export interface ImportPreview {
  valid: boolean;
  error?: string;
  exportedAt?: string;
  progressCount: number;
  completedCount: number;
  notesCount: number;
  bookmarksCount: number;
  quizAttemptsCount: number;
  studySessionsCount: number;
  payload?: BackupPayloadV1;
}

function hasDangerousKeys(obj: unknown): boolean {
  if (!obj || typeof obj !== 'object') return false;
  if (Array.isArray(obj)) return obj.some(hasDangerousKeys);
  for (const key of Object.keys(obj)) {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
      return true;
    }
    if (hasDangerousKeys((obj as Record<string, unknown>)[key])) {
      return true;
    }
  }
  return false;
}

export async function exportBackupPayload(database: LearnAIWithTungDB = db): Promise<BackupPayloadV1> {
  const [lessonProgress, notes, bookmarks, quizAttempts, studySessions, prefs, legacyArchive] = await Promise.all([
    database.lessonProgress.toArray(),
    database.notes.toArray(),
    database.bookmarks.toArray(),
    database.quizAttempts.toArray(),
    database.studySessions.toArray(),
    database.preferences.get('default'),
    database.legacyArchive.toArray(),
  ]);
  return {
    schemaVersion: 1,
    app: 'LearnAIWithTung',
    exportedAt: new Date().toISOString(),
    lessonProgress,
    notes,
    bookmarks,
    quizAttempts,
    studySessions,
    preferences: prefs ?? null,
    contentVersion: XLA_CONTENT_VERSION,
    legacyArchive,
  };
}

export function validateBackupJsonText(rawText: string): ImportPreview {
  if (new Blob([rawText]).size > MAX_BACKUP_BYTES) {
    return {
      valid: false,
      error: 'Tệp sao lưu vượt quá giới hạn 5 MB.',
      progressCount: 0,
      completedCount: 0,
      notesCount: 0,
      bookmarksCount: 0,
      quizAttemptsCount: 0,
      studySessionsCount: 0,
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return {
      valid: false,
      error: 'Tệp không phải JSON hợp lệ.',
      progressCount: 0,
      completedCount: 0,
      notesCount: 0,
      bookmarksCount: 0,
      quizAttemptsCount: 0,
      studySessionsCount: 0,
    };
  }

  if (hasDangerousKeys(parsed)) {
    return {
      valid: false,
      error: 'Phát hiện khóa không an toàn trong dữ liệu JSON.',
      progressCount: 0,
      completedCount: 0,
      notesCount: 0,
      bookmarksCount: 0,
      quizAttemptsCount: 0,
      studySessionsCount: 0,
    };
  }

  if (!parsed || typeof parsed !== 'object') {
    return {
      valid: false,
      error: 'Cấu trúc JSON không đúng định dạng bản sao lưu.',
      progressCount: 0,
      completedCount: 0,
      notesCount: 0,
      bookmarksCount: 0,
      quizAttemptsCount: 0,
      studySessionsCount: 0,
    };
  }

  const candidate = parsed as Partial<BackupPayloadV1>;
  if (candidate.app !== 'LearnAIWithTung' || candidate.schemaVersion !== 1) {
    return {
      valid: false,
      error: 'Tệp sao lưu không thuộc LearnAIWithTung schema v1.',
      progressCount: 0,
      completedCount: 0,
      notesCount: 0,
      bookmarksCount: 0,
      quizAttemptsCount: 0,
      studySessionsCount: 0,
    };
  }

  if (
    !Array.isArray(candidate.lessonProgress) ||
    !Array.isArray(candidate.notes) ||
    !Array.isArray(candidate.bookmarks)
  ) {
    return {
      valid: false,
      error: 'Thiếu trường bắt buộc (lessonProgress, notes hoặc bookmarks).',
      progressCount: 0,
      completedCount: 0,
      notesCount: 0,
      bookmarksCount: 0,
      quizAttemptsCount: 0,
      studySessionsCount: 0,
    };
  }

  for (const lp of candidate.lessonProgress) {
    if (!lp || typeof lp.lessonId !== 'string' || typeof lp.courseId !== 'string') {
      return {
        valid: false,
        error: 'Bản ghi tiến độ bài học không hợp lệ.',
        progressCount: 0,
        completedCount: 0,
        notesCount: 0,
        bookmarksCount: 0,
        quizAttemptsCount: 0,
        studySessionsCount: 0,
      };
    }
  }

  for (const note of candidate.notes) {
    if (
      !note ||
      typeof note.lessonId !== 'string' ||
      typeof note.sectionId !== 'string' ||
      typeof note.content !== 'string'
    ) {
      return {
        valid: false,
        error: 'Bản ghi ghi chú không hợp lệ.',
        progressCount: 0,
        completedCount: 0,
        notesCount: 0,
        bookmarksCount: 0,
        quizAttemptsCount: 0,
        studySessionsCount: 0,
      };
    }
  }

  for (const bm of candidate.bookmarks) {
    if (
      !bm ||
      typeof bm.lessonId !== 'string' ||
      typeof bm.kind !== 'string' ||
      typeof bm.targetId !== 'string' ||
      typeof bm.title !== 'string'
    ) {
      return {
        valid: false,
        error: 'Bản ghi bookmark không hợp lệ.',
        progressCount: 0,
        completedCount: 0,
        notesCount: 0,
        bookmarksCount: 0,
        quizAttemptsCount: 0,
        studySessionsCount: 0,
      };
    }
  }

  if (candidate.quizAttempts !== undefined) {
    if (
      !Array.isArray(candidate.quizAttempts) ||
      candidate.quizAttempts.some(
        (qa) =>
          !qa ||
          typeof qa.lessonId !== 'string' ||
          typeof qa.score !== 'number' ||
          typeof qa.total !== 'number' ||
          typeof qa.submittedAt !== 'string',
      )
    ) {
      return {
        valid: false,
        error: 'Bản ghi lịch sử quiz không hợp lệ.',
        progressCount: 0,
        completedCount: 0,
        notesCount: 0,
        bookmarksCount: 0,
        quizAttemptsCount: 0,
        studySessionsCount: 0,
      };
    }
  }

  if (candidate.studySessions !== undefined) {
    if (
      !Array.isArray(candidate.studySessions) ||
      candidate.studySessions.some(
        (ss) =>
          !ss ||
          typeof ss.lessonId !== 'string' ||
          typeof ss.date !== 'string' ||
          typeof ss.activeSeconds !== 'number',
      )
    ) {
      return {
        valid: false,
        error: 'Bản ghi phiên học không hợp lệ.',
        progressCount: 0,
        completedCount: 0,
        notesCount: 0,
        bookmarksCount: 0,
        quizAttemptsCount: 0,
        studySessionsCount: 0,
      };
    }
  }

  const safePayload: BackupPayloadV1 = {
    schemaVersion: 1,
    app: 'LearnAIWithTung',
    exportedAt: typeof candidate.exportedAt === 'string' ? candidate.exportedAt : new Date().toISOString(),
    lessonProgress: candidate.lessonProgress.map((lp) => ({
      ...lp,
      courseId: resolveMigratedCourseId(lp.lessonId, lp.courseId),
      reviewIntervalDays: lp.reviewIntervalDays ?? 3,
      nextReviewDate: lp.nextReviewDate ?? null,
    })),
    notes: candidate.notes,
    bookmarks: candidate.bookmarks,
    quizAttempts: Array.isArray(candidate.quizAttempts) ? candidate.quizAttempts : [],
    studySessions: Array.isArray(candidate.studySessions) ? candidate.studySessions : [],
    preferences: candidate.preferences ?? null,
    contentVersion: candidate.contentVersion === XLA_CONTENT_VERSION ? XLA_CONTENT_VERSION : undefined,
    legacyArchive: Array.isArray(candidate.legacyArchive)
      ? candidate.legacyArchive.filter((a) => a && typeof a.key === 'string' && typeof a.oldLessonId === 'string')
      : [],
  };

  return {
    valid: true,
    exportedAt: safePayload.exportedAt,
    progressCount: safePayload.lessonProgress.length,
    completedCount: safePayload.lessonProgress.filter((p) => p.completionState === 'COMPLETED').length,
    notesCount: safePayload.notes.length,
    bookmarksCount: safePayload.bookmarks.length,
    quizAttemptsCount: safePayload.quizAttempts.length,
    studySessionsCount: safePayload.studySessions.length,
    payload: safePayload,
  };
}

function mergeProgressRecord(
  current: LessonProgressRecord | undefined,
  incoming: LessonProgressRecord,
): LessonProgressRecord {
  if (!current) return incoming;
  const order = { NOT_STARTED: 0, IN_PROGRESS: 1, COMPLETED: 2 };
  const mergedState =
    order[incoming.completionState] >= order[current.completionState]
      ? incoming.completionState
      : current.completionState;
  const bestQuiz =
    current.bestQuizScore === null
      ? incoming.bestQuizScore
      : incoming.bestQuizScore === null
        ? current.bestQuizScore
        : Math.max(current.bestQuizScore, incoming.bestQuizScore);
  const mergedExercises = Array.from(
    new Set([...current.completedExercises, ...(incoming.completedExercises || [])]),
  );
  return {
    ...current,
    ...incoming,
    completionState: mergedState,
    completedAt: current.completedAt ?? incoming.completedAt,
    bestQuizScore: bestQuiz,
    quizAttempts: Math.max(current.quizAttempts, incoming.quizAttempts),
    completedExercises: mergedExercises,
    lastOpenedAt:
      incoming.lastOpenedAt > current.lastOpenedAt ? incoming.lastOpenedAt : current.lastOpenedAt,
  };
}

function stripOptionalId<T extends { id?: number }>(row: T): Omit<T, 'id'> {
  const clone = { ...row };
  delete clone.id;
  return clone;
}

/**
 * A backup made before the Xử lý ảnh rewrite holds data of the 14-lesson course: give it the same
 * migration the database got. A newer backup already has it and passes through unchanged.
 */
export function upgradeBackupPayload(payload: BackupPayloadV1, now = new Date().toISOString()): BackupPayloadV1 {
  if (payload.contentVersion === XLA_CONTENT_VERSION) return payload;
  const result = migrateLegacyXla(
    {
      lessonProgress: payload.lessonProgress,
      notes: payload.notes,
      bookmarks: payload.bookmarks,
      lastLessonId: payload.preferences?.lastLessonId ?? null,
    },
    [],
    now,
  );
  return {
    ...payload,
    lessonProgress: result.data.lessonProgress,
    notes: result.data.notes,
    bookmarks: result.data.bookmarks,
    preferences: payload.preferences ? { ...payload.preferences, lastLessonId: result.data.lastLessonId } : null,
    contentVersion: XLA_CONTENT_VERSION,
    legacyArchive: [...(payload.legacyArchive ?? []), ...result.archive],
  };
}

export async function applyBackupImport(
  rawPayload: BackupPayloadV1,
  mode: 'replace' | 'merge',
  database: LearnAIWithTungDB = db,
): Promise<void> {
  const payload = upgradeBackupPayload(rawPayload);
  await database.transaction(
    'rw',
    [
      database.lessonProgress,
      database.notes,
      database.bookmarks,
      database.quizAttempts,
      database.studySessions,
      database.preferences,
      database.legacyArchive,
    ],
    async () => {
      // Archive records are only ever added, in either mode: the first copy of a key is kept.
      for (const a of payload.legacyArchive ?? []) {
        if (!(await database.legacyArchive.get(a.key))) await database.legacyArchive.put(a as LegacyArchiveRecord);
      }
      if (mode === 'replace') {
        await database.lessonProgress.clear();
        await database.notes.clear();
        await database.bookmarks.clear();
        await database.quizAttempts.clear();
        await database.studySessions.clear();

        if (payload.lessonProgress.length) {
          await database.lessonProgress.bulkPut(payload.lessonProgress);
        }
        if (payload.notes.length) {
          await database.notes.bulkAdd(payload.notes.map(stripOptionalId));
        }
        if (payload.bookmarks.length) {
          await database.bookmarks.bulkAdd(payload.bookmarks.map(stripOptionalId));
        }
        if (payload.quizAttempts.length) {
          await database.quizAttempts.bulkAdd(payload.quizAttempts.map(stripOptionalId));
        }
        if (payload.studySessions.length) {
          await database.studySessions.bulkAdd(payload.studySessions.map(stripOptionalId));
        }
        if (payload.preferences) {
          await database.preferences.put({ ...payload.preferences, id: 'default' });
        }
      } else {
        for (const incoming of payload.lessonProgress) {
          const cur = await database.lessonProgress.get(incoming.lessonId);
          await database.lessonProgress.put(mergeProgressRecord(cur, incoming));
        }
        for (const n of payload.notes) {
          const existing = await database.notes
            .where('[lessonId+sectionId]')
            .equals([n.lessonId, n.sectionId])
            .first();
          if (!existing) {
            await database.notes.add(stripOptionalId(n));
          } else if (n.updatedAt > existing.updatedAt && existing.id !== undefined) {
            await database.notes.update(existing.id, { content: n.content, updatedAt: n.updatedAt });
          }
        }
        for (const bm of payload.bookmarks) {
          const existing = await database.bookmarks
            .where('[lessonId+kind+targetId]')
            .equals([bm.lessonId, bm.kind, bm.targetId])
            .first();
          if (!existing) {
            await database.bookmarks.add(stripOptionalId(bm));
          }
        }
        const existingAttempts = await database.quizAttempts.toArray();
        const attemptKeys = new Set(
          existingAttempts.map((qa) => `${qa.lessonId}|${qa.submittedAt}|${qa.score}|${qa.total}`),
        );
        for (const qa of payload.quizAttempts) {
          const key = `${qa.lessonId}|${qa.submittedAt}|${qa.score}|${qa.total}`;
          if (!attemptKeys.has(key)) {
            attemptKeys.add(key);
            await database.quizAttempts.add(stripOptionalId(qa));
          }
        }
        for (const ss of payload.studySessions) {
          const existing = await database.studySessions
            .where('[lessonId+date]')
            .equals([ss.lessonId, ss.date])
            .first();
          if (!existing) {
            await database.studySessions.add(stripOptionalId(ss));
          } else if (ss.activeSeconds > existing.activeSeconds && existing.id !== undefined) {
            await database.studySessions.update(existing.id, { activeSeconds: ss.activeSeconds });
          }
        }
        if (payload.preferences) {
          const curPrefs = await database.preferences.get('default');
          if (!curPrefs) {
            await database.preferences.put({ ...payload.preferences, id: 'default' });
          }
        }
      }
    },
  );
}
