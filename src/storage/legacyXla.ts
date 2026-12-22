import type { BookmarkRecord, LessonProgressRecord, NoteRecord } from '../types/progress';

/**
 * The first Xử lý ảnh course (until 12/2026) had 14 lessons, xla-01..xla-14. The rewritten course
 * has 52 lessons in book order; the 14 IDs were kept, but each now names one narrower lesson, and
 * xla-01 names a different one (the chapter 2 exercises). This table records, for every old lesson,
 * what the learner actually studied, judged from the old lesson's sections against the new lessons'
 * objectives (docs/audit/XLA_OVERHAUL.md, "Dữ liệu người học").
 */
export interface LegacyLesson {
  oldTitle: string;
  /** The lesson now at this ID teaches a topic that had its own section in the old lesson. */
  sameIdFits: boolean;
  /** Other new lessons whose main topic had its own section in the old lesson. */
  alsoCovers: string[];
}

export const LEGACY_XLA: Record<string, LegacyLesson> = {
  'xla-01': { oldTitle: 'Ảnh số, lấy mẫu và lượng tử hóa', sameIdFits: false, alsoCovers: ['xla-18', 'xla-19', 'xla-20'] },
  'xla-02': { oldTitle: 'Biến đổi điểm ảnh', sameIdFits: true, alsoCovers: ['xla-22'] },
  'xla-03': { oldTitle: 'Lược đồ xám và cân bằng lược đồ xám', sameIdFits: true, alsoCovers: ['xla-24'] },
  'xla-04': { oldTitle: 'Cửa sổ trượt', sameIdFits: true, alsoCovers: ['xla-21'] },
  'xla-05': { oldTitle: 'Hình thái học: xói mòn, giãn nở, mở và đóng', sameIdFits: true, alsoCovers: ['xla-23'] },
  'xla-06': { oldTitle: 'Biến đổi Fourier rời rạc', sameIdFits: true, alsoCovers: [] },
  'xla-07': { oldTitle: 'Lọc nhiễu và khôi phục ảnh', sameIdFits: true, alsoCovers: ['xla-27'] },
  'xla-08': { oldTitle: 'Lọc trong miền tần số', sameIdFits: true, alsoCovers: ['xla-28'] },
  'xla-09': { oldTitle: 'Ước lượng hàm suy giảm và lọc Wiener', sameIdFits: true, alsoCovers: [] },
  'xla-10': { oldTitle: 'Ảnh màu và các hệ màu', sameIdFits: true, alsoCovers: ['xla-33', 'xla-34', 'xla-35'] },
  'xla-11': { oldTitle: 'Tách cạnh', sameIdFits: true, alsoCovers: ['xla-39', 'xla-40', 'xla-41'] },
  'xla-12': { oldTitle: 'Phân vùng ảnh', sameIdFits: true, alsoCovers: [] },
  'xla-13': { oldTitle: 'Nén ảnh: entropy và mã không mất thông tin', sameIdFits: true, alsoCovers: ['xla-43', 'xla-45', 'xla-46'] },
  'xla-14': { oldTitle: 'Nén JPEG và biến đổi cosin rời rạc', sameIdFits: true, alsoCovers: [] },
};

/** Backups exported after the rewrite carry this; older backups hold data of the 14-lesson course. */
export const XLA_CONTENT_VERSION = 2;

/** Notes written for an old lesson are kept, read-only, under a section id with this prefix. */
export const LEGACY_NOTE_PREFIX = 'legacy-';

export interface LegacyArchiveRecord {
  /** kind:oldLessonId:identity, so archiving the same record twice keeps one copy. */
  key: string;
  oldLessonId: string;
  kind: 'progress' | 'note' | 'bookmark';
  record: LessonProgressRecord | NoteRecord | BookmarkRecord;
  archivedAt: string;
}

export interface LegacyData {
  lessonProgress: LessonProgressRecord[];
  notes: NoteRecord[];
  bookmarks: BookmarkRecord[];
  lastLessonId: string | null;
}

export function legacyNoteSection(oldLessonId: string, sectionId: string): string {
  return `${LEGACY_NOTE_PREFIX}${oldLessonId}-${sectionId}`;
}

/** The old lesson a legacy note came from, or null for an ordinary note. */
export function legacyNoteSource(sectionId: string): LegacyLesson & { oldLessonId: string } | null {
  if (!sectionId.startsWith(LEGACY_NOTE_PREFIX)) return null;
  const oldLessonId = sectionId.slice(LEGACY_NOTE_PREFIX.length, LEGACY_NOTE_PREFIX.length + 6);
  const entry = LEGACY_XLA[oldLessonId];
  return entry ? { ...entry, oldLessonId } : null;
}

const STATE_ORDER = { NOT_STARTED: 0, IN_PROGRESS: 1, COMPLETED: 2 } as const;

function archiveKey(kind: LegacyArchiveRecord['kind'], oldLessonId: string, identity: string): string {
  return `${kind}:${oldLessonId}:${identity}`;
}

/**
 * Moves data of the 14-lesson course onto the 52-lesson course. Pure: returns new arrays and the
 * archive records to add; nothing is deleted without an archive copy.
 *
 * - Completion stays at an old ID whose lesson still fits, and is copied to `alsoCovers`, marked with
 *   `migratedFrom`. Only completion is copied; reading position and quiz scores stay where they were.
 * - At xla-01, whose lesson changed, the old record is archived. Quiz statistics stay (the quiz set
 *   is the same); reading state and completion are reset.
 * - Notes of an old lesson whose topic was split or moved become read-only legacy notes on the lesson
 *   that now holds that topic. Their text is never edited.
 * - Bookmarks of xla-01 move to the first lesson that covers its topic.
 *
 * Running it again on its own output changes nothing: every step either checks the archive or only
 * raises a state that is already at its maximum.
 */
export function migrateLegacyXla(
  data: LegacyData,
  existingArchive: LegacyArchiveRecord[],
  now: string,
): { data: LegacyData; archive: LegacyArchiveRecord[] } {
  const archived = new Set(existingArchive.map((a) => a.key));
  const added: LegacyArchiveRecord[] = [];
  const archive = (kind: LegacyArchiveRecord['kind'], oldLessonId: string, identity: string, record: LegacyArchiveRecord['record']) => {
    const key = archiveKey(kind, oldLessonId, identity);
    if (archived.has(key)) return;
    archived.add(key);
    added.push({ key, oldLessonId, kind, record: { ...record }, archivedAt: now });
  };
  const wasArchived = (kind: LegacyArchiveRecord['kind'], oldLessonId: string, identity: string) =>
    archived.has(archiveKey(kind, oldLessonId, identity));

  const progress = new Map(data.lessonProgress.map((p) => [p.lessonId, { ...p }]));
  const notes = data.notes.map((n) => ({ ...n }));
  let bookmarks = data.bookmarks.map((b) => ({ ...b }));
  let lastLessonId = data.lastLessonId;

  for (const [oldId, entry] of Object.entries(LEGACY_XLA)) {
    const target = entry.alsoCovers[0] ?? oldId;

    // Progress. The original is the archived copy when the record at this ID was already reset.
    const archivedProgress = existingArchive.find((a) => a.key === archiveKey('progress', oldId, oldId))?.record as
      | LessonProgressRecord
      | undefined;
    const current = progress.get(oldId);
    let source: LessonProgressRecord | undefined = archivedProgress ?? current;
    if (!entry.sameIdFits && current && !archivedProgress && !wasArchived('progress', oldId, oldId)) {
      archive('progress', oldId, oldId, current);
      source = current;
      if (current.quizAttempts > 0) {
        const keepReview = current.reviewReason === 'quiz_missed';
        const { migratedFrom: _dropped, ...rest } = current;
        void _dropped;
        progress.set(oldId, {
          ...rest,
          completionState: 'NOT_STARTED',
          completedAt: null,
          readingPosition: 0,
          lastViewedSection: '',
          completedExercises: [],
          understanding: 'learning',
          needsReview: keepReview ? current.needsReview : false,
          reviewReason: keepReview ? current.reviewReason : null,
          nextReviewDate: keepReview ? current.nextReviewDate : null,
        });
      } else {
        progress.delete(oldId);
      }
    }

    if (source?.completionState === 'COMPLETED') {
      const targets = entry.sameIdFits ? [oldId, ...entry.alsoCovers] : entry.alsoCovers;
      for (const id of targets) {
        const t = progress.get(id);
        if (t && STATE_ORDER[t.completionState] >= STATE_ORDER.COMPLETED) {
          if (id === oldId && t.migratedFrom === undefined && t.completedAt === source.completedAt) {
            progress.set(id, { ...t, migratedFrom: oldId });
          }
          continue;
        }
        if (t) {
          progress.set(id, { ...t, completionState: 'COMPLETED', completedAt: source.completedAt ?? now, migratedFrom: oldId });
        } else {
          progress.set(id, {
            lessonId: id,
            courseId: source.courseId,
            firstOpenedAt: source.firstOpenedAt,
            lastOpenedAt: source.lastOpenedAt,
            completedAt: source.completedAt ?? now,
            readingPosition: 0,
            lastViewedSection: '',
            completionState: 'COMPLETED',
            quizAttempts: 0,
            bestQuizScore: null,
            lastQuizScore: null,
            completedExercises: [],
            understanding: source.understanding,
            needsReview: false,
            reviewReason: null,
            nextReviewDate: null,
            reviewIntervalDays: source.reviewIntervalDays,
            migratedFrom: oldId,
          });
        }
      }
    }

    // Notes. Same-topic lessons keep their notes as they are.
    const moveNotes = !entry.sameIdFits || entry.alsoCovers.length > 0;
    if (moveNotes) {
      for (const n of notes) {
        if (n.lessonId !== oldId || n.sectionId.startsWith(LEGACY_NOTE_PREFIX)) continue;
        if (wasArchived('note', oldId, n.sectionId)) continue;
        archive('note', oldId, n.sectionId, n);
        n.lessonId = entry.sameIdFits ? oldId : target;
        n.sectionId = legacyNoteSection(oldId, n.sectionId);
      }
    }

    // Bookmarks of a lesson that changed move to the lesson that now holds its first topic.
    if (!entry.sameIdFits) {
      const kept: BookmarkRecord[] = [];
      for (const b of bookmarks) {
        if (b.lessonId !== oldId || wasArchived('bookmark', oldId, `${b.kind}:${b.targetId}`)) {
          kept.push(b);
          continue;
        }
        archive('bookmark', oldId, `${b.kind}:${b.targetId}`, b);
        const targetId = b.kind === 'lesson' ? target : b.kind === 'code' ? `${target}-code` : b.targetId;
        const duplicate = bookmarks.some((o) => o.lessonId === target && o.kind === b.kind && o.targetId === targetId);
        if (!duplicate) kept.push({ ...b, lessonId: target, targetId });
      }
      bookmarks = kept;
      if (lastLessonId === oldId) lastLessonId = target;
    }
  }

  return {
    data: { lessonProgress: [...progress.values()], notes, bookmarks, lastLessonId },
    archive: added,
  };
}
