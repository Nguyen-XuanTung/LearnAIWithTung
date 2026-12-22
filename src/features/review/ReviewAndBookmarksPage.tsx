import React from 'react';
import { Link } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { Bookmark, CheckCircle2, Flag, StickyNote } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';
import { legacyNoteSource } from '../../storage/legacyXla';

export const ReviewAndBookmarksPage: React.FC = () => {
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []) ?? [];
  const bookmarks = useLiveQuery(() => db.bookmarks.orderBy('createdAt').reverse().toArray(), []) ?? [];
  const notes = useLiveQuery(() => db.notes.orderBy('updatedAt').reverse().toArray(), []) ?? [];
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);

  const reviewLessons = allProgress.filter((p) => p.needsReview);
  const currentInterval = prefs?.reviewIntervalDays ?? 3;

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Ôn tập, Bookmark và Ghi chú</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Quản lý các bài cần xem lại, mục đã đánh dấu và ghi chú cá nhân lưu cục bộ tại trình duyệt.
        </p>
      </div>

      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Flag className="h-5 w-5 text-[var(--warning)]" />
            <h2 className="text-lg font-bold m-0">Danh sách cần ôn tập ({reviewLessons.length})</h2>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span>Khoảng ngày nhắc ôn cố định:</span>
            {[1, 3, 7, 14].map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => void progressRepo.updatePreferences({ reviewIntervalDays: d })}
                className={`rounded border px-2 py-0.5 ${
                  currentInterval === d
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
                    : 'border-[var(--border-color)]'
                }`}
              >
                {d} ngày
              </button>
            ))}
          </div>
        </div>

        {reviewLessons.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] m-0">
            Chưa có bài học nào trong danh sách cần ôn.
          </p>
        ) : (
          <div className="space-y-2">
            {reviewLessons.map((item) => {
              const l = curriculum.lessons.find((x) => x.id === item.lessonId);
              if (!l) return null;
              return (
                <div
                  key={item.lessonId}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-color)] p-3"
                >
                  <div>
                    <Link to={`/lesson/${l.id}`} className="font-semibold text-sm text-[var(--accent)] hover:underline">
                      {l.title}
                    </Link>
                    <p className="text-xs text-[var(--text-muted)] m-0">
                      Lý do: {item.reviewReason ?? 'needs_review'}
                      {item.nextReviewDate ? ` | Ngày ôn gợi ý: ${item.nextReviewDate}` : ''}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      void progressRepo.setUnderstandingAndReview(
                        l.id,
                        l.course,
                        'solid',
                        false,
                        null,
                      )
                    }
                    className="inline-flex items-center gap-1 rounded border border-[var(--success)] px-3 py-1 text-xs text-[var(--success)]"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Đã ôn xong
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </section>

      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-3">
        <div className="flex items-center gap-2">
          <Bookmark className="h-5 w-5 text-[var(--accent)]" />
          <h2 className="text-lg font-bold m-0">Đã đánh dấu ({bookmarks.length})</h2>
        </div>
        {bookmarks.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] m-0">Chưa có bookmark nào.</p>
        ) : (
          <ul className="space-y-2 m-0 p-0 list-none text-sm">
            {bookmarks.map((bm) => (
              <li key={bm.id} className="flex items-center justify-between gap-2 border-b border-[var(--border-color)] pb-2">
                <Link to={`/lesson/${bm.lessonId}`} className="text-[var(--accent)] hover:underline">
                  [{bm.kind}] {bm.kind === 'lesson' ? (curriculum.lessons.find((l) => l.id === bm.lessonId)?.title ?? bm.title) : bm.title}
                </Link>
                <button
                  type="button"
                  onClick={() => void progressRepo.toggleBookmark(bm.lessonId, bm.kind, bm.targetId, bm.title)}
                  className="text-xs text-[var(--text-muted)] hover:text-[var(--danger)]"
                >
                  Xóa
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-3">
        <div className="flex items-center gap-2">
          <StickyNote className="h-5 w-5 text-[var(--accent)]" />
          <h2 className="text-lg font-bold m-0">Tất cả ghi chú ({notes.length})</h2>
        </div>
        {notes.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] m-0">Chưa có ghi chú nào.</p>
        ) : (
          <div className="space-y-3">
            {notes.map((n) => {
              const l = curriculum.lessons.find((x) => x.id === n.lessonId);
              const legacy = legacyNoteSource(n.sectionId);
              return (
                <div key={n.id} className="rounded-lg border border-[var(--border-color)] p-3 text-xs">
                  <div className="flex items-center justify-between mb-1">
                    <Link to={`/lesson/${n.lessonId}`} className="font-semibold text-[var(--accent)]">
                      {l?.title ?? n.lessonId}
                    </Link>
                    <span className="text-[var(--text-muted)]">
                      {new Date(n.updatedAt).toLocaleString('vi-VN')}
                    </span>
                  </div>
                  {legacy && (
                    <p className="m-0 mb-1 text-[var(--text-muted)]" data-testid="legacy-note-source">
                      Ghi chú bạn viết cho bài cũ «{legacy.oldTitle}»
                    </p>
                  )}
                  <p className="whitespace-pre-wrap text-[var(--text-primary)] m-0">{n.content}</p>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
