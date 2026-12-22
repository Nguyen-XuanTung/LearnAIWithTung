import React, { useEffect, useRef, useState } from 'react';
import { Save } from 'lucide-react';
import { progressRepo } from '../../storage/progressRepository';
import { LEGACY_NOTE_PREFIX, legacyNoteSource } from '../../storage/legacyXla';
import type { NoteRecord } from '../../types/progress';

interface LessonNotesPanelProps {
  lessonId: string;
}

export const LessonNotesPanel: React.FC<LessonNotesPanelProps> = ({ lessonId }) => {
  const [text, setText] = useState('');
  const [savedLabel, setSavedLabel] = useState<string>('');
  const [legacyNotes, setLegacyNotes] = useState<NoteRecord[]>([]);
  const loadedLessonIdRef = useRef<string | null>(null);
  const dirtyRef = useRef(false);
  const textRef = useRef('');

  useEffect(() => {
    let active = true;
    loadedLessonIdRef.current = null;
    dirtyRef.current = false;
    textRef.current = '';
    setText('');
    setSavedLabel('');
    setLegacyNotes([]);

    progressRepo.getNotesForLesson(lessonId).then((notes) => {
      if (!active) return;
      setLegacyNotes(notes.filter((n) => n.sectionId.startsWith(LEGACY_NOTE_PREFIX)));
      const general = notes.find((n) => n.sectionId === 'general');
      const loaded = general?.content ?? '';
      loadedLessonIdRef.current = lessonId;
      textRef.current = loaded;
      setText(loaded);
      setSavedLabel(general ? `Đã lưu lúc ${new Date(general.updatedAt).toLocaleTimeString('vi-VN')}` : '');
    });
    return () => {
      active = false;
      if (dirtyRef.current && loadedLessonIdRef.current === lessonId) {
        dirtyRef.current = false;
        void progressRepo.saveNote(lessonId, 'general', textRef.current);
      }
    };
  }, [lessonId]);

  useEffect(() => {
    if (!dirtyRef.current || loadedLessonIdRef.current !== lessonId) return;
    const timer = window.setTimeout(() => {
      dirtyRef.current = false;
      void progressRepo.saveNote(lessonId, 'general', text).then(() => {
        if (text.trim()) {
          setSavedLabel(`Tự động lưu lúc ${new Date().toLocaleTimeString('vi-VN')}`);
        } else {
          setSavedLabel('');
        }
      });
    }, 450);
    return () => window.clearTimeout(timer);
  }, [lessonId, text]);

  return (
    <section id="notes-section" className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5">
      <div className="flex items-center justify-between gap-2 mb-2">
        <label htmlFor="lesson-note-textarea" className="text-base font-bold">
          Ghi chú cá nhân cho bài học này
        </label>
        <span className="inline-flex items-center gap-1 text-xs text-[var(--text-muted)]">
          <Save className="h-3.5 w-3.5" />
          {savedLabel || 'Tự động lưu vào trình duyệt'}
        </span>
      </div>
      {legacyNotes.map((n) => {
        const source = legacyNoteSource(n.sectionId);
        return (
          <div key={n.id} className="mb-4 rounded-lg bg-[var(--bg-subtle)] px-3.5 py-3 text-sm" data-testid="legacy-note">
            <p className="m-0 mb-1.5 text-xs font-semibold text-[var(--text-muted)]">
              Ghi chú bạn viết cho bài cũ «{source?.oldTitle ?? 'không rõ'}», trước khi khóa học được viết lại
            </p>
            <p className="m-0 whitespace-pre-wrap break-words">{n.content}</p>
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
              <button
                type="button"
                className="font-medium text-[var(--accent)] hover:underline"
                onClick={() => {
                  const next = textRef.current.trim() ? `${textRef.current}\n\n${n.content}` : n.content;
                  textRef.current = next;
                  dirtyRef.current = true;
                  setText(next);
                }}
              >
                Chép vào ghi chú bên dưới
              </button>
              <button
                type="button"
                className="text-[var(--text-muted)] hover:text-[var(--danger)]"
                onClick={() => {
                  if (n.id === undefined || !window.confirm('Xóa ghi chú cũ này khỏi bài? Một bản sao vẫn được giữ trong dữ liệu từ bản cũ của khóa và đi theo tệp sao lưu.')) return;
                  void progressRepo.deleteNote(n.id).then(() => setLegacyNotes((cur) => cur.filter((x) => x.id !== n.id)));
                }}
              >
                Xóa ghi chú cũ
              </button>
            </div>
          </div>
        );
      })}
      <textarea
        id="lesson-note-textarea"
        rows={4}
        value={text}
        onChange={(e) => {
          const next = e.target.value;
          textRef.current = next;
          dirtyRef.current = true;
          setText(next);
        }}
        placeholder="Ghi lại ý tưởng chính, công thức cần nhớ hoặc câu hỏi của bạn..."
        className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)] p-3 text-sm text-[var(--text-primary)] focus:outline-2 focus:outline-[var(--accent)]"
      />
    </section>
  );
};
