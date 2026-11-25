import React, { useEffect, useState } from 'react';
import { Save } from 'lucide-react';
import { progressRepo } from '../../storage/progressRepository';

interface LessonNotesPanelProps {
  lessonId: string;
}

export const LessonNotesPanel: React.FC<LessonNotesPanelProps> = ({ lessonId }) => {
  const [text, setText] = useState('');
  const [savedLabel, setSavedLabel] = useState<string>('');

  useEffect(() => {
    let active = true;
    progressRepo.getNotesForLesson(lessonId).then((notes) => {
      if (!active) return;
      const general = notes.find((n) => n.sectionId === 'general');
      setText(general?.content ?? '');
      setSavedLabel(general ? `Đã lưu lúc ${new Date(general.updatedAt).toLocaleTimeString('vi-VN')}` : '');
    });
    return () => {
      active = false;
    };
  }, [lessonId]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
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
      <textarea
        id="lesson-note-textarea"
        rows={4}
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Ghi lại ý tưởng chính, công thức cần nhớ hoặc câu hỏi của bạn..."
        className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)] p-3 text-sm text-[var(--text-primary)] focus:outline-2 focus:outline-[var(--accent)]"
      />
    </section>
  );
};
