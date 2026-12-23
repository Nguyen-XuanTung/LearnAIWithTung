import React, { useState } from 'react';
import { Download, RotateCcw, ShieldAlert, Upload } from 'lucide-react';
import {
  applyBackupImport,
  exportBackupPayload,
  validateBackupJsonText,
  type ImportPreview,
} from '../../storage/backupService';
import { progressRepo } from '../../storage/progressRepository';

export const BackupPage: React.FC = () => {
  const [preview, setPreview] = useState<ImportPreview | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [confirmReset, setConfirmReset] = useState(false);

  const handleExport = async () => {
    const payload = await exportBackupPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `learnaiwithtung-backup-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setStatusMessage('Đã xuất tệp sao lưu JSON thành công.');
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const text = await file.text();
    const checked = validateBackupJsonText(text);
    setPreview(checked);
    setStatusMessage('');
  };

  const handleApplyImport = async (mode: 'merge' | 'replace') => {
    if (!preview?.valid || !preview.payload) return;
    await applyBackupImport(preview.payload, mode);
    setPreview(null);
    setStatusMessage(
      mode === 'merge'
        ? 'Đã gộp dữ liệu sao lưu vào tiến độ hiện tại.'
        : 'Đã khôi phục toàn bộ dữ liệu từ bản sao lưu.',
    );
  };

  const handleReset = async () => {
    await progressRepo.resetAllData();
    setConfirmReset(false);
    setStatusMessage('Đã xóa toàn bộ tiến độ, ghi chú và bookmark về trạng thái ban đầu.');
  };

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Sao lưu và khôi phục tiến độ</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Toàn bộ tiến độ, ghi chú và bookmark được lưu cục bộ trong IndexedDB theo trình duyệt và địa chỉ origin hiện tại (ví dụ <code>http://localhost:5700</code>). Không có máy chủ đồng bộ tự động giữa các thiết bị; bạn có thể xuất tệp JSON để chuyển sang máy khác.
        </p>
      </div>

      {statusMessage && (
        <div className="rounded-lg border border-[var(--success)] bg-[var(--success-soft)] p-3 text-sm text-[var(--success)]">
          {statusMessage}
        </div>
      )}

      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-3">
        <h2 className="text-base font-bold m-0">1. Xuất bản sao lưu JSON</h2>
        <p className="text-xs text-[var(--text-secondary)] m-0">
          Bao gồm trạng thái bài học, lịch sử quiz, bài tập đã làm, ghi chú, bookmark và tùy chọn giao diện.
        </p>
        <button
          type="button"
          onClick={handleExport}
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-semibold text-[var(--on-accent)] hover:opacity-90"
        >
          <Download className="h-4 w-4" />
          Tải tệp JSON sao lưu
        </button>
      </section>

      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-4">
        <h2 className="text-base font-bold m-0">2. Nhập bản sao lưu JSON</h2>
        <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-2 text-sm font-medium hover:border-[var(--accent)]">
          <Upload className="h-4 w-4" />
          Chọn tệp JSON từ máy
          <input type="file" accept=".json,application/json" onChange={handleFileChange} className="sr-only" />
        </label>

        {preview && !preview.valid && (
          <div role="alert" className="rounded-lg border border-[var(--danger)] bg-[var(--danger-soft)] p-3 text-sm text-[var(--danger)]">
            Từ chối nhập tệp: {preview.error} Dữ liệu hiện tại của bạn vẫn được giữ nguyên.
          </div>
        )}

        {preview && preview.valid && (
          <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] p-4 space-y-3 text-xs">
            <p className="font-bold text-sm m-0">Xem trước bản sao lưu hợp lệ</p>
            <ul className="m-0 pl-4 space-y-1">
              <li>Thời điểm xuất: {preview.exportedAt}</li>
              <li>Số bài học có tiến độ: {preview.progressCount} (Hoàn thành: {preview.completedCount})</li>
              <li>Ghi chú: {preview.notesCount} | Bookmark: {preview.bookmarksCount}</li>
              <li>Lần làm quiz: {preview.quizAttemptsCount}</li>
            </ul>
            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                onClick={() => void handleApplyImport('merge')}
                className="rounded-md bg-[var(--accent)] px-3 py-1.5 font-semibold text-[var(--on-accent)]"
              >
                Gộp vào tiến độ hiện tại
              </button>
              <button
                type="button"
                onClick={() => void handleApplyImport('replace')}
                className="rounded-md border border-[var(--warning)] bg-[var(--warning-soft)] px-3 py-1.5 font-semibold text-[var(--warning)]"
              >
                Thay thế toàn bộ dữ liệu cũ
              </button>
            </div>
          </div>
        )}
      </section>

      <section className="rounded-xl border border-[var(--danger)] bg-[var(--bg-surface)] p-5 space-y-3">
        <div className="flex items-center gap-2 text-[var(--danger)]">
          <ShieldAlert className="h-5 w-5" />
          <h2 className="text-base font-bold m-0">3. Đặt lại toàn bộ tiến độ</h2>
        </div>
        <p className="text-xs text-[var(--text-secondary)] m-0">
          Thao tác này sẽ xóa toàn bộ tiến độ, ghi chú và bookmark trong trình duyệt hiện tại.
        </p>
        {!confirmReset ? (
          <button
            type="button"
            onClick={() => setConfirmReset(true)}
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--danger)] px-4 py-2 text-xs font-semibold text-[var(--danger)]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Yêu cầu đặt lại dữ liệu
          </button>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleReset()}
              className="rounded-lg bg-[var(--danger)] px-4 py-2 text-xs font-semibold text-[var(--on-accent)]"
            >
              Xác nhận xóa toàn bộ
            </button>
            <button
              type="button"
              onClick={() => setConfirmReset(false)}
              className="rounded-lg border border-[var(--border-color)] px-4 py-2 text-xs"
            >
              Hủy
            </button>
          </div>
        )}
      </section>
    </div>
  );
};
