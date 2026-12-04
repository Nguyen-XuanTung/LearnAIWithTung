import React, { useEffect, useState } from 'react';
import { Check, Copy, Download, ExternalLink, FileCode2, Maximize2, Minimize2, Terminal } from 'lucide-react';
import { assetPath } from '../../lib/contentLoader';
import type { CourseId, VerifiedExamplePayload } from '../../types/curriculum';

interface CodeExamplePanelProps {
  lessonId: string;
  courseId: CourseId;
  example: VerifiedExamplePayload | null;
  hasNotebook: boolean;
  isBookmarked?: boolean;
  onToggleBookmark?: () => void;
}

export const CodeExamplePanel: React.FC<CodeExamplePanelProps> = ({
  lessonId,
  courseId,
  example,
  hasNotebook,
  isBookmarked,
  onToggleBookmark,
}) => {
  const [activeTab, setActiveTab] = useState<string | null>(null);
  const [showLineNumbers, setShowLineNumbers] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const [showColabModal, setShowColabModal] = useState(false);

  useEffect(() => {
    setActiveTab(null);
    setExpanded(false);
  }, [lessonId, example?.id]);

  if (!example) {
    return (
      <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 text-sm text-[var(--text-muted)]">
        Chưa có dữ liệu code mẫu đã thực thi cho bài học này.
      </div>
    );
  }

  const tabs = [
    ...example.snippets.map((s) => ({ key: s.key, label: s.title, code: s.code, startLine: s.startLine })),
    { key: 'full', label: `Toàn bộ (${example.fileName})`, code: example.fullCode, startLine: 1 },
  ];

  const currentTab = (activeTab ? tabs.find((t) => t.key === activeTab) : undefined) ?? tabs[0];
  const lines = currentTab.code.split('\n');
  const isLong = lines.length > 24;
  const displayedLines = !expanded && isLong ? lines.slice(0, 24) : lines;

  const pyDownloadUrl = assetPath(`downloads/examples/${courseId}/${lessonId}.py`);
  const nbDownloadUrl = assetPath(`downloads/notebooks/${courseId}/${lessonId}.ipynb`);
  const colabUrl = `https://colab.research.google.com/github/Nguyen-XuanTung/LearnAIWithTung/blob/main/notebooks/${courseId}/${lessonId}.ipynb`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(currentTab.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section aria-label="Code mẫu Python" className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <FileCode2 className="h-4 w-4 text-[var(--accent)]" />
          <span className="text-sm font-semibold">{example.fileName}</span>
          <span className="rounded bg-[var(--success-soft)] px-2 py-0.5 text-xs font-medium text-[var(--success)]">
            Đã chạy kiểm chứng ({example.elapsedSec}s)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => setShowLineNumbers((v) => !v)}
            className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 hover:bg-[var(--bg-subtle)]"
          >
            {showLineNumbers ? 'Ẩn số dòng' : 'Hiện số dòng'}
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 hover:bg-[var(--bg-subtle)]"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-[var(--success)]" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? 'Đã sao chép' : 'Sao chép'}
          </button>
          <a
            href={pyDownloadUrl}
            download={`${lessonId}.py`}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 hover:bg-[var(--bg-subtle)]"
          >
            <Download className="h-3.5 w-3.5" />
            Tải .py
          </a>
          {hasNotebook && (
            <>
              <a
                href={nbDownloadUrl}
                download={`${lessonId}.ipynb`}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 hover:bg-[var(--bg-subtle)]"
              >
                <Download className="h-3.5 w-3.5" />
                Tải .ipynb
              </a>
              <button
                type="button"
                onClick={() => setShowColabModal((v) => !v)}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 hover:bg-[var(--bg-subtle)]"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Colab / Local
              </button>
            </>
          )}
          {onToggleBookmark && (
            <button
              type="button"
              onClick={onToggleBookmark}
              className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1 hover:bg-[var(--bg-subtle)]"
            >
              {isBookmarked ? 'Bỏ lưu code' : 'Lưu code'}
            </button>
          )}
        </div>
      </div>

      {showColabModal && (
        <div className="border-b border-[var(--border-color)] bg-[var(--accent-soft)] px-4 py-3 text-xs space-y-1.5">
          <p className="font-semibold text-[var(--text-primary)]">Mở notebook thực hành</p>
          <p className="text-[var(--text-secondary)]">
            Trên máy cá nhân: tải file <code>{lessonId}.ipynb</code> và mở bằng Jupyter Lab hoặc VS Code trong môi trường <code>.venv</code>.
          </p>
          <p className="text-[var(--text-secondary)]">
            Nếu repository đã được push lên GitHub công khai, bạn có thể mở trực tiếp trên{' '}
            <a
              href={colabUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-[var(--accent)] underline"
            >
              Google Colab (mở tab mới)
            </a>
            .
          </p>
        </div>
      )}

      {tabs.length > 1 && (
        <div className="flex flex-wrap gap-1 border-b border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-2" role="tablist">
          {tabs.map((tab) => {
            const selected = currentTab.key === tab.key;
            return (
              <button
                key={tab.key}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => setActiveTab(tab.key)}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  selected
                    ? 'bg-[var(--accent)] text-white'
                    : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      )}

      <div className="max-w-full bg-[var(--bg-code)] text-slate-100 overflow-x-auto">
        <pre className="p-4 text-xs sm:text-sm leading-relaxed m-0">
          <code>
            {displayedLines.map((line, i) => (
              <div key={i} className="table-row">
                {showLineNumbers && (
                  <span className="table-cell select-none pr-4 text-right text-slate-500 w-10">
                    {currentTab.startLine + i}
                  </span>
                )}
                <span className="table-cell whitespace-pre">{line}</span>
              </div>
            ))}
          </code>
        </pre>
      </div>

      {isLong && (
        <div className="border-t border-slate-800 bg-[var(--bg-code)] px-4 py-2 text-right">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 text-xs text-sky-300 hover:text-sky-200"
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
            {expanded ? 'Thu gọn code' : `Xem toàn bộ ${lines.length} dòng`}
          </button>
        </div>
      )}

      <div className="border-t border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
            <Terminal className="h-3.5 w-3.5 text-[var(--success)]" />
            Kết quả thực thi Python đã kiểm chứng (Precomputed verified output)
          </span>
          <span className="text-[11px] font-mono text-[var(--text-muted)]">sha256: {example.sha256.slice(0, 10)}</span>
        </div>
        <pre className="rounded-md bg-[var(--bg-surface)] border border-[var(--border-color)] p-3 text-xs overflow-x-auto whitespace-pre text-[var(--text-primary)] m-0">
          {example.stdout}
        </pre>
      </div>
    </section>
  );
};
