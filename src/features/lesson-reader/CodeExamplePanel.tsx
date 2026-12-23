import { fmt } from '../../sims/ui';
import React, { useEffect, useState } from 'react';
import { Check, Copy, Download, ExternalLink, FileCode2, Terminal } from 'lucide-react';
import { CodeBlock } from '../../components/code/CodeBlock';
import { assetPath, colabNotebookUrl } from '../../lib/contentLoader';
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
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setActiveTab(null);
  }, [lessonId, example?.id]);

  if (!example) {
    return (
      <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 text-sm text-[var(--text-muted)]">
        Chưa có dữ liệu code mẫu đã thực thi cho bài học này.
      </div>
    );
  }

  const tabs = [
    ...example.snippets.map((s) => ({
      key: s.key,
      label: s.title,
      code: s.code,
      startLine: s.startLine,
    })),
    { key: 'full', label: `Toàn bộ (${example.fileName})`, code: example.fullCode, startLine: 1 },
  ];

  const currentTab = (activeTab ? tabs.find((t) => t.key === activeTab) : undefined) ?? tabs[0];

  const pyDownloadUrl = assetPath(`downloads/examples/${courseId}/${lessonId}.py`);
  const nbDownloadUrl = assetPath(`downloads/notebooks/${courseId}/${lessonId}.ipynb`);
  const colabUrl = colabNotebookUrl(`notebooks/${courseId}/${lessonId}.ipynb`);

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
    <section
      id="verified-code-section"
      aria-label="Code mẫu Python"
      className="my-8 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] overflow-hidden"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <FileCode2 className="h-4 w-4 text-[var(--accent)]" />
          <span className="text-sm font-semibold">{example.fileName}</span>
          <span className="rounded bg-[var(--success-soft)] px-2 py-0.5 text-xs font-medium text-[var(--success)]">
            Đã chạy kiểm chứng ({fmt(example.elapsedSec, 2)} giây)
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
            {copied ? (
              <Check className="h-3.5 w-3.5 text-[var(--success)]" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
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
              <a
                href={colabUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded border border-[var(--accent)] bg-[var(--accent-soft)] px-2.5 py-1 font-medium text-[var(--accent)] hover:opacity-90"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Mở trên Colab
              </a>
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

      {tabs.length > 1 && (
        <div
          className="flex flex-wrap gap-1 border-b border-[var(--border-color)] bg-[var(--bg-surface)] px-3 py-2"
          role="tablist"
        >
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
                    ? 'bg-[var(--accent)] text-[var(--on-accent)]'
                    : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      )}

      <CodeBlock
        key={`${example.id}-${currentTab.key}`}
        code={currentTab.code}
        language="python"
        showLineNumbers={showLineNumbers}
        startLine={currentTab.startLine}
        collapseAfterLines={28}
        showCopyButton={false}
        className="rounded-none border-0"
      />

      <div className="border-t border-[var(--border-color)] bg-[var(--bg-subtle)] px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
            <Terminal className="h-3.5 w-3.5 text-[var(--success)]" />
            Kết quả thực thi Python đã kiểm chứng (Verified stdout)
          </span>
          <span className="text-[11px] font-mono text-[var(--text-muted)]">
            sha256: {example.sha256.slice(0, 10)}
          </span>
        </div>
        <pre className="rounded-md bg-[var(--bg-surface)] border border-[var(--border-color)] p-3 text-xs overflow-x-auto whitespace-pre text-[var(--text-primary)] m-0">
          {example.stdout}
        </pre>
      </div>
    </section>
  );
};
