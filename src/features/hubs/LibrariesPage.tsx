import React, { useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { AlertTriangle, BookOpen, CheckCircle2, ExternalLink, Layers, Search, Sparkles } from 'lucide-react';
import { CodeBlock } from '../../components/code/CodeBlock';
import { curriculum, loadLibraries } from '../../lib/contentLoader';
import { searchLibraries } from '../../lib/searchEngine';
import type { LibraryEntry } from '../../types/curriculum';

const CATEGORY_LABELS: { id: 'all' | LibraryEntry['category']; label: string }[] = [
  { id: 'all', label: 'Tất cả' },
  { id: 'data', label: 'Dữ liệu (Data)' },
  { id: 'viz', label: 'Trực quan hóa' },
  { id: 'ml', label: 'Machine Learning' },
  { id: 'dl-cv', label: 'Deep Learning & CV' },
  { id: 'nlp-llm', label: 'NLP & LLM' },
  { id: 'mlops', label: 'MLOps & Serving' },
];

export const LibrariesPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialQuery = searchParams.get('q') ?? '';

  const [libraries, setLibraries] = useState<LibraryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState(initialQuery);
  const [category, setCategory] = useState<'all' | LibraryEntry['category']>('all');

  useEffect(() => {
    setQuery(searchParams.get('q') ?? '');
  }, [searchParams]);

  useEffect(() => {
    loadLibraries().then((data) => {
      setLibraries(data);
      setLoading(false);
    });
  }, []);

  const filtered = useMemo(() => {
    const byCategory =
      category === 'all' ? libraries : libraries.filter((lib) => lib.category === category);
    return searchLibraries(byCategory, query).map((m) => m.entry);
  }, [libraries, category, query]);

  const handleQueryChange = (value: string) => {
    setQuery(value);
    if (value.trim()) {
      setSearchParams({ q: value });
    } else {
      setSearchParams({});
    }
  };

  return (
    <div className="space-y-6">
      <header className="rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--accent)] mb-2">
          <Layers className="h-4 w-4" />
          Applied AI Hub 1
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold m-0">Từ điển Thư viện Python cho Applied AI</h1>
        <p className="mt-2 text-sm text-[var(--text-secondary)] max-w-3xl">
          Tra cứu nhanh công dụng, API cốt lõi, tham số quan trọng, input/output, lỗi thường gặp và đoạn code mẫu
          sẵn sàng chạy cho {libraries.length || 24} thư viện chuẩn từ xử lý bảng đến triển khai mô hình.
        </p>

        <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-muted)]" />
            <input
              type="search"
              value={query}
              onChange={(e) => handleQueryChange(e.target.value)}
              placeholder="Tìm thư viện, API hoặc bài toán (vd: pandas, Pipeline, lightgbm, fastapi...)"
              aria-label="Tìm kiếm thư viện Python"
              className="w-full rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] py-2 pl-9 pr-3 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-1.5">
          {CATEGORY_LABELS.map((cat) => (
            <button
              key={cat.id}
              type="button"
              onClick={() => setCategory(cat.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                category === cat.id
                  ? 'bg-[var(--accent)] text-[var(--on-accent)]'
                  : 'border border-[var(--border-color)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              {cat.label}
            </button>
          ))}
        </div>
      </header>

      {loading ? (
        <div className="py-12 text-center text-sm text-[var(--text-muted)]">Đang tải danh mục thư viện...</div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-6 text-center text-sm text-[var(--text-secondary)]">
          Không tìm thấy thư viện phù hợp với từ khóa <strong>{query}</strong>.
        </div>
      ) : (
        <div className="space-y-5">
          <p className="text-xs text-[var(--text-muted)] m-0">
            Hiển thị {filtered.length}/{libraries.length} thư viện
          </p>
          {filtered.map((lib) => (
            <article
              key={lib.id}
              id={`lib-${lib.id}`}
              className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-xl font-bold m-0">{lib.name}</h2>
                    <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5 text-[11px] font-mono uppercase text-[var(--text-secondary)]">
                      {lib.category}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium ${
                        lib.executableInCoreEnv
                          ? 'bg-[var(--success-soft)] text-[var(--success)]'
                          : 'bg-[var(--warning-soft)] text-[var(--warning)]'
                      }`}
                    >
                      {lib.executableInCoreEnv ? (
                        <CheckCircle2 className="h-3 w-3" />
                      ) : (
                        <Sparkles className="h-3 w-3" />
                      )}
                      {lib.executableInCoreEnv ? 'Có sẵn trong môi trường chuẩn' : 'Cài bổ sung khi cần'}
                    </span>
                  </div>
                  <p className="text-sm text-[var(--text-secondary)] m-0">{lib.purpose}</p>
                </div>

                <a
                  href={lib.docsUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:border-[var(--accent)] shrink-0"
                >
                  Tài liệu chính thức
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>

              <div className="grid gap-3 md:grid-cols-2 text-xs">
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/60 p-3 space-y-1">
                  <p className="font-semibold text-[var(--success)] m-0">Khi nào nên dùng</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{lib.whenToUse}</p>
                </div>
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/60 p-3 space-y-1">
                  <p className="font-semibold text-[var(--warning)] m-0">Khi nào không nên dùng</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{lib.whenNotToUse}</p>
                </div>
              </div>

              <div className="grid gap-3 md:grid-cols-2 text-xs">
                <div className="space-y-2">
                  <div>
                    <p className="font-semibold text-[var(--text-primary)] m-0 mb-1">API thường dùng</p>
                    <div className="flex flex-wrap gap-1.5">
                      {lib.commonApis.map((api) => (
                        <code
                          key={api}
                          className="rounded bg-[var(--bg-subtle)] px-2 py-0.5 font-mono text-[11px] text-[var(--accent)]"
                        >
                          {api}
                        </code>
                      ))}
                    </div>
                  </div>
                  <div>
                    <p className="font-semibold text-[var(--text-primary)] m-0 mb-1">Input và Output</p>
                    <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{lib.ioDescription}</p>
                  </div>
                  {lib.keyParameters.length > 0 && (
                    <div>
                      <p className="font-semibold text-[var(--text-primary)] m-0 mb-1">Tham số quan trọng</p>
                      <ul className="m-0 pl-4 space-y-0.5 text-[var(--text-secondary)]">
                        {lib.keyParameters.map((p, idx) => (
                          <li key={idx}>{p}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  {lib.pitfalls.length > 0 && (
                    <div className="rounded-lg border border-[var(--border-color)] bg-[var(--warning-soft)]/40 p-3">
                      <p className="inline-flex items-center gap-1 font-semibold text-[var(--text-primary)] m-0 mb-1">
                        <AlertTriangle className="h-3.5 w-3.5 text-[var(--warning)]" />
                        Lỗi phổ biến cần tránh
                      </p>
                      <ul className="m-0 pl-4 space-y-0.5 text-[var(--text-secondary)]">
                        {lib.pitfalls.map((pit, idx) => (
                          <li key={idx}>{pit}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {lib.alternatives.length > 0 && (
                    <div>
                      <p className="font-semibold text-[var(--text-primary)] m-0 mb-1">Thư viện thay thế</p>
                      <p className="text-[var(--text-secondary)] m-0">{lib.alternatives.join('; ')}</p>
                    </div>
                  )}
                </div>
              </div>

              <CodeBlock
                code={lib.snippet}
                language="python"
                title={`Code mẫu: ${lib.name}`}
                collapseAfterLines={20}
              />

              {lib.relatedLessons.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-xs pt-1">
                  <span className="inline-flex items-center gap-1 font-medium text-[var(--text-secondary)]">
                    <BookOpen className="h-3.5 w-3.5" />
                    Bài học liên quan:
                  </span>
                  {lib.relatedLessons.map((lid) => {
                    const lessonMeta = curriculum.lessons.find((l) => l.id === lid);
                    return (
                      <Link
                        key={lid}
                        to={`/lesson/${lid}`}
                        className="rounded border border-[var(--border-color)] bg-[var(--bg-subtle)] px-2 py-0.5 hover:border-[var(--accent)] hover:text-[var(--accent)]"
                      >
                        {lessonMeta ? `${lid.toUpperCase()}: ${lessonMeta.title}` : lid}
                      </Link>
                    );
                  })}
                </div>
              )}
            </article>
          ))}
        </div>
      )}
    </div>
  );
};
