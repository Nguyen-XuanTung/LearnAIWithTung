import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Search } from 'lucide-react';
import { curriculum, loadSearchIndex } from '../../lib/contentLoader';
import { searchLessons } from '../../lib/searchEngine';
import type { SearchIndexEntry } from '../../types/curriculum';

export const SearchPage: React.FC = () => {
  const [query, setQuery] = useState('');
  const [entries, setEntries] = useState<SearchIndexEntry[]>([]);

  useEffect(() => {
    void loadSearchIndex().then(setEntries);
  }, []);

  const matches = useMemo(() => searchLessons(entries, query), [entries, query]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Tìm kiếm toàn văn bài học</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Hỗ trợ tiếng Việt có dấu, không dấu (ví dụ: <code>hoi quy tuyen tinh</code>) và thuật ngữ tiếng Anh (ví dụ: <code>MSE</code>, <code>backpropagation</code>).
        </p>
      </div>

      <div className="relative">
        <Search className="absolute left-3.5 top-3 h-4 w-4 text-[var(--text-muted)]" />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Nhập từ khóa bài học, thuật toán hoặc công thức..."
          aria-label="Tìm kiếm bài học"
          className="w-full rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] py-2.5 pl-10 pr-4 text-sm focus:outline-2 focus:outline-[var(--accent)]"
          autoFocus
        />
      </div>

      {query.trim() && (
        <div className="space-y-3">
          <p className="text-xs text-[var(--text-muted)]">
            Tìm thấy {matches.length} kết quả phù hợp.
          </p>
          {matches.map(({ entry, matchedSection }) => {
            const course = curriculum.courses.find((c) => c.id === entry.course);
            return (
              <Link
                key={entry.id}
                to={`/lesson/${entry.id}`}
                className="block rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 hover:border-[var(--accent)]"
              >
                <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]">
                  <span>{course?.title}</span>
                  <span>/</span>
                  <span className="font-mono uppercase">{entry.id}</span>
                  {matchedSection && (
                    <span className="rounded bg-[var(--accent-soft)] px-2 py-0.5 text-[var(--accent)]">
                      Mục: {matchedSection}
                    </span>
                  )}
                </div>
                <h2 className="mt-1 text-base font-bold text-[var(--text-primary)] m-0">
                  {entry.title}
                </h2>
                <p className="mt-1 text-xs text-[var(--text-secondary)] m-0">
                  {entry.excerpt}...
                </p>
              </Link>
            );
          })}
        </div>
      )}
    </div>
  );
};
