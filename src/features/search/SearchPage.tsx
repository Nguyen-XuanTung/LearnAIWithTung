import React, { useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Search } from 'lucide-react';
import {
  curriculum,
  loadCodeReadingLabs,
  loadDebuggingLabs,
  loadLibraries,
  loadProjects,
  loadSearchIndex,
} from '../../lib/contentLoader';
import { searchLessons, searchLibraries } from '../../lib/searchEngine';
import { stripVietnameseAccents } from '../../lib/text';
import type {
  CodeReadingLab,
  DebuggingLab,
  LibraryEntry,
  ProjectSpec,
  SearchIndexEntry,
} from '../../types/curriculum';

type SearchScope = 'all' | 'lessons' | 'libraries' | 'code-reading' | 'debugging' | 'projects';

export const SearchPage: React.FC = () => {
  const [params] = useSearchParams();
  const [query, setQuery] = useState(() => params.get('q') ?? '');
  const [scope, setScope] = useState<SearchScope>('all');
  const [entries, setEntries] = useState<SearchIndexEntry[]>([]);
  const [libraries, setLibraries] = useState<LibraryEntry[]>([]);
  const [readingLabs, setReadingLabs] = useState<CodeReadingLab[]>([]);
  const [debugLabs, setDebugLabs] = useState<DebuggingLab[]>([]);
  const [projects, setProjects] = useState<ProjectSpec[]>([]);

  useEffect(() => {
    void loadSearchIndex().then(setEntries);
    void loadLibraries().then(setLibraries);
    void loadCodeReadingLabs().then(setReadingLabs);
    void loadDebuggingLabs().then(setDebugLabs);
    void loadProjects().then(setProjects);
  }, []);

  const normQuery = useMemo(() => stripVietnameseAccents(query.trim()), [query]);

  const lessonMatches = useMemo(() => searchLessons(entries, query), [entries, query]);
  const libMatches = useMemo(
    () => (query.trim() ? searchLibraries(libraries, query).map((m) => m.entry) : []),
    [libraries, query],
  );
  const readingMatches = useMemo(() => {
    if (!normQuery) return [];
    const tokens = normQuery.split(/\s+/).filter(Boolean);
    return readingLabs.filter((lab) => {
      const hay = stripVietnameseAccents(
        `${lab.id} ${lab.title} ${lab.englishTitle} ${lab.scenario} ${lab.tags.join(' ')}`,
      );
      return tokens.every((t) => hay.includes(t));
    });
  }, [readingLabs, normQuery]);
  const debugMatches = useMemo(() => {
    if (!normQuery) return [];
    const tokens = normQuery.split(/\s+/).filter(Boolean);
    return debugLabs.filter((lab) => {
      const hay = stripVietnameseAccents(
        `${lab.id} ${lab.title} ${lab.errorType} ${lab.errorDescription} ${lab.tags.join(' ')}`,
      );
      return tokens.every((t) => hay.includes(t));
    });
  }, [debugLabs, normQuery]);
  const projectMatches = useMemo(() => {
    if (!normQuery) return [];
    const tokens = normQuery.split(/\s+/).filter(Boolean);
    return projects.filter((proj) => {
      const hay = stripVietnameseAccents(
        `${proj.id} ${proj.title} ${proj.englishTitle} ${proj.domain} ${proj.dataset} ${proj.tags.join(' ')}`,
      );
      return tokens.every((t) => hay.includes(t));
    });
  }, [projects, normQuery]);

  const totalCount =
    lessonMatches.length +
    libMatches.length +
    readingMatches.length +
    debugMatches.length +
    projectMatches.length;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold m-0">Tìm kiếm toàn nền tảng</h1>
        <p className="mt-1 text-sm text-[var(--text-secondary)]">
          Tìm đồng thời bài học, thư viện Python, lab đọc code, debugging lab và dự án thực hành (hỗ trợ không dấu).
        </p>
      </div>

      <div className="relative">
        <Search className="absolute left-3.5 top-3 h-4 w-4 text-[var(--text-muted)]" />
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Nhập từ khóa (vd: scikit-learn, hoi quy, leakage, PyTorch, SMOTE, churn...)"
          aria-label="Tìm kiếm toàn nền tảng"
          className="w-full rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] py-2.5 pl-10 pr-4 text-sm focus:outline-2 focus:outline-[var(--accent)]"
          autoFocus
        />
      </div>

      <div className="flex flex-wrap gap-1.5 text-xs">
        {(
          [
            { id: 'all', label: `Tất cả${query.trim() ? ` (${totalCount})` : ''}` },
            { id: 'lessons', label: `Bài học (${lessonMatches.length})` },
            { id: 'libraries', label: `Thư viện (${libMatches.length})` },
            { id: 'code-reading', label: `Đọc code (${readingMatches.length})` },
            { id: 'debugging', label: `Debug Lab (${debugMatches.length})` },
            { id: 'projects', label: `Dự án (${projectMatches.length})` },
          ] as const
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setScope(tab.id)}
            className={`rounded-lg px-3 py-1.5 font-medium ${
              scope === tab.id
                ? 'bg-[var(--accent)] text-[var(--on-accent)]'
                : 'border border-[var(--border-color)] bg-[var(--bg-surface)] text-[var(--text-secondary)]'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {query.trim() && (
        <div className="space-y-5">
          {(scope === 'all' || scope === 'lessons') && lessonMatches.length > 0 && (
            <section className="space-y-2.5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
                Bài học ({lessonMatches.length})
              </h2>
              {lessonMatches.map(({ entry, matchedSection }) => {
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
                    <h3 className="mt-1 text-base font-bold text-[var(--text-primary)] m-0">
                      {entry.title}
                    </h3>
                    <p className="mt-1 text-xs text-[var(--text-secondary)] m-0">{entry.excerpt}...</p>
                  </Link>
                );
              })}
            </section>
          )}

          {(scope === 'all' || scope === 'libraries') && libMatches.length > 0 && (
            <section className="space-y-2.5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
                Thư viện Python ({libMatches.length})
              </h2>
              {libMatches.map((lib) => (
                <Link
                  key={lib.id}
                  to={`/libraries?q=${encodeURIComponent(lib.name)}`}
                  className="block rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 hover:border-[var(--accent)]"
                >
                  <div className="flex items-center gap-2 text-xs text-[var(--accent)] font-mono">
                    <span>{lib.category}</span>
                    <span>/</span>
                    <span>{lib.commonApis.slice(0, 3).join(', ')}</span>
                  </div>
                  <h3 className="mt-1 text-base font-bold text-[var(--text-primary)] m-0">{lib.name}</h3>
                  <p className="mt-1 text-xs text-[var(--text-secondary)] m-0">{lib.purpose}</p>
                </Link>
              ))}
            </section>
          )}

          {(scope === 'all' || scope === 'code-reading') && readingMatches.length > 0 && (
            <section className="space-y-2.5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
                Lab Đọc Code ({readingMatches.length})
              </h2>
              {readingMatches.map((lab) => (
                <Link
                  key={lab.id}
                  to="/code-reading"
                  className="block rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 hover:border-[var(--accent)]"
                >
                  <span className="text-xs font-mono text-[var(--text-muted)]">{lab.id}</span>
                  <h3 className="mt-1 text-base font-bold text-[var(--text-primary)] m-0">{lab.title}</h3>
                  <p className="mt-1 text-xs text-[var(--text-secondary)] m-0">{lab.scenario}</p>
                </Link>
              ))}
            </section>
          )}

          {(scope === 'all' || scope === 'debugging') && debugMatches.length > 0 && (
            <section className="space-y-2.5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
                Debugging Lab ({debugMatches.length})
              </h2>
              {debugMatches.map((lab) => (
                <Link
                  key={lab.id}
                  to="/debugging"
                  className="block rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 hover:border-[var(--accent)]"
                >
                  <span className="text-xs font-mono text-[var(--warning)]">{lab.errorType}</span>
                  <h3 className="mt-1 text-base font-bold text-[var(--text-primary)] m-0">{lab.title}</h3>
                  <p className="mt-1 text-xs text-[var(--text-secondary)] m-0">{lab.errorDescription}</p>
                </Link>
              ))}
            </section>
          )}

          {(scope === 'all' || scope === 'projects') && projectMatches.length > 0 && (
            <section className="space-y-2.5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
                Dự án Thực hành ({projectMatches.length})
              </h2>
              {projectMatches.map((proj) => (
                <Link
                  key={proj.id}
                  to="/projects"
                  className="block rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 hover:border-[var(--accent)]"
                >
                  <span className="text-xs font-mono text-[var(--accent)]">{proj.domain}</span>
                  <h3 className="mt-1 text-base font-bold text-[var(--text-primary)] m-0">{proj.title}</h3>
                  <p className="mt-1 text-xs text-[var(--text-secondary)] m-0">{proj.problemStatement}</p>
                </Link>
              ))}
            </section>
          )}

          {totalCount === 0 && (
            <p className="text-sm text-[var(--text-muted)]">
              Không tìm thấy kết quả phù hợp cho từ khóa <strong>{query}</strong>.
            </p>
          )}
        </div>
      )}
    </div>
  );
};
