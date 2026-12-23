import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { BookOpen, CheckCircle2, Database, Download, ExternalLink, FolderKanban, Search, Wrench } from 'lucide-react';
import { assetPath, colabNotebookUrl, curriculum, loadProjects } from '../../lib/contentLoader';
import { stripVietnameseAccents } from '../../lib/text';
import type { Difficulty, ProjectSpec } from '../../types/curriculum';

export const ProjectsPage: React.FC = () => {
  const [projects, setProjects] = useState<ProjectSpec[]>([]);
  const [loading, setLoading] = useState(true);
  const [query, setQuery] = useState('');
  const [domainFilter, setDomainFilter] = useState('all');
  const [difficulty, setDifficulty] = useState<'all' | Difficulty>('all');
  const [selectedId, setSelectedId] = useState('');

  useEffect(() => {
    loadProjects().then((data) => {
      setProjects(data);
      if (data.length > 0) setSelectedId(data[0].id);
      setLoading(false);
    });
  }, []);

  const domains = useMemo(() => Array.from(new Set(projects.map((p) => p.domain))), [projects]);

  const filtered = useMemo(() => {
    const q = stripVietnameseAccents(query.trim());
    return projects.filter((p) => {
      if (domainFilter !== 'all' && p.domain !== domainFilter) return false;
      if (difficulty !== 'all' && p.difficulty !== difficulty) return false;
      if (!q) return true;
      const blob = stripVietnameseAccents(
        `${p.id} ${p.title} ${p.englishTitle} ${p.domain} ${p.dataset} ${p.tags.join(' ')}`,
      );
      return blob.includes(q);
    });
  }, [projects, domainFilter, difficulty, query]);

  const activeProject = filtered.find((p) => p.id === selectedId) ?? filtered[0] ?? null;

  return (
    <div className="space-y-6">
      <header className="rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--accent)] mb-2">
          <FolderKanban className="h-4 w-4" />
          Applied AI Hub 5
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold m-0">
          Dự án Thực hành End-to-End ({projects.length || 15} Mini &amp; Capstone Projects)
        </h1>
        <p className="mt-2 text-sm text-[var(--text-secondary)] max-w-3xl">
          Mỗi dự án đi kèm bối cảnh thực tế, nguồn dataset mở, workflow từng bước, tiêu chí nghiệm thu,
          phân tích lỗi sai và cặp notebook Starter / Solution có thể mở thẳng trên Google Colab.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <div className="relative flex-1 min-w-56">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-muted)]" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm dự án (housing, churn, fraud, NLP, RAG, PyTorch, API...)"
              aria-label="Tìm kiếm dự án thực hành"
              className="w-full rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] py-2 pl-9 pr-3 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>

          <select
            value={domainFilter}
            onChange={(e) => setDomainFilter(e.target.value)}
            aria-label="Lọc theo lĩnh vực dự án"
            className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] px-3 py-2 text-xs"
          >
            <option value="all">Tất cả lĩnh vực</option>
            {domains.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>

          <select
            value={difficulty}
            onChange={(e) => setDifficulty(e.target.value as 'all' | Difficulty)}
            aria-label="Lọc theo cấp độ dự án"
            className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-page)] px-3 py-2 text-xs"
          >
            <option value="all">Mọi cấp độ</option>
            <option value="beginner">Beginner</option>
            <option value="intermediate">Intermediate</option>
            <option value="advanced">Advanced</option>
          </select>
        </div>
      </header>

      {loading ? (
        <div className="py-12 text-center text-sm text-[var(--text-muted)]">Đang tải danh sách dự án...</div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-6 text-center text-sm text-[var(--text-secondary)]">
          Không tìm thấy dự án phù hợp.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
          <div className="min-w-0 lg:col-span-4 space-y-2">
            {filtered.map((proj) => {
              const selected = activeProject?.id === proj.id;
              return (
                <button
                  key={proj.id}
                  type="button"
                  onClick={() => setSelectedId(proj.id)}
                  className={`w-full min-w-0 overflow-hidden rounded-xl border p-3.5 text-left transition ${
                    selected
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-color)] bg-[var(--bg-surface)] hover:border-[var(--accent)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-mono uppercase text-[var(--accent)] font-semibold">{proj.domain}</span>
                    <span className="rounded bg-[var(--bg-subtle)] px-1.5 py-0.5 capitalize text-[var(--text-secondary)]">
                      {proj.difficulty}
                    </span>
                  </div>
                  <p className="mt-1 font-semibold text-sm text-[var(--text-primary)] m-0">{proj.title}</p>
                  <p className="mt-0.5 text-[11px] font-mono text-[var(--text-muted)] m-0 truncate">
                    {proj.dataset}
                  </p>
                </button>
              );
            })}
          </div>

          {activeProject && (
            <section className="lg:col-span-8 min-w-0 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6 space-y-5">
              <div className="border-b border-[var(--border-color)] pb-4 space-y-2">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-mono uppercase text-[var(--text-muted)]">{activeProject.id}</span>
                  <span className="rounded bg-[var(--accent-soft)] px-2 py-0.5 font-medium text-[var(--accent)]">
                    {activeProject.domain}
                  </span>
                  <span className="rounded bg-[var(--bg-subtle)] px-2 py-0.5 capitalize text-[var(--text-secondary)]">
                    {activeProject.difficulty}
                  </span>
                </div>
                <h2 className="text-xl sm:text-2xl font-bold m-0">{activeProject.title}</h2>
                <p className="text-xs text-[var(--text-muted)] m-0">{activeProject.englishTitle}</p>

                <div className="pt-2 flex flex-wrap gap-2 text-xs">
                  <a
                    href={colabNotebookUrl(activeProject.starterNotebook)}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-1.5 font-semibold text-[var(--on-accent)] hover:opacity-90"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Mở Starter trên Colab
                  </a>
                  <a
                    href={colabNotebookUrl(activeProject.solutionNotebook)}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--accent)] bg-[var(--accent-soft)] px-3 py-1.5 font-semibold text-[var(--accent)] hover:opacity-90"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Mở Solution trên Colab
                  </a>
                  <a
                    href={assetPath(`downloads/${activeProject.starterNotebook.replace(/^\/+/, '')}`)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-3 py-1.5 font-medium hover:border-[var(--accent)]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Tải Starter (.ipynb)
                  </a>
                  <a
                    href={assetPath(`downloads/${activeProject.solutionNotebook.replace(/^\/+/, '')}`)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)] px-3 py-1.5 font-medium hover:border-[var(--accent)]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Tải Solution (.ipynb)
                  </a>
                </div>
              </div>

              <div className="grid gap-4 md:grid-cols-2 text-sm">
                <div className="space-y-1">
                  <p className="text-xs font-bold uppercase tracking-wide text-[var(--text-muted)] m-0">Bối cảnh</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeProject.context}</p>
                </div>
                <div className="space-y-1">
                  <p className="text-xs font-bold uppercase tracking-wide text-[var(--text-muted)] m-0">Đề bài kỹ thuật</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeProject.problemStatement}</p>
                </div>
              </div>

              <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/60 p-3.5 text-xs space-y-1">
                <p className="flex flex-wrap items-center gap-1.5 font-semibold text-[var(--text-primary)] m-0">
                  <Database className="h-3.5 w-3.5 text-[var(--accent)] shrink-0" />
                  <span>Dữ liệu sử dụng:</span>
                  <code className="break-all">{activeProject.dataset}</code>
                </p>
                <p className="text-[var(--text-secondary)] m-0">{activeProject.datasetSource}</p>
              </div>

              <div className="grid gap-4 md:grid-cols-2 text-xs">
                <div className="rounded-lg border border-[var(--border-color)] p-3.5 space-y-2">
                  <p className="inline-flex items-center gap-1.5 font-semibold text-[var(--text-primary)] m-0">
                    <Wrench className="h-3.5 w-3.5 text-[var(--accent)]" />
                    Quy trình thực hiện (Workflow)
                  </p>
                  <ol className="m-0 pl-4 space-y-1 text-[var(--text-secondary)]">
                    {activeProject.workflow.map((step, idx) => (
                      <li key={idx}>{step}</li>
                    ))}
                  </ol>
                </div>

                <div className="rounded-lg border border-[var(--border-color)] p-3.5 space-y-2">
                  <p className="inline-flex items-center gap-1.5 font-semibold text-[var(--success)] m-0">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Tiêu chí nghiệm thu (Success criteria)
                  </p>
                  <ul className="m-0 pl-4 space-y-1 text-[var(--text-secondary)]">
                    {activeProject.successCriteria.map((sc, idx) => (
                      <li key={idx}>{sc}</li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="space-y-3 text-xs">
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/40 p-3.5 space-y-1">
                  <p className="font-semibold text-[var(--text-primary)] m-0">Chiến lược thử nghiệm (Experiments)</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeProject.experimentGuide}</p>
                </div>
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/40 p-3.5 space-y-1">
                  <p className="font-semibold text-[var(--text-primary)] m-0">Tóm tắt lời giải chuẩn (Reference solution)</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeProject.referenceSummary}</p>
                </div>
                <div className="rounded-lg border border-[var(--border-color)] bg-[var(--warning-soft)]/40 p-3.5 space-y-1">
                  <p className="font-semibold text-[var(--text-primary)] m-0">Phân tích lỗi sai hay gặp (Error analysis)</p>
                  <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeProject.errorAnalysis}</p>
                </div>
              </div>

              {activeProject.improvements.length > 0 && (
                <div className="text-xs space-y-1">
                  <p className="font-semibold text-[var(--text-primary)] m-0">Hướng nâng cấp dự án tiếp theo:</p>
                  <ul className="m-0 pl-4 space-y-0.5 text-[var(--text-secondary)]">
                    {activeProject.improvements.map((imp, idx) => (
                      <li key={idx}>{imp}</li>
                    ))}
                  </ul>
                </div>
              )}

              {activeProject.relatedLessons.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-xs pt-1 border-t border-[var(--border-color)]">
                  <span className="inline-flex items-center gap-1 font-medium text-[var(--text-secondary)]">
                    <BookOpen className="h-3.5 w-3.5" />
                    Kiến thức nền tảng liên quan:
                  </span>
                  {activeProject.relatedLessons.map((lid) => {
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
            </section>
          )}
        </div>
      )}
    </div>
  );
};
