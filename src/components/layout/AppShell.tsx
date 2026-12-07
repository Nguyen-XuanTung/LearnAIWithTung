import React, { useEffect, useMemo, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  Bookmark,
  BookOpen,
  Bug,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  Code2,
  Compass,
  DatabaseBackup,
  Eye,
  EyeOff,
  FileText,
  FlaskConical,
  FolderKanban,
  Layers,
  Menu,
  Monitor,
  Moon,
  Search,
  Sigma,
  Sun,
  X,
} from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';
import type { CourseMeta } from '../../types/curriculum';
import type { ThemePreference } from '../../types/progress';

interface AppShellProps {
  children: React.ReactNode;
}

const navLinkClass = ({ isActive }: { isActive: boolean }) =>
  `inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 whitespace-nowrap transition ${
    isActive
      ? 'bg-[var(--accent-soft)] text-[var(--accent)] font-semibold'
      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]'
  }`;

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [expandedCourses, setExpandedCourses] = useState<Record<string, boolean>>({
    'python-practical': true,
    'data-science': true,
    'ml-fundamentals': true,
  });

  const location = useLocation();
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []);
  const bookmarks = useLiveQuery(() => db.bookmarks.toArray(), []);

  const theme: ThemePreference = prefs?.theme ?? 'system';
  const focusMode = prefs?.focusMode ?? false;
  const fontSizePx = prefs?.fontSizePx ?? 17;

  useEffect(() => {
    const root = document.documentElement;
    const apply = (mode: 'light' | 'dark') => {
      root.classList.toggle('dark', mode === 'dark');
    };
    if (theme === 'system') {
      const mql = window.matchMedia('(prefers-color-scheme: dark)');
      apply(mql.matches ? 'dark' : 'light');
      const onChange = (e: MediaQueryListEvent) => apply(e.matches ? 'dark' : 'light');
      mql.addEventListener('change', onChange);
      return () => mql.removeEventListener('change', onChange);
    }
    apply(theme);
    return undefined;
  }, [theme]);

  useEffect(() => {
    document.documentElement.style.setProperty('--reader-font-size', `${fontSizePx}px`);
  }, [fontSizePx]);

  useEffect(() => {
    const match = location.pathname.match(/^\/lesson\/([^/]+)/);
    if (match) {
      const lesson = curriculum.lessons.find((l) => l.id === match[1] || l.slug === match[1]);
      if (lesson) {
        setExpandedCourses((c) => ({ ...c, [lesson.course]: true }));
      }
    }
    setMobileMenuOpen(false);
  }, [location.pathname]);

  const progressMap = useMemo(
    () => new Map((allProgress ?? []).map((p) => [p.lessonId, p])),
    [allProgress],
  );
  const bookmarkedLessonIds = useMemo(
    () => new Set((bookmarks ?? []).filter((b) => b.kind === 'lesson').map((b) => b.lessonId)),
    [bookmarks],
  );

  const stageGroups = useMemo(() => {
    const map = new Map<number, { stage: number; stageTitle: string; courses: CourseMeta[] }>();
    const sorted = [...curriculum.courses].sort((a, b) => a.order - b.order);
    for (const c of sorted) {
      const existing = map.get(c.stage);
      if (existing) {
        existing.courses.push(c);
      } else {
        map.set(c.stage, { stage: c.stage, stageTitle: c.stageTitle, courses: [c] });
      }
    }
    return Array.from(map.values()).sort((a, b) => a.stage - b.stage);
  }, []);

  const cycleTheme = () => {
    const order: ThemePreference[] = ['light', 'dark', 'system'];
    const next = order[(order.indexOf(theme) + 1) % order.length];
    void progressRepo.updatePreferences({ theme: next });
  };

  const adjustFontSize = (delta: number) => {
    const next = Math.max(14, Math.min(21, fontSizePx + delta));
    void progressRepo.updatePreferences({ fontSizePx: next });
  };

  const sidebarContent = (
    <div className="space-y-4 text-xs">
      <p className="px-2 text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
        Lộ trình {curriculum.courses.length} module thực hành
      </p>

      {stageGroups.map((group) => (
        <div key={group.stage} className="space-y-1.5">
          <p className="px-2 pt-1 text-[11px] font-semibold text-[var(--accent)] m-0">
            {group.stageTitle}
          </p>
          {group.courses.map((course) => {
            const lessons = curriculum.lessons
              .filter((l) => l.course === course.id)
              .sort((a, b) => a.order - b.order);
            const mandatoryLessons = lessons.filter((l) => !l.isSupplementary);
            const doneMandatory = mandatoryLessons.filter(
              (l) => progressMap.get(l.id)?.completionState === 'COMPLETED',
            ).length;
            const isOpen = Boolean(expandedCourses[course.id]);

            return (
              <div
                key={course.id}
                className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)]"
              >
                <button
                  type="button"
                  onClick={() => setExpandedCourses((c) => ({ ...c, [course.id]: !isOpen }))}
                  aria-expanded={isOpen}
                  className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left font-semibold hover:bg-[var(--bg-subtle)] rounded-lg"
                >
                  <span className="flex items-center gap-1.5 min-w-0">
                    {isOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                    )}
                    <span className="truncate">{course.shortTitle}</span>
                  </span>
                  <span
                    title={`${doneMandatory} trên ${course.mandatoryCount} bài cốt lõi`}
                    className="font-mono text-[11px] text-[var(--text-muted)] shrink-0"
                  >
                    {doneMandatory}/{course.mandatoryCount}
                  </span>
                </button>

                {isOpen && (
                  <ul className="space-y-0.5 px-2 pb-2 m-0 list-none">
                    {lessons.map((l) => {
                      const st = progressMap.get(l.id)?.completionState;
                      const isActive = location.pathname === `/lesson/${l.id}`;
                      const isBm = bookmarkedLessonIds.has(l.id);

                      return (
                        <li key={l.id}>
                          <Link
                            to={`/lesson/${l.id}`}
                            className={`flex items-center justify-between gap-1.5 rounded-md px-2 py-1.5 transition ${
                              isActive
                                ? 'bg-[var(--accent)] text-white font-medium'
                                : 'text-[var(--text-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]'
                            }`}
                          >
                            <span className="flex items-center gap-1.5 min-w-0">
                              {st === 'COMPLETED' ? (
                                <CheckCircle2
                                  className={`h-3.5 w-3.5 shrink-0 ${isActive ? 'text-white' : 'text-[var(--success)]'}`}
                                />
                              ) : (
                                <Circle className="h-3 w-3 shrink-0 opacity-60" />
                              )}
                              <span className="truncate">{l.title}</span>
                            </span>
                            <span className="flex items-center gap-1 shrink-0">
                              {l.isSupplementary && (
                                <span
                                  className={`rounded px-1 py-0.5 text-[10px] font-medium ${
                                    isActive
                                      ? 'bg-white/20 text-white'
                                      : 'bg-[var(--warning-soft)] text-[var(--warning)]'
                                  }`}
                                >
                                  Tùy chọn
                                </span>
                              )}
                              {isBm && <Bookmark className="h-3 w-3 shrink-0 opacity-80" />}
                            </span>
                          </Link>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            );
          })}
        </div>
      ))}

      {curriculum.plannedRoadmap.length > 0 && (
        <div className="rounded-lg border border-dashed border-[var(--border-color)] p-3 text-[11px] text-[var(--text-muted)]">
          <p className="font-semibold text-[var(--text-secondary)] m-0 mb-1">Chủ đề mở rộng</p>
          <ul className="m-0 pl-4 space-y-0.5">
            {curriculum.plannedRoadmap.map((r) => (
              <li key={r.id}>{r.title}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-30 border-b border-[var(--border-color)] bg-[var(--bg-surface)]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-2 px-3 sm:px-5 h-14">
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label="Mở menu điều hướng"
              className="lg:hidden rounded-md border border-[var(--border-color)] p-1.5"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <Link
              to="/"
              className="font-extrabold text-sm sm:text-base tracking-tight text-[var(--text-primary)] truncate"
            >
              Học AI cùng Tùng
            </Link>
          </div>

          <nav aria-label="Hubs thực hành" className="hidden lg:flex items-center gap-0.5 text-xs font-medium">
            <NavLink to="/libraries" className={navLinkClass}>
              <Layers className="h-3.5 w-3.5" />
              Thư viện
            </NavLink>
            <NavLink to="/model-selector" className={navLinkClass}>
              <Compass className="h-3.5 w-3.5" />
              Chọn mô hình
            </NavLink>
            <NavLink to="/code-reading" className={navLinkClass}>
              <Code2 className="h-3.5 w-3.5" />
              Đọc code
            </NavLink>
            <NavLink to="/debugging" className={navLinkClass}>
              <Bug className="h-3.5 w-3.5" />
              Debug
            </NavLink>
            <NavLink to="/projects" className={navLinkClass}>
              <FolderKanban className="h-3.5 w-3.5" />
              Dự án
            </NavLink>
            <NavLink to="/search" className={navLinkClass}>
              <Search className="h-3.5 w-3.5" />
              Tìm kiếm
            </NavLink>
          </nav>

          <div className="flex items-center gap-1.5 text-xs shrink-0">
            <div className="hidden sm:flex items-center rounded-md border border-[var(--border-color)]">
              <button
                type="button"
                onClick={() => adjustFontSize(-1)}
                aria-label="Giảm cỡ chữ"
                className="px-2 py-1 hover:bg-[var(--bg-subtle)]"
              >
                A-
              </button>
              <button
                type="button"
                onClick={() => adjustFontSize(1)}
                aria-label="Tăng cỡ chữ"
                className="px-2 py-1 border-l border-[var(--border-color)] hover:bg-[var(--bg-subtle)]"
              >
                A+
              </button>
            </div>
            <button
              type="button"
              onClick={() => void progressRepo.updatePreferences({ focusMode: !focusMode })}
              title="Chế độ tập trung"
              className="hidden lg:inline-flex items-center gap-1 rounded-md border border-[var(--border-color)] px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]"
            >
              {focusMode ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              <span>{focusMode ? 'Hiện menu' : 'Tập trung'}</span>
            </button>
            <button
              type="button"
              onClick={cycleTheme}
              aria-label={`Đổi giao diện (hiện tại: ${theme})`}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--border-color)] px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]"
            >
              {theme === 'dark' ? (
                <Moon className="h-3.5 w-3.5" />
              ) : theme === 'light' ? (
                <Sun className="h-3.5 w-3.5" />
              ) : (
                <Monitor className="h-3.5 w-3.5" />
              )}
              <span className="hidden sm:inline capitalize">{theme}</span>
            </button>
          </div>
        </div>

        <nav
          aria-label="Tra cứu và ôn tập"
          className="hidden lg:block border-t border-[var(--border-color)]/70 bg-[var(--bg-subtle)]/40"
        >
          <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-2 px-5 py-1 text-[11px] font-medium">
            <div className="flex items-center gap-1">
              <NavLink to="/algorithms" className={navLinkClass}>
                <FlaskConical className="h-3 w-3" />
                Thuật toán
              </NavLink>
              <NavLink to="/formulas" className={navLinkClass}>
                <Sigma className="h-3 w-3" />
                Công thức
              </NavLink>
              <NavLink to="/glossary" className={navLinkClass}>
                <BookOpen className="h-3 w-3" />
                Từ điển
              </NavLink>
              <NavLink to="/assessments" className={navLinkClass}>
                <CheckCircle2 className="h-3 w-3" />
                Kiểm tra tổng hợp
              </NavLink>
            </div>
            <div className="flex items-center gap-1">
              <NavLink to="/review" className={navLinkClass}>
                <FileText className="h-3 w-3" />
                Ôn tập &amp; Ghi chú
              </NavLink>
              <NavLink to="/backup" className={navLinkClass}>
                <DatabaseBackup className="h-3 w-3" />
                Sao lưu
              </NavLink>
            </div>
          </div>
        </nav>
      </header>

      {mobileMenuOpen && (
        <div className="lg:hidden sticky top-14 z-20 max-h-[calc(100vh-3.5rem)] overflow-y-auto border-b border-[var(--border-color)] bg-[var(--bg-page)] p-4 space-y-4">
          <div className="flex flex-wrap gap-2 text-xs font-medium">
            <Link to="/libraries" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Thư viện</Link>
            <Link to="/model-selector" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Chọn mô hình</Link>
            <Link to="/code-reading" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Đọc code</Link>
            <Link to="/debugging" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Debug</Link>
            <Link to="/projects" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Dự án</Link>
            <Link to="/search" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Tìm kiếm</Link>
            <Link to="/algorithms" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Thuật toán</Link>
            <Link to="/formulas" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Công thức</Link>
            <Link to="/glossary" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Từ điển</Link>
            <Link to="/assessments" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Kiểm tra</Link>
            <Link to="/review" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Ôn tập</Link>
            <Link to="/backup" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Sao lưu</Link>
          </div>
          {sidebarContent}
        </div>
      )}

      <div className="mx-auto flex w-full max-w-[1440px] flex-1 gap-6 px-3 sm:px-5 py-6">
        {!focusMode && (
          <aside className="hidden lg:block w-72 shrink-0">
            <div className="sticky top-28 max-h-[calc(100vh-8rem)] overflow-y-auto pr-1">
              {sidebarContent}
            </div>
          </aside>
        )}

        <main className="min-w-0 flex-1">{children}</main>
      </div>
    </div>
  );
};
