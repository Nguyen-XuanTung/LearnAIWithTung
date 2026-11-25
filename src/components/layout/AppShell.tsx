import React, { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import {
  Bookmark,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  DatabaseBackup,
  Eye,
  EyeOff,
  FileText,
  FlaskConical,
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
import type { ThemePreference } from '../../types/progress';

interface AppShellProps {
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [expandedCourses, setExpandedCourses] = useState<Record<string, boolean>>({
    foundations: true,
    'machine-learning': true,
    'deep-learning': false,
    'computer-vision': false,
    'natural-language-processing': false,
  });

  const location = useLocation();
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);
  const allProgress = useLiveQuery(() => db.lessonProgress.toArray(), []) ?? [];
  const bookmarks = useLiveQuery(() => db.bookmarks.toArray(), []) ?? [];

  const theme: ThemePreference = prefs?.theme ?? 'system';
  const focusMode = prefs?.focusMode ?? false;
  const fontSizePx = prefs?.fontSizePx ?? 17;

  // Apply theme and reader font size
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

  // Expand active lesson's course in sidebar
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

  const progressMap = new Map(allProgress.map((p) => [p.lessonId, p]));
  const bookmarkedLessonIds = new Set(bookmarks.filter((b) => b.kind === 'lesson').map((b) => b.lessonId));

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
      <div className="space-y-1">
        <p className="px-2 text-[11px] font-bold uppercase tracking-wider text-[var(--text-muted)] m-0">
          Lộ trình học
        </p>
        {curriculum.courses.map((course) => {
          const lessons = curriculum.lessons.filter((l) => l.course === course.id);
          const doneCount = lessons.filter(
            (l) => progressMap.get(l.id)?.completionState === 'COMPLETED',
          ).length;
          const isOpen = Boolean(expandedCourses[course.id]);

          return (
            <div key={course.id} className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)]">
              <button
                type="button"
                onClick={() => setExpandedCourses((c) => ({ ...c, [course.id]: !isOpen }))}
                aria-expanded={isOpen}
                className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left font-semibold hover:bg-[var(--bg-subtle)] rounded-lg"
              >
                <span className="flex items-center gap-1.5 min-w-0">
                  {isOpen ? <ChevronDown className="h-3.5 w-3.5 shrink-0" /> : <ChevronRight className="h-3.5 w-3.5 shrink-0" />}
                  <span className="truncate">{course.shortTitle}</span>
                </span>
                <span className="font-mono text-[11px] text-[var(--text-muted)] shrink-0">
                  {doneCount}/{course.mandatoryCount}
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
                              <CheckCircle2 className={`h-3.5 w-3.5 shrink-0 ${isActive ? 'text-white' : 'text-[var(--success)]'}`} />
                            ) : (
                              <Circle className="h-3 w-3 shrink-0 opacity-60" />
                            )}
                            <span className="truncate">{l.title}</span>
                          </span>
                          {isBm && <Bookmark className="h-3 w-3 shrink-0 opacity-80" />}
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

      <div className="rounded-lg border border-dashed border-[var(--border-color)] p-3 text-[11px] text-[var(--text-muted)]">
        <p className="font-semibold text-[var(--text-secondary)] m-0 mb-1">Sau phiên bản 1.0 (Dự kiến)</p>
        <ul className="m-0 pl-4 space-y-0.5">
          {curriculum.plannedRoadmap.map((r) => (
            <li key={r.id}>{r.title}</li>
          ))}
        </ul>
      </div>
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
              aria-label="Mở menu môn học"
              className="lg:hidden rounded-md border border-[var(--border-color)] p-1.5"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <Link to="/" className="font-extrabold text-sm sm:text-base tracking-tight text-[var(--text-primary)] truncate">
              Học AI cùng Tùng
            </Link>
          </div>

          <nav aria-label="Điều hướng chính" className="hidden md:flex items-center gap-1 text-xs font-medium">
            <NavLink to="/search" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]">
              <Search className="h-3.5 w-3.5" />
              Tìm kiếm
            </NavLink>
            <NavLink to="/algorithms" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]">
              <FlaskConical className="h-3.5 w-3.5" />
              Thuật toán
            </NavLink>
            <NavLink to="/formulas" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]">
              <Sigma className="h-3.5 w-3.5" />
              Công thức
            </NavLink>
            <NavLink to="/glossary" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]">
              <BookOpen className="h-3.5 w-3.5" />
              Từ điển
            </NavLink>
            <NavLink to="/review" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]">
              <FileText className="h-3.5 w-3.5" />
              Ôn tập & Ghi chú
            </NavLink>
            <NavLink to="/backup" className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 hover:bg-[var(--bg-subtle)]">
              <DatabaseBackup className="h-3.5 w-3.5" />
              Sao lưu
            </NavLink>
          </nav>

          <div className="flex items-center gap-1.5 text-xs">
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
      </header>

      {mobileMenuOpen && (
        <div className="lg:hidden border-b border-[var(--border-color)] bg-[var(--bg-page)] p-4 space-y-4">
          <div className="flex flex-wrap gap-2 text-xs font-medium">
            <Link to="/search" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Tìm kiếm</Link>
            <Link to="/algorithms" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Thuật toán</Link>
            <Link to="/formulas" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Công thức</Link>
            <Link to="/glossary" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Từ điển</Link>
            <Link to="/review" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Ôn tập</Link>
            <Link to="/backup" className="rounded border border-[var(--border-color)] bg-[var(--bg-surface)] px-2.5 py-1">Sao lưu</Link>
          </div>
          {sidebarContent}
        </div>
      )}

      <div className="mx-auto flex w-full max-w-[1440px] flex-1 gap-6 px-3 sm:px-5 py-6">
        {!focusMode && (
          <aside className="hidden lg:block w-72 shrink-0">
            <div className="sticky top-20 max-h-[calc(100vh-6rem)] overflow-y-auto pr-1">
              {sidebarContent}
            </div>
          </aside>
        )}

        <main className="min-w-0 flex-1">{children}</main>
      </div>
    </div>
  );
};
