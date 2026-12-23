import React, { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { useLiveQuery } from 'dexie-react-hooks';
import { Menu, Monitor, Moon, Search, Sun, X } from 'lucide-react';
import { db } from '../../storage/db';
import { progressRepo } from '../../storage/progressRepository';
import type { ThemePreference } from '../../types/progress';

interface AppShellProps {
  children: React.ReactNode;
}

const MORE_GROUPS: { title: string; links: { to: string; label: string }[] }[] = [
  {
    title: 'Của bạn',
    links: [
      { to: '/review', label: 'Ôn tập, ghi chú và bài đã lưu' },
      { to: '/backup', label: 'Sao lưu tiến độ' },
    ],
  },
  {
    title: 'Tra cứu',
    links: [
      { to: '/formulas', label: 'Công thức' },
      { to: '/glossary', label: 'Từ điển thuật ngữ' },
      { to: '/algorithms', label: 'Thuật toán' },
      { to: '/assessments', label: 'Kiểm tra tổng hợp' },
    ],
  },
  {
    title: 'Thực hành',
    links: [
      { to: '/playground', label: 'Phòng mô phỏng' },
      { to: '/lab', label: 'Phòng thí nghiệm ảnh' },
      { to: '/libraries', label: 'Thư viện Python' },
      { to: '/model-selector', label: 'Chọn mô hình' },
      { to: '/code-reading', label: 'Đọc code' },
      { to: '/debugging', label: 'Gỡ lỗi' },
      { to: '/projects', label: 'Dự án' },
    ],
  },
];

const THEME_LABEL: Record<ThemePreference, string> = { light: 'Sáng', dark: 'Tối', system: 'Theo máy' };

/** Pages that lay out their own width; everything else gets a comfortable column. */
const OWN_LAYOUT = /^\/($|lesson\/|course\/)/;

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  const [moreOpen, setMoreOpen] = useState(false);
  const moreRef = useRef<HTMLDivElement>(null);
  const location = useLocation();
  const prefs = useLiveQuery(() => db.preferences.get('default'), []);

  const theme: ThemePreference = prefs?.theme ?? 'system';
  const fontSizePx = prefs?.fontSizePx ?? 17;

  useEffect(() => {
    const root = document.documentElement;
    const apply = (mode: 'light' | 'dark') => root.classList.toggle('dark', mode === 'dark');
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
    setMoreOpen(false);
    // A new page starts at the top; the lesson reader handles its own resume note.
    window.scrollTo({ top: 0 });
  }, [location.pathname]);

  useEffect(() => {
    if (!moreOpen) return undefined;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMoreOpen(false);
    };
    const onDown = (e: PointerEvent) => {
      if (moreRef.current && !moreRef.current.contains(e.target as Node)) setMoreOpen(false);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('pointerdown', onDown);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('pointerdown', onDown);
    };
  }, [moreOpen]);

  const cycleTheme = () => {
    const order: ThemePreference[] = ['light', 'dark', 'system'];
    const next = order[(order.indexOf(theme) + 1) % order.length];
    void progressRepo.updatePreferences({ theme: next });
  };

  const adjustFontSize = (delta: number) => {
    const next = Math.max(14, Math.min(21, fontSizePx + delta));
    void progressRepo.updatePreferences({ fontSizePx: next });
  };

  const ownLayout = OWN_LAYOUT.test(location.pathname);
  const iconBtn =
    'inline-flex h-9 w-9 items-center justify-center rounded-full text-[var(--text-secondary)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-[var(--text-primary)]';

  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#noi-dung"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[60] focus:rounded-md focus:bg-[var(--bg-surface)] focus:px-3 focus:py-2"
      >
        Bỏ qua thanh điều hướng
      </a>
      <header className="sticky top-0 z-40 h-[var(--header-h)] border-b border-[var(--border-color)] bg-[color-mix(in_srgb,var(--bg-page)_88%,transparent)] backdrop-blur-md">
        <div className="mx-auto flex h-full max-w-[88rem] items-center gap-1 px-3 sm:px-6 xl:px-8">
          <Link to="/" className="mr-auto flex items-baseline gap-2 px-2 text-[var(--text-primary)]">
            <span className="whitespace-nowrap text-[1.02rem] font-bold tracking-[-0.01em]">Học AI cùng Tùng</span>
          </Link>

          <nav aria-label="Điều hướng chính" className="hidden items-center sm:flex">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                `rounded-full px-3.5 py-1.5 text-[0.88rem] font-medium transition-colors ${
                  isActive ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`
              }
            >
              Môn học
            </NavLink>
            <NavLink
              to="/playground"
              className={({ isActive }) =>
                `rounded-full px-3.5 py-1.5 text-[0.88rem] font-medium transition-colors ${
                  isActive ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`
              }
            >
              Mô phỏng
            </NavLink>
            <NavLink
              to="/review"
              className={({ isActive }) =>
                `rounded-full px-3.5 py-1.5 text-[0.88rem] font-medium transition-colors ${
                  isActive ? 'text-[var(--text-primary)]' : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`
              }
            >
              Ôn tập
            </NavLink>
          </nav>

          {/* A page may place its own control here (the lesson reader puts "Mục lục" on narrow screens),
              so nothing floats over the reading column. */}
          <div id="header-page-slot" className="contents" />
          <Link to="/search" className={iconBtn} aria-label="Tìm kiếm" title="Tìm kiếm">
            <Search className="h-[1.1rem] w-[1.1rem]" />
          </Link>
          <button
            type="button"
            onClick={cycleTheme}
            className={iconBtn}
            aria-label={`Giao diện: ${THEME_LABEL[theme]}. Bấm để đổi`}
            title={`Giao diện: ${THEME_LABEL[theme]}`}
          >
            {theme === 'dark' ? (
              <Moon className="h-[1.1rem] w-[1.1rem]" />
            ) : theme === 'light' ? (
              <Sun className="h-[1.1rem] w-[1.1rem]" />
            ) : (
              <Monitor className="h-[1.1rem] w-[1.1rem]" />
            )}
          </button>

          <div ref={moreRef} className="relative">
            <button
              type="button"
              onClick={() => setMoreOpen((v) => !v)}
              className={iconBtn}
              aria-expanded={moreOpen}
              aria-haspopup="menu"
              aria-label="Thêm"
              title="Thêm"
            >
              {moreOpen ? <X className="h-[1.1rem] w-[1.1rem]" /> : <Menu className="h-[1.1rem] w-[1.1rem]" />}
            </button>
            {moreOpen && (
              <div className="fixed inset-x-0 top-[var(--header-h)] max-h-[calc(100vh-var(--header-h))] overflow-y-auto border-b border-[var(--border-color)] bg-[var(--bg-surface)] px-5 pb-6 pt-4 shadow-[0_12px_32px_rgb(0_0_0/0.10)] sm:absolute sm:inset-x-auto sm:right-0 sm:top-[calc(100%+0.5rem)] sm:w-[19rem] sm:rounded-xl sm:border sm:px-2 sm:pb-2 sm:pt-2">
                <div className="mb-2 flex items-center justify-between rounded-lg px-3 py-2 sm:bg-[var(--bg-subtle)]">
                  <span className="text-[0.85rem] text-[var(--text-secondary)]">Cỡ chữ bài học</span>
                  <span className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => adjustFontSize(-1)}
                      disabled={fontSizePx <= 14}
                      aria-label="Giảm cỡ chữ"
                      className="h-8 w-8 rounded-full text-[0.8rem] font-semibold hover:bg-[var(--bg-surface)] disabled:opacity-40"
                    >
                      A
                    </button>
                    <span className="w-7 text-center text-[0.8rem] tabular-nums text-[var(--text-muted)]">{fontSizePx}</span>
                    <button
                      type="button"
                      onClick={() => adjustFontSize(1)}
                      disabled={fontSizePx >= 21}
                      aria-label="Tăng cỡ chữ"
                      className="h-8 w-8 rounded-full text-[1.05rem] font-semibold hover:bg-[var(--bg-surface)] disabled:opacity-40"
                    >
                      A
                    </button>
                  </span>
                </div>
                <nav aria-label="Các trang khác">
                  {MORE_GROUPS.map((g) => (
                    <div key={g.title} className="mt-3 first:mt-1">
                      <p className="m-0 px-3 pb-1 text-[0.7rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
                        {g.title}
                      </p>
                      <ul className="m-0 list-none p-0">
                        {g.links.map((l) => (
                          <li key={l.to}>
                            <NavLink
                              to={l.to}
                              className={({ isActive }) =>
                                `block rounded-lg px-3 py-2 text-[0.9rem] transition-colors ${
                                  isActive
                                    ? 'bg-[var(--accent-soft)] font-medium text-[var(--accent)]'
                                    : 'text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]'
                                }`
                              }
                            >
                              {l.label}
                            </NavLink>
                          </li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </nav>
              </div>
            )}
          </div>
        </div>
      </header>

      <main id="noi-dung" className="min-w-0 flex-1">
        {ownLayout ? children : <div className="mx-auto w-full max-w-[64rem] px-4 py-8 sm:px-6 sm:py-10">{children}</div>}
      </main>
    </div>
  );
};
