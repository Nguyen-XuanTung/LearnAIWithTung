import React, { Suspense, lazy } from 'react';

const PlaygroundSwitch = lazy(() => import('./PlaygroundSwitch'));

interface PlaygroundHostProps {
  playgroundId: string;
}

export const PlaygroundHost: React.FC<PlaygroundHostProps> = ({ playgroundId }) => {
  return (
    <section
      aria-label="Interactive Playground"
      className="my-8 min-w-0 overflow-x-auto rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="rounded bg-[var(--accent-soft)] px-2 py-0.5 text-xs font-semibold text-[var(--accent)]">
            Interactive TypeScript Simulation
          </span>
          <p className="text-xs text-[var(--text-muted)] mt-1 m-0">
            Mô phỏng trực quan nhẹ trong trình duyệt nhằm minh họa nguyên lý thuật toán (không thay thế huấn luyện trên Python).
          </p>
        </div>
      </div>
      <Suspense
        fallback={
          <div className="py-8 text-center text-sm text-[var(--text-muted)]">
            Đang tải công cụ tương tác...
          </div>
        }
      >
        <PlaygroundSwitch playgroundId={playgroundId} />
      </Suspense>
    </section>
  );
};
