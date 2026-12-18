import React, { Component, Suspense, type ReactNode } from 'react';
import { SIM_REGISTRY, parseSimSpec } from './registry';

class SimErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return <div className="sim wide text-sm text-[var(--text-muted)]">Mô phỏng này gặp lỗi khi hiển thị. Hãy tải lại trang.</div>;
    }
    return this.props.children;
  }
}

const Placeholder = () => (
  <div className="sim wide flex min-h-48 items-center justify-center text-sm text-[var(--text-muted)]">Đang tải mô phỏng...</div>
);

export const SimBlock: React.FC<{ spec: string }> = ({ spec }) => {
  const { id, params } = parseSimSpec(spec);
  const Sim = SIM_REGISTRY[id];
  if (!Sim) {
    return <div className="sim wide text-sm text-[var(--text-muted)]">Chưa có mô phỏng "{id}".</div>;
  }
  return (
    <SimErrorBoundary>
      <Suspense fallback={<Placeholder />}>
        <Sim params={params} />
      </Suspense>
    </SimErrorBoundary>
  );
};
