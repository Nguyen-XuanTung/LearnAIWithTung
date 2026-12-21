import React, { useMemo, useState } from 'react';
import { FULL_HARNESS, TASK, formatMillion, runHarness, type TraceEvent } from './math/agent';
import { SimFrame } from './ui';
import type { SimProps } from './registry';

const PHASES = ['Quan sát', 'Quyết định', 'Hành động', 'Kết quả'] as const;

const EventLine: React.FC<{ e: TraceEvent }> = ({ e }) => (
  <li className="text-[0.85rem]">
    <span className={e.ok === false ? 'text-[var(--danger)]' : 'text-[var(--text-primary)]'}>{e.title}</span>
    {e.detail && <span className="block whitespace-pre-wrap text-[0.78rem] text-[var(--text-muted)]">{e.detail}</span>}
  </li>
);

const AgentLoop: React.FC<SimProps> = () => {
  const run = useMemo(() => runHarness(FULL_HARNESS), []);
  const [turn, setTurn] = useState(1);
  const byStep = (s: number) => run.events.filter((e) => e.step === s);
  const current = byStep(turn);
  const decision = current.find((e) => e.actor === 'model');
  const results = current.filter((e) => e.actor !== 'model');
  const observed = byStep(turn - 1).filter((e) => e.actor !== 'model');
  const state = (current.at(-1) ?? decision)!.state;
  const totals = Object.entries(state.modelTotals);

  return (
    <SimFrame
      title="Vòng lặp của một agent, từng vòng"
      caption="Mô phỏng: nhiệm vụ mẫu của khóa Agent Harness, chạy với một harness đầy đủ. Hành động của mô hình là kịch bản viết sẵn, kể cả những lần nó làm sai."
    >
      <p className="m-0 rounded-lg bg-[var(--bg-subtle)] px-3 py-2 text-[0.85rem]">
        <span className="font-semibold">Mục tiêu: </span>
        {TASK}
      </p>

      <p className="m-0 mt-4 text-[0.78rem] font-semibold text-[var(--text-secondary)]" aria-label="Các pha của một vòng">
        {PHASES.join(' → ')} → quay lại quan sát
      </p>

      <div className="mt-3 grid gap-3 sm:grid-cols-3">
        <section className="rounded-lg border border-[var(--border-color)] p-3">
          <h4 className="m-0 mb-1.5 text-[0.75rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]">Quan sát</h4>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {observed.length ? observed.map((e, i) => <EventLine key={i} e={e} />) : <li className="text-[0.85rem]">Chỉ có nhiệm vụ.</li>}
          </ul>
        </section>
        <section className="rounded-lg border border-[var(--accent)] bg-[var(--accent-soft)] p-3">
          <h4 className="m-0 mb-1.5 text-[0.75rem] font-semibold uppercase tracking-wide text-[var(--accent)]">Quyết định, hành động</h4>
          {decision && (
            <>
              <p className="m-0 text-[0.85rem] text-[var(--text-secondary)]">{decision.detail}</p>
              <p className="m-0 mt-1 font-[family-name:var(--font-mono)] text-[0.8rem]">{decision.title}</p>
            </>
          )}
        </section>
        <section className="rounded-lg border border-[var(--border-color)] p-3">
          <h4 className="m-0 mb-1.5 text-[0.75rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]">Kết quả</h4>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {results.length ? results.map((e, i) => <EventLine key={i} e={e} />) : <li className="text-[0.85rem]">Không có.</li>}
          </ul>
        </section>
      </div>

      <div className="mt-3 rounded-lg bg-[var(--bg-subtle)] px-3 py-2 text-[0.8rem] text-[var(--text-secondary)]">
        <span className="font-semibold text-[var(--text-primary)]">Trạng thái sau vòng này: </span>
        đã đọc {state.filesRead.length} file
        {totals.length > 0 && ` (${totals.map(([b, v]) => `${b} ${formatMillion(v)}`).join(', ')})`}
        {Object.keys(state.writtenFiles).length > 0 && `; đã ghi ${Object.keys(state.writtenFiles).join(', ')}`}.
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button type="button" className="sim-btn" onClick={() => setTurn((t) => t - 1)} disabled={turn <= 1}>
          Vòng trước
        </button>
        <button type="button" className="sim-btn primary" onClick={() => setTurn((t) => t + 1)} disabled={turn >= run.steps}>
          Vòng tiếp
        </button>
        <span className="text-[0.8rem] text-[var(--text-muted)]">
          Vòng {turn}/{run.steps}
          {turn === run.steps && ' · vòng lặp dừng vì kiểm tra đã đạt'}
        </span>
      </div>
    </SimFrame>
  );
};

export default AgentLoop;
