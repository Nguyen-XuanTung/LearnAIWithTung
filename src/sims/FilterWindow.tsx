import React, { useState } from 'react';
import { reduceWindow, type OrderFilter } from './math/image';
import { SimFrame, Slider, fmtShort } from './ui';
import type { SimProps } from './registry';

const PRESETS: { id: string; label: string; values: number[] }[] = [
  { id: 'salt', label: 'Một hạt muối', values: [20, 22, 19, 21, 255, 20, 18, 23, 21] },
  { id: 'pepper', label: 'Hai hạt tiêu', values: [120, 118, 0, 121, 119, 122, 0, 120, 117] },
  { id: 'both', label: 'Cả muối lẫn tiêu', values: [50, 52, 255, 49, 51, 53, 0, 50, 48] },
  { id: 'edge', label: 'Sát đường biên', values: [20, 20, 200, 20, 20, 200, 20, 20, 200] },
];

const FILTERS: { kind: OrderFilter; label: string; group: 'mean' | 'rank' }[] = [
  { kind: 'arithmetic', label: 'Trung bình số học', group: 'mean' },
  { kind: 'geometric', label: 'Trung bình hình học', group: 'mean' },
  { kind: 'harmonic', label: 'Trung bình điều hòa', group: 'mean' },
  { kind: 'contraharmonic', label: 'Điều hòa nghịch', group: 'mean' },
  { kind: 'median', label: 'Trung vị', group: 'rank' },
  { kind: 'max', label: 'Cực đại', group: 'rank' },
  { kind: 'min', label: 'Cực tiểu', group: 'rank' },
  { kind: 'midpoint', label: 'Điểm giữa', group: 'rank' },
  { kind: 'alpha', label: 'Alpha thu gọn', group: 'rank' },
];

const FilterWindow: React.FC<SimProps> = () => {
  const [values, setValues] = useState<number[]>(PRESETS[0].values);
  const [q, setQ] = useState(1.5);
  const [d, setD] = useState(2);

  const sorted = [...values].sort((a, b) => a - b);
  const half = Math.floor(d / 2);
  const trimmedLow = half;
  const trimmedHigh = d - half;
  const median = sorted[4];

  const setAt = (i: number, raw: string) => {
    const v = Math.max(0, Math.min(255, Math.round(Number(raw) || 0)));
    setValues((prev) => prev.map((x, j) => (j === i ? v : x)));
  };

  return (
    <SimFrame caption="Mọi bộ lọc dùng chung chín giá trị bên trái. Thanh màu cho biết kết quả nằm đâu trên thang 0 đến 255, vạch mảnh là trung vị để so sánh.">
      <div className="mb-4 flex flex-wrap gap-2">
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className="sim-btn"
            aria-pressed={p.values.every((v, i) => v === values[i])}
            onClick={() => setValues(p.values)}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="grid gap-6 md:grid-cols-[auto_minmax(0,1fr)]">
        <div>
          <span className="sim-label">Cửa sổ 3 × 3 (sửa được)</span>
          <div className="grid w-[11.5rem] grid-cols-3 gap-1.5">
            {values.map((v, i) => (
              <input
                key={i}
                type="number"
                inputMode="numeric"
                min={0}
                max={255}
                value={v}
                aria-label={`Giá trị ô ${i + 1}`}
                onChange={(e) => setAt(i, e.target.value)}
                className="h-11 w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-surface)] text-center text-[0.95rem] sim-num"
              />
            ))}
          </div>
          <span className="sim-label mt-4">Sau khi xếp tăng dần</span>
          <div className="flex flex-wrap gap-1">
            {sorted.map((v, i) => {
              const cut = i < trimmedLow || i >= 9 - trimmedHigh;
              return (
                <span
                  key={i}
                  className={`inline-flex h-7 min-w-[2.1rem] items-center justify-center rounded px-1 text-[0.78rem] sim-num ${
                    i === 4 ? 'bg-[var(--accent-soft)] font-semibold text-[var(--accent)]' : 'bg-[var(--bg-subtle)]'
                  } ${cut ? 'line-through opacity-50' : ''}`}
                  title={i === 4 ? 'Trung vị' : cut ? 'Bị alpha thu gọn bỏ đi' : undefined}
                >
                  {v}
                </span>
              );
            })}
          </div>
          <p className="m-0 mt-1.5 text-[0.72rem] text-[var(--text-muted)]">Ô xanh là trung vị. Ô gạch ngang là phần alpha thu gọn bỏ đi.</p>
        </div>

        <div className="min-w-0">
          <div className="sim-controls mb-3">
            <Slider label="Bậc Q (điều hòa nghịch)" value={q} min={-3} max={3} step={0.5} onChange={setQ} display={fmtShort(q, 1)} />
            <Slider label="Bỏ đi d giá trị (alpha)" value={d} min={0} max={8} step={1} onChange={setD} />
          </div>
          <ul className="m-0 list-none space-y-1.5 p-0">
            {FILTERS.map((f) => {
              const out = reduceWindow(values, f.kind, { q, d });
              return (
                <li key={f.kind} className="grid grid-cols-[8.5rem_minmax(0,1fr)_3.6rem] items-center gap-2 text-[0.82rem]">
                  <span className="truncate text-[var(--text-secondary)]">{f.label}</span>
                  <span className="relative block h-2.5 rounded-full bg-[var(--bg-subtle)]" aria-hidden="true">
                    <span
                      className="absolute top-0 h-full rounded-full"
                      style={{
                        width: `${Math.max(1.5, (Math.min(255, Math.max(0, out)) / 255) * 100)}%`,
                        background: 'var(--data-1)',
                      }}
                    />
                    <span
                      className="absolute -top-1 h-[18px] w-[2px] bg-[var(--text-primary)] opacity-60"
                      style={{ left: `${(median / 255) * 100}%` }}
                    />
                  </span>
                  <span className="text-right font-semibold sim-num">{fmtShort(out, 2)}</span>
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </SimFrame>
  );
};

export default FilterWindow;
