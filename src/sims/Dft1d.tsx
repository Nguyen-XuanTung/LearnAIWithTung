import React, { useMemo, useState } from 'react';
import { dft1d, idft1dReal } from './math/xla';
import { Seg, SimFrame, Slider, fmtShort } from './ui';
import type { SimProps } from './registry';

const M = 16;
type Preset = 'const' | 'one' | 'two' | 'step' | 'impulse';

const PRESETS: { value: Preset; label: string; f: (x: number) => number }[] = [
  { value: 'one', label: 'Một sóng', f: (x) => 3 + 2 * Math.cos((2 * Math.PI * 2 * x) / M) },
  { value: 'two', label: 'Hai sóng', f: (x) => 3 + 2 * Math.cos((2 * Math.PI * x) / M) + Math.cos((2 * Math.PI * 5 * x) / M) },
  { value: 'step', label: 'Bậc thang', f: (x) => (x < 8 ? 1 : 5) },
  { value: 'impulse', label: 'Xung', f: (x) => (x === 0 ? 8 : 0) },
  { value: 'const', label: 'Hằng số', f: () => 3 },
];

const W = 320;
const H = 120;

const Stems: React.FC<{
  values: number[];
  overlay?: number[];
  min: number;
  max: number;
  label: string;
  highlight?: (i: number) => boolean;
}> = ({ values, overlay, min, max, label, highlight }) => {
  const step = W / values.length;
  const sy = (v: number) => H - 14 - ((v - min) / (max - min || 1)) * (H - 24);
  const y0 = sy(Math.max(min, Math.min(max, 0)));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={label}>
      <line x1="0" x2={W} y1={y0} y2={y0} stroke="var(--border-strong)" />
      {values.map((v, i) => {
        const x = step * (i + 0.5);
        const dim = highlight && !highlight(i);
        return (
          <g key={i} opacity={dim ? 0.3 : 1}>
            <line x1={x} x2={x} y1={y0} y2={sy(v)} stroke="var(--data-1)" strokeWidth="2" />
            <circle cx={x} cy={sy(v)} r="4" fill="var(--data-1)" stroke="var(--bg-surface)" strokeWidth="1.5" />
            <text x={x} y={H - 2} textAnchor="middle" className="fill-[var(--text-secondary)] text-[8px]">
              {i}
            </text>
          </g>
        );
      })}
      {overlay?.map((v, i) => (
        <rect key={i} x={step * (i + 0.5) - 4} y={sy(v) - 4} width="8" height="8" rx="1.5" fill="var(--data-2)" stroke="var(--bg-surface)" strokeWidth="1.5" />
      ))}
    </svg>
  );
};

const Dft1d: React.FC<SimProps> = () => {
  const [preset, setPreset] = useState<Preset>('two');
  const [k, setK] = useState(8);
  const f = useMemo(() => Array.from({ length: M }, (_, x) => PRESETS.find((p) => p.value === preset)!.f(x)), [preset]);
  const { re, im } = useMemo(() => dft1d(f), [f]);
  const mag = re.map((r, i) => Math.hypot(r, im[i]));
  const freqOf = (u: number) => Math.min(u, M - u);
  const keep = mag.map((_, u) => freqOf(u) <= k);
  const recon = useMemo(() => idft1dReal(re, im, re.map((_, u) => Math.min(u, M - u) <= k)), [re, im, k]);
  const err = Math.sqrt(f.reduce((s, v, i) => s + (v - recon[i]) ** 2, 0) / M);
  const lo = Math.min(0, ...f, ...recon);
  const hi = Math.max(...f, ...recon);

  return (
    <SimFrame
      caption={
        <>
          Tín hiệu 16 mẫu, x = 0..15. Phổ biên độ |F(u)| vẽ cho u = 0..15; u và 16 − u là cùng một tần số (đối xứng liên hợp), nên chúng được giữ
          hay bỏ cùng nhau.
        </>
      }
    >
      <div className="sim-controls mb-4">
        <Seg label="Tín hiệu f(x)" value={preset} options={PRESETS.map(({ value, label }) => ({ value, label }))} onChange={setPreset} />
        <Slider label="Giữ các tần số từ 0 tới" value={k} min={0} max={8} onChange={setK} />
      </div>
      <div className="grid gap-4 sm:grid-cols-2 sm:gap-6">
        <div>
          <span className="sim-label">Tín hiệu và bản dựng lại</span>
          <Stems values={f} overlay={recon} min={lo} max={hi} label="Tín hiệu gốc và tín hiệu dựng lại" />
          <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[0.78rem] text-[var(--text-secondary)]">
            <span className="inline-flex items-center gap-1.5">
              <svg width="10" height="10" aria-hidden="true">
                <circle cx="5" cy="5" r="4.5" fill="var(--data-1)" />
              </svg>
              f(x) gốc
            </span>
            <span className="inline-flex items-center gap-1.5">
              <svg width="10" height="10" aria-hidden="true">
                <rect x="0.5" y="0.5" width="9" height="9" rx="2" fill="var(--data-2)" />
              </svg>
              Dựng lại từ các tần số đã giữ
            </span>
          </div>
        </div>
        <div>
          <span className="sim-label">Phổ biên độ |F(u)|</span>
          <Stems values={mag} min={0} max={Math.max(...mag)} label="Phổ biên độ" highlight={(u) => keep[u]} />
          <p className="m-0 mt-1 text-[0.78rem] text-[var(--text-secondary)]">Cột mờ là tần số bị bỏ.</p>
        </div>
      </div>
      <p className="m-0 mt-3 text-[0.9rem]" aria-live="polite">
        F(0) = <span className="sim-num">{fmtShort(re[0])}</span>, bằng tổng các mẫu, tức 16 lần giá trị trung bình{' '}
        <span className="sim-num">{fmtShort(re[0] / M)}</span>. Sai số RMSE của bản dựng lại: <span className="sim-num">{fmtShort(err, 3)}</span>.
      </p>
    </SimFrame>
  );
};

export default Dft1d;
