import React, { useState } from 'react';
import { aliasFrequency } from './math/xla';
import { Seg, SimFrame, Slider, fmtShort } from './ui';
import type { SimProps } from './registry';

const W = 560;
const H = 180;
const X_MAX = 8;
const sx = (x: number) => (x / X_MAX) * W;
const sy = (y: number) => H / 2 - y * (H / 2 - 12);

function curve(f: number): string {
  let d = '';
  for (let i = 0; i <= 640; i++) {
    const x = (i / 640) * X_MAX;
    d += `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)} ${sy(Math.cos(2 * Math.PI * f * x)).toFixed(1)}`;
  }
  return d;
}

const Aliasing: React.FC<SimProps> = () => {
  const [f, setF] = useState(0.8);
  const [step, setStep] = useState<'1' | '0.5'>('1');
  const T = Number(step);
  const limit = 1 / (2 * T);
  const fa = aliasFrequency(f, T);
  const ok = f <= limit + 1e-9;
  const samples: number[] = [];
  for (let x = 0; x <= X_MAX + 1e-9; x += T) samples.push(x);

  return (
    <SimFrame
      caption={<>Trục ngang là vị trí, đơn vị là khoảng cách giữa hai điểm ảnh. Tần số đo bằng số chu kỳ trên một đơn vị.</>}
    >
      <div className="sim-controls mb-3">
        <Slider label="Tần số thật f" value={f} min={0.05} max={1.5} step={0.05} onChange={setF} display={fmtShort(f)} />
        <Seg
          label="Bước lấy mẫu T"
          value={step}
          options={[
            { value: '1', label: '1' },
            { value: '0.5', label: '0,5' },
          ]}
          onChange={setStep}
        />
      </div>
      <svg viewBox={`-4 0 ${W + 8} ${H}`} className="block w-full" role="img" aria-label="Sóng cos và các mẫu lấy được">
        <line x1="0" x2={W} y1={H / 2} y2={H / 2} stroke="var(--border)" />
        <path d={curve(f)} fill="none" stroke="var(--data-1)" strokeWidth="1.6" />
        {!ok && <path d={curve(fa)} fill="none" stroke="var(--data-2)" strokeWidth="2" strokeDasharray="6 4" />}
        {samples.map((x) => (
          <circle key={x} cx={sx(x)} cy={sy(Math.cos(2 * Math.PI * f * x))} r="4.5" fill="var(--data-1)" stroke="var(--bg-surface)" strokeWidth="2" />
        ))}
      </svg>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-[0.8rem] text-[var(--text-secondary)]">
        <span className="inline-flex items-center gap-1.5">
          <svg width="22" height="10" aria-hidden="true">
            <line x1="0" y1="5" x2="22" y2="5" stroke="var(--data-1)" strokeWidth="2" />
            <circle cx="11" cy="5" r="4" fill="var(--data-1)" />
          </svg>
          Sóng thật và các mẫu
        </span>
        <span className="inline-flex items-center gap-1.5">
          <svg width="22" height="10" aria-hidden="true">
            <line x1="0" y1="5" x2="22" y2="5" stroke="var(--data-2)" strokeWidth="2" strokeDasharray="5 3" />
          </svg>
          Sóng chậm nhất đi qua đúng các mẫu đó
        </span>
      </div>
      <p className="m-0 mt-3 text-[0.9rem]" aria-live="polite">
        Giới hạn Nyquist với T = {fmtShort(T)} là 1/(2T) = <span className="sim-num">{fmtShort(limit)}</span>.{' '}
        {ok ? (
          <>f = {fmtShort(f)} chưa vượt giới hạn, các mẫu đủ để dựng lại đúng sóng ban đầu.</>
        ) : (
          <>
            f = {fmtShort(f)} vượt giới hạn: các mẫu giống hệt mẫu của sóng tần số <span className="sim-num">{fmtShort(fa)}</span>. Nhìn mẫu, không
            ai phân biệt được hai sóng.
          </>
        )}
      </p>
    </SimFrame>
  );
};

export default Aliasing;
