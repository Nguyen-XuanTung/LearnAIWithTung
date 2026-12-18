import React, { useMemo, useState } from 'react';
import type { GrayImage } from './math/image';
import { applyTable, pointTable, type PointOp } from './math/xla';
import { GrayCanvas, Seg, SimFrame, Slider, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

type OpId = 'negative' | 'gamma' | 'stretch' | 'threshold' | 'slice';
type Input = 'orig' | 'dark' | 'low';

const OPS: { value: OpId; label: string }[] = [
  { value: 'negative', label: 'Âm tính' },
  { value: 'gamma', label: 'Luật số mũ' },
  { value: 'stretch', label: 'Tương phản' },
  { value: 'threshold', label: 'Tách ngưỡng' },
  { value: 'slice', label: 'Cắt lát' },
];

const INPUTS: { value: Input; label: string }[] = [
  { value: 'orig', label: 'Ảnh gốc' },
  { value: 'dark', label: 'Ảnh tối' },
  { value: 'low', label: 'Tương phản thấp' },
];

function pointMap(img: GrayImage, f: (v: number) => number): GrayImage {
  const data = new Float64Array(img.data.length);
  for (let i = 0; i < data.length; i++) data[i] = Math.floor(f(img.data[i]) + 0.5);
  return { width: img.width, height: img.height, data };
}

const Curve: React.FC<{ table: number[]; marks?: [number, number][] }> = ({ table, marks = [] }) => {
  const S = 160;
  const d = table.map((v, f) => `${f === 0 ? 'M' : 'L'}${((f / 255) * S).toFixed(1)} ${(S - (v / 255) * S).toFixed(1)}`).join('');
  return (
    <svg viewBox={`-18 -6 ${S + 26} ${S + 26}`} className="block w-full max-w-[13rem]" role="img" aria-label="Đường cong ánh xạ mức xám">
      <rect x="0" y="0" width={S} height={S} fill="none" stroke="var(--border-strong)" />
      <line x1="0" y1={S} x2={S} y2="0" stroke="var(--border-strong)" strokeDasharray="3 3" />
      <path d={d} fill="none" stroke="var(--data-1)" strokeWidth="2.2" vectorEffect="non-scaling-stroke" />
      {marks.map(([r, s], i) => (
        <circle key={i} cx={(r / 255) * S} cy={S - (s / 255) * S} r="4" fill="var(--data-1)" stroke="var(--bg-surface)" strokeWidth="2" />
      ))}
      <text x="0" y={S + 13} className="fill-[var(--text-secondary)] text-[9px]">0</text>
      <text x={S} y={S + 13} textAnchor="end" className="fill-[var(--text-secondary)] text-[9px]">255</text>
      <text x={S / 2} y={S + 13} textAnchor="middle" className="fill-[var(--text-secondary)] text-[9px]">mức vào f</text>
      <text x="-7" y={S / 2} textAnchor="middle" transform={`rotate(-90 -7 ${S / 2})`} className="fill-[var(--text-secondary)] text-[9px]">
        mức ra s
      </text>
    </svg>
  );
};

const PointTransform: React.FC<SimProps> = ({ params }) => {
  const camera = useGrayImage('images/xla/camera.png');
  const initialOp = (OPS.some((o) => o.value === params.op) ? params.op : 'gamma') as OpId;
  const [opId, setOpId] = useState<OpId>(initialOp);
  const [input, setInput] = useState<Input>(initialOp === 'gamma' ? 'dark' : initialOp === 'stretch' ? 'low' : 'orig');
  const [gamma, setGamma] = useState(0.4);
  const [r1, setR1] = useState(100);
  const [s1, setS1] = useState(30);
  const [r2, setR2] = useState(150);
  const [s2, setS2] = useState(220);
  const [t, setT] = useState(128);
  const [a, setA] = useState(100);
  const [b, setB] = useState(210);
  const [keep, setKeep] = useState<'keep' | 'zero'>('keep');

  const source = useMemo(() => {
    if (!camera) return null;
    if (input === 'dark') return pointMap(camera, (v) => v * 0.3);
    if (input === 'low') return pointMap(camera, (v) => 96 + v * 0.25);
    return camera;
  }, [camera, input]);

  const range = useMemo(() => {
    if (!source) return [0, 255] as const;
    let lo = 255;
    let hi = 0;
    for (const v of source.data) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    return [lo, hi] as const;
  }, [source]);

  const op: PointOp = useMemo(() => {
    switch (opId) {
      case 'negative':
        return { kind: 'negative' };
      case 'gamma':
        return { kind: 'gamma', gamma };
      case 'stretch':
        return { kind: 'stretch', r1, s1, r2: Math.max(r1, r2), s2: Math.max(s1, s2) };
      case 'threshold':
        return { kind: 'threshold', t };
      case 'slice':
        return { kind: 'slice', a, b: Math.max(a, b), keep: keep === 'keep' };
    }
  }, [opId, gamma, r1, s1, r2, s2, t, a, b, keep]);

  const table = useMemo(() => pointTable(op), [op]);
  const out = useMemo(() => (source ? applyTable(source, table) : null), [source, table]);
  const marks: [number, number][] = op.kind === 'stretch' ? [[op.r1, op.s1], [op.r2, op.s2]] : [];

  return (
    <SimFrame
      caption={
        <>
          Mỗi mức vào f được đổi thành mức ra s theo đường cong bên trái, kết quả làm tròn và giữ trong [0, 255]. Đường gạch là trường hợp không
          đổi gì. Ảnh vào hiện khoảng mức xám [{range[0]}, {range[1]}].
        </>
      }
    >
      <div className="sim-controls mb-3">
        <Seg label="Phép biến đổi" value={opId} options={OPS} onChange={setOpId} />
        <Seg label="Ảnh vào" value={input} options={INPUTS} onChange={setInput} />
      </div>
      <div className="sim-controls mb-4">
        {opId === 'gamma' && (
          <Slider label="Số mũ γ" value={gamma} min={0.2} max={3} step={0.1} onChange={setGamma} display={fmtShort(gamma)} />
        )}
        {opId === 'stretch' && (
          <>
            <Slider label="r1" value={r1} min={0} max={255} onChange={setR1} />
            <Slider label="s1" value={s1} min={0} max={255} onChange={setS1} />
            <Slider label="r2" value={r2} min={0} max={255} onChange={setR2} />
            <Slider label="s2" value={s2} min={0} max={255} onChange={setS2} />
            <button
              type="button"
              className="sim-btn"
              onClick={() => {
                setR1(range[0]);
                setS1(0);
                setR2(range[1]);
                setS2(255);
              }}
            >
              Trải hết [{range[0]}, {range[1]}]
            </button>
          </>
        )}
        {opId === 'threshold' && <Slider label="Ngưỡng T" value={t} min={0} max={255} onChange={setT} />}
        {opId === 'slice' && (
          <>
            <Slider label="A" value={a} min={0} max={255} onChange={setA} />
            <Slider label="B" value={b} min={0} max={255} onChange={setB} />
            <Seg
              label="Ngoài khoảng (A, B)"
              value={keep}
              options={[
                { value: 'keep', label: 'Giữ nguyên' },
                { value: 'zero', label: 'Về 0' },
              ]}
              onChange={setKeep}
            />
          </>
        )}
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-[auto_1fr_1fr] sm:gap-5">
        <div className="col-span-2 sm:col-span-1">
          <span className="sim-label">Đường cong s = T(f)</span>
          <Curve table={table} marks={marks} />
        </div>
        <div>
          <span className="sim-label">Ảnh vào</span>
          <GrayCanvas img={source} label="Ảnh vào" />
        </div>
        <div>
          <span className="sim-label">Ảnh ra</span>
          <GrayCanvas img={out} label="Ảnh sau biến đổi" />
        </div>
      </div>
    </SimFrame>
  );
};

export default PointTransform;
