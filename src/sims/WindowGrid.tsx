import React, { useEffect, useMemo, useState } from 'react';
import { applyWindow, flipKernel, fromMatrix, neighbourhood, pixelAt, type BorderMode } from './math/image';
import { Seg, SimFrame, fmtShort } from './ui';
import type { SimProps } from './registry';

/** BT 3.2, tr.85 of the textbook. */
const IMAGE = [
  [1, 2, 1, 2, 1, 1],
  [1, 3, 3, 2, 3, 1],
  [1, 5, 6, 5, 5, 1],
  [2, 5, 7, 7, 4, 2],
  [1, 3, 3, 2, 3, 1],
  [1, 2, 1, 1, 1, 2],
];
const N = 6;
const MAX_V = 7;

type KernelId = 'mean' | 'identity' | 'shift' | 'dx' | 'dy' | 'gauss';

const KERNELS: Record<KernelId, { label: string; k: number[][]; denom: number; signed: boolean }> = {
  mean: { label: 'Trung bình', k: [[1, 1, 1], [1, 1, 1], [1, 1, 1]], denom: 9, signed: false },
  gauss: { label: 'Trọng số 1-2-1', k: [[1, 2, 1], [2, 4, 2], [1, 2, 1]], denom: 16, signed: false },
  identity: { label: 'Đơn vị', k: [[0, 0, 0], [0, 1, 0], [0, 0, 0]], denom: 1, signed: false },
  shift: { label: 'Dịch chuyển', k: [[0, 0, 0], [0, 0, 1], [0, 0, 0]], denom: 1, signed: false },
  dx: { label: 'Đạo hàm ngang', k: [[0, 0, 0], [0, -1, 1], [0, 0, 0]], denom: 1, signed: true },
  dy: { label: 'Đạo hàm dọc', k: [[0, 0, 0], [0, -1, 0], [0, 1, 0]], denom: 1, signed: true },
};

const BORDERS: { value: BorderMode; label: string }[] = [
  { value: 'replicate', label: 'Sao chép' },
  { value: 'zero', label: 'Chèn 0' },
  { value: 'valid', label: 'Bỏ biên' },
];

function grayStyle(v: number): React.CSSProperties {
  const g = Math.round(46 + (Math.max(0, Math.min(MAX_V, v)) / MAX_V) * 209);
  return { backgroundColor: `rgb(${g},${g},${g})`, color: g > 150 ? '#1c1b19' : '#f5f4f0' };
}

function signedStyle(v: number): React.CSSProperties {
  const a = Math.min(1, Math.abs(v) / 6);
  if (Math.abs(v) < 1e-9) return {};
  const color = v > 0 ? 'var(--data-1)' : 'var(--data-2)';
  return { backgroundColor: `color-mix(in srgb, ${color} ${Math.round(18 + a * 50)}%, var(--chart-surface))` };
}

const cellBase =
  'flex aspect-square items-center justify-center rounded-[5px] text-[0.8rem] sim-num leading-none select-none';

const WindowGrid: React.FC<SimProps> = ({ params }) => {
  const initialKernel = (typeof params.kernel === 'string' && params.kernel in KERNELS ? params.kernel : 'mean') as KernelId;
  const initialBorder = (BORDERS.some((b) => b.value === params.border) ? params.border : 'replicate') as BorderMode;
  const [kernelId, setKernelId] = useState<KernelId>(initialKernel);
  const [border, setBorder] = useState<BorderMode>(initialBorder);
  const [mode, setMode] = useState<'corr' | 'conv'>(params.mode === 'conv' ? 'conv' : 'corr');
  const [sel, setSel] = useState({ r: 2, c: 2 });
  // While playing, the window slides row by row and only the cells already visited show a result.
  const [playing, setPlaying] = useState(false);
  const [visited, setVisited] = useState<number | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setVisited((v) => {
        const next = v === null ? 0 : v + 1;
        if (next >= N * N) {
          setPlaying(false);
          return null;
        }
        setSel({ r: Math.floor(next / N), c: next % N });
        return next;
      });
    }, 650);
    return () => window.clearInterval(id);
  }, [playing]);

  const step = () => {
    setPlaying(false);
    const cur = sel.r * N + sel.c;
    const next = (cur + 1) % (N * N);
    setSel({ r: Math.floor(next / N), c: next % N });
    setVisited((v) => (v === null ? null : Math.max(v, next)));
  };
  const pick = (r: number, c: number) => {
    setPlaying(false);
    setVisited(null);
    setSel({ r, c });
  };

  const img = useMemo(() => fromMatrix(IMAGE), []);
  const kernel = KERNELS[kernelId];
  const effective = mode === 'conv' ? flipKernel(kernel.k) : kernel.k;

  const sums = useMemo(() => applyWindow(img, kernel.k, border, mode === 'conv'), [img, kernel, border, mode]);
  const hood = neighbourhood(img, sel.r, sel.c, 3, border);
  const valid = hood.every((row) => row.every((v) => v !== null));

  const terms: { w: number; v: number }[] = [];
  let sum = 0;
  if (valid) {
    for (let s = 0; s < 3; s++)
      for (let t = 0; t < 3; t++) {
        const w = effective[s][t];
        const v = hood[s][t] as number;
        if (w !== 0) terms.push({ w, v });
        sum += w * v;
      }
  }
  const result = sum / kernel.denom;

  const ring = Array.from({ length: N + 2 }, (_, i) => i - 1);

  const inWindow = (r: number, c: number) => Math.abs(r - sel.r) <= 1 && Math.abs(c - sel.c) <= 1;

  const renderInput = () => (
    <div className="grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${N + 2}, minmax(0, 1fr))` }}>
      {ring.map((r) =>
        ring.map((c) => {
          const inside = r >= 0 && r < N && c >= 0 && c < N;
          const active = inWindow(r, c);
          const outline = active ? 'ring-2 ring-[var(--accent)] ring-offset-0 z-10' : '';
          if (!inside) {
            const v = pixelAt(img, r, c, border);
            const showValue = active || border !== 'valid';
            return (
              <div
                key={`${r}:${c}`}
                className={`${cellBase} border border-dashed border-[var(--border-strong)] text-[var(--text-muted)] ${outline}`}
                style={active && v !== null ? { ...grayStyle(v), opacity: 0.75 } : undefined}
                aria-hidden="true"
              >
                {showValue ? (v === null ? '' : v) : ''}
              </div>
            );
          }
          const v = IMAGE[r][c];
          const isSel = r === sel.r && c === sel.c;
          return (
            <button
              key={`${r}:${c}`}
              type="button"
              onClick={() => pick(r, c)}
              aria-label={`Hàng ${r + 1}, cột ${c + 1}, giá trị ${v}`}
              aria-pressed={isSel}
              className={`${cellBase} cursor-pointer font-semibold ${outline} ${isSel ? 'ring-[3px]' : ''}`}
              style={grayStyle(v)}
            >
              {v}
            </button>
          );
        }),
      )}
    </div>
  );

  const renderOutput = () => (
    <div className="grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${N}, minmax(0, 1fr))` }}>
      {IMAGE.map((row, r) =>
        row.map((_, c) => {
          const raw = sums.data[r * N + c];
          const isSel = r === sel.r && c === sel.c;
          const pending = visited !== null && r * N + c > visited;
          const empty = Number.isNaN(raw) || pending;
          const value = raw / kernel.denom;
          const style = empty ? {} : kernel.signed ? signedStyle(value) : grayStyle(value);
          return (
            <button
              key={`${r}:${c}`}
              type="button"
              onClick={() => pick(r, c)}
              aria-label={`Kết quả hàng ${r + 1}, cột ${c + 1}: ${empty ? 'chưa có' : fmtShort(value)}`}
              className={`${cellBase} cursor-pointer text-[0.72rem] ${
                empty ? 'border border-dashed border-[var(--border-strong)] text-[var(--text-muted)]' : ''
              } ${isSel ? 'ring-[3px] ring-[var(--accent)] z-10' : ''}`}
              style={style}
            >
              {empty ? (pending ? '' : '·') : fmtShort(value)}
            </button>
          );
        }),
      )}
    </div>
  );

  const kernelGrid = (k: number[][], label: string) => (
    <div>
      <span className="sim-label">{label}</span>
      <div className="flex items-center gap-1.5">
        {kernel.denom !== 1 && (
          <span className="sim-num text-[0.8rem] text-[var(--text-secondary)]">1/{kernel.denom} ×</span>
        )}
        <div className="grid w-[6.6rem] grid-cols-3 gap-[3px]">
          {k.flat().map((w, i) => (
            <div
              key={i}
              className={`${cellBase} border border-[var(--border-color)] ${w === 0 ? 'text-[var(--text-muted)]' : 'font-semibold'}`}
            >
              {w < 0 ? `−${-w}` : w}
            </div>
          ))}
        </div>
      </div>
    </div>
  );

  const windowGrid = (
    <div>
      <span className="sim-label">Vùng 3 × 3</span>
      <div className="grid w-[6.6rem] grid-cols-3 gap-[3px]">
        {hood.flat().map((v, i) => (
          <div
            key={i}
            className={`${cellBase} ${v === null ? 'border border-dashed border-[var(--border-strong)]' : ''}`}
            style={v === null ? undefined : grayStyle(v)}
          >
            {v ?? ''}
          </div>
        ))}
      </div>
    </div>
  );

  /** The nine products w * v, one per cell, so the learner sees every multiplication before the sum. */
  const productGrid = valid ? (
    <div>
      <span className="sim-label">Chín phép nhân</span>
      <div className="grid grid-cols-3 gap-[3px]">
        {effective.flat().map((w, i) => {
          const v = hood[Math.floor(i / 3)][i % 3] as number;
          return (
            <div
              key={i}
              className={`flex h-[2.15rem] min-w-[3.6rem] items-center justify-center rounded-[5px] border px-1 text-[0.72rem] sim-num leading-none ${
                w === 0 ? 'border-[var(--border-color)] text-[var(--text-muted)]' : 'border-[var(--accent)] font-semibold'
              }`}
            >
              {`${w < 0 ? `−${-w}` : w}·${v}`}
            </div>
          );
        })}
      </div>
    </div>
  ) : null;

  const expression = terms
    .map(({ w, v }, i) => {
      const mag = Math.abs(w);
      const body = `${mag === 1 ? '' : `${mag}·`}${v}`;
      if (i === 0) return w < 0 ? `−${body}` : body;
      return w < 0 ? ` − ${body}` : ` + ${body}`;
    })
    .join('');

  return (
    <SimFrame
      caption={
        <>
          Ma trận của bài tập 3.2, giáo trình tr.85. Viền nét đứt là phần nằm ngoài ảnh, giá trị của nó tùy cách xử lý biên. Bấm vào ô
          bất kỳ ở ảnh vào hoặc ảnh ra để xem phép tính.
        </>
      }
    >
      <div className="sim-controls mb-4">
        <Seg
          label="Cửa sổ"
          value={kernelId}
          options={(Object.keys(KERNELS) as KernelId[]).map((k) => ({ value: k, label: KERNELS[k].label }))}
          onChange={setKernelId}
        />
        <Seg label="Xử lý biên" value={border} options={BORDERS} onChange={setBorder} />
        <div>
          <span className="sim-label">Trượt cửa sổ</span>
          <div className="flex gap-1.5">
            <button
              type="button"
              className="sim-btn"
              onClick={() => {
                if (playing) {
                  setPlaying(false);
                  return;
                }
                setVisited(null);
                setSel({ r: 0, c: 0 });
                setVisited(0);
                setPlaying(true);
              }}
            >
              {playing ? 'Dừng' : 'Tự chạy từ đầu'}
            </button>
            <button type="button" className="sim-btn" onClick={step}>
              Bước tiếp
            </button>
          </div>
        </div>
        <Seg
          label="Phép tính"
          value={mode}
          options={[
            { value: 'corr', label: 'Tương quan' },
            { value: 'conv', label: 'Tích chập' },
          ]}
          onChange={setMode}
        />
      </div>

      <div className="grid gap-5 md:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] md:gap-7">
        <div>
          <span className="sim-label">Ảnh vào</span>
          <div className="max-w-[20rem]">{renderInput()}</div>
        </div>
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-end gap-3">
            {windowGrid}
            <span className="pb-9 text-[var(--text-muted)]">×</span>
            {kernelGrid(effective, mode === 'conv' ? 'Cửa sổ đã xoay 180°' : 'Cửa sổ')}
          </div>
          {productGrid}
          <div className="rounded-lg bg-[var(--bg-subtle)] px-3 py-2.5 text-[0.85rem]">
            <p className="m-0 font-semibold">
              Hàng {sel.r + 1}, cột {sel.c + 1}
            </p>
            {valid ? (
              <p className="m-0 mt-1 sim-num text-[var(--text-secondary)]">
                {kernel.denom !== 1 ? `(${expression || '0'}) / ${kernel.denom}` : expression || '0'}
                {' = '}
                {kernel.denom !== 1 ? `${sum} / ${kernel.denom} ≈ ` : ''}
                <strong className="text-[var(--text-primary)]">{fmtShort(result)}</strong>
              </p>
            ) : (
              <p className="m-0 mt-1 text-[var(--text-secondary)]">
                Cửa sổ thò ra ngoài ảnh. Với cách bỏ biên, điểm này không được tính.
              </p>
            )}
          </div>
          <div>
            <span className="sim-label">Ảnh ra</span>
            <div className="max-w-[16rem]">{renderOutput()}</div>
          </div>
        </div>
      </div>
    </SimFrame>
  );
};

export default WindowGrid;
