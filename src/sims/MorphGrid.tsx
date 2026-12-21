import React, { useMemo, useState } from 'react';
import { STRUCTURES, countRegions, morph, thresholdBinary, type BinaryImage, type MorphOp } from './math/xla';
import { GrayCanvas, Seg, SimFrame, Slider, useGrayImage } from './ui';
import type { GrayImage } from './math/image';
import type { SimProps } from './registry';

type SeId = keyof typeof STRUCTURES;
type Mode = 'grid' | 'coins';

const OPS: { value: MorphOp; label: string }[] = [
  { value: 'erode', label: 'Xói mòn' },
  { value: 'dilate', label: 'Mở rộng' },
  { value: 'open', label: 'Opening' },
  { value: 'close', label: 'Closing' },
  { value: 'open-close', label: 'Opening rồi closing' },
];

const SES: { value: SeId; label: string }[] = [
  { value: 'square3', label: 'Vuông 3 × 3' },
  { value: 'cross3', label: 'Chữ thập B1' },
  { value: 'diamond5', label: 'Thoi 5 × 5 B2' },
];

const START = [
  '0000000000',
  '0111100000',
  '0111110000',
  '0111100110',
  '0111100000',
  '0000000000',
  '0011111100',
  '0011011100',
  '0011111100',
  '0000000000',
];

const N = 10;

const toGray = (b: BinaryImage): GrayImage => ({ width: b.width, height: b.height, data: Float64Array.from(b.data, (v) => v * 255) });

const SeView: React.FC<{ se: number[][] }> = ({ se }) => (
  <div className="inline-grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${se.length}, 0.9rem)` }} aria-hidden="true">
    {se.flat().map((v, i) => (
      <span
        key={i}
        className="h-[0.9rem] w-[0.9rem] rounded-[2px]"
        style={{
          background: v ? 'var(--text-primary)' : 'var(--bg-muted, transparent)',
          outline: i === (se.length * se.length - 1) / 2 ? '2px solid var(--accent)' : undefined,
          border: v ? undefined : '1px solid var(--border-strong)',
        }}
      />
    ))}
  </div>
);

const Cell: React.FC<{ on: boolean; removed?: boolean; added?: boolean; onClick?: () => void; label: string }> = ({
  on,
  removed,
  added,
  onClick,
  label,
}) => {
  const style: React.CSSProperties = {
    background: on ? 'var(--text-primary)' : 'var(--bg-surface)',
    border: '1px solid var(--border-strong)',
  };
  const inner = (
    <>
      {removed && <span className="absolute inset-[22%] rounded-[3px] border-2" style={{ borderColor: 'var(--data-2)' }} />}
      {added && <span className="absolute inset-[30%] rounded-full" style={{ background: 'var(--data-1)' }} />}
    </>
  );
  return onClick ? (
    <button type="button" aria-label={label} aria-pressed={on} onClick={onClick} className="relative aspect-square" style={style}>
      {inner}
    </button>
  ) : (
    <span className="relative block aspect-square" style={style}>
      {inner}
    </span>
  );
};

const MorphGrid: React.FC<SimProps> = ({ params }) => {
  const [mode, setMode] = useState<Mode>(params.mode === 'coins' ? 'coins' : 'grid');
  const [op, setOp] = useState<MorphOp>((OPS.some((o) => o.value === params.op) ? params.op : 'erode') as MorphOp);
  const [seId, setSeId] = useState<SeId>('square3');
  const [cells, setCells] = useState<number[]>(() => START.join('').split('').map(Number));
  const [t, setT] = useState(106);
  const coins = useGrayImage('images/xla/coins.png');
  const se = STRUCTURES[seId];

  const gridIn: BinaryImage = useMemo(() => ({ width: N, height: N, data: Uint8Array.from(cells) }), [cells]);
  const gridOut = useMemo(() => morph(gridIn, se, op), [gridIn, se, op]);

  const coinsIn = useMemo(() => (coins ? thresholdBinary(coins, t) : null), [coins, t]);
  const coinsOut = useMemo(() => (coinsIn ? morph(coinsIn, se, op) : null), [coinsIn, se, op]);
  const countIn = useMemo(() => (coinsIn ? countRegions(coinsIn) : null), [coinsIn]);
  const countOut = useMemo(() => (coinsOut ? countRegions(coinsOut) : null), [coinsOut]);

  const grid = (img: BinaryImage, base?: BinaryImage, editable = false) => (
    <div className="grid w-full max-w-[17rem] gap-0" style={{ gridTemplateColumns: `repeat(${N}, minmax(0, 1fr))` }}>
      {Array.from(img.data).map((v, i) => (
        <Cell
          key={i}
          on={v === 1}
          removed={base ? base.data[i] === 1 && v === 0 : false}
          added={base ? base.data[i] === 0 && v === 1 : false}
          label={`Hàng ${Math.floor(i / N)}, cột ${i % N}`}
          onClick={editable ? () => setCells((c) => c.map((x, j) => (j === i ? 1 - x : x))) : undefined}
        />
      ))}
    </div>
  );

  return (
    <SimFrame
      caption={
        mode === 'grid' ? (
          <>Ô đen là điểm thuộc vật (giá trị 1). Bấm vào ô ở lưới bên trái để thêm hoặc bỏ điểm. Ngoài mép lưới coi là 0.</>
        ) : (
          <>
            Ảnh đồng xu tách ngưỡng: điểm sáng hơn T thành trắng. Vùng đếm theo 4 hướng; lỗ là vùng đen không chạm mép ảnh.
          </>
        )
      }
    >
      <div className="sim-controls mb-3">
        <Seg
          label="Dữ liệu"
          value={mode}
          options={[
            { value: 'grid', label: 'Lưới tự vẽ' },
            { value: 'coins', label: 'Ảnh đồng xu' },
          ]}
          onChange={setMode}
        />
        <Seg label="Phép toán" value={op} options={OPS} onChange={setOp} />
      </div>
      <div className="sim-controls mb-4 items-end">
        <Seg label="Cấu tử" value={seId} options={SES} onChange={setSeId} />
        <SeView se={se} />
        {mode === 'coins' && <Slider label="Ngưỡng T" value={t} min={60} max={180} onChange={setT} />}
        {mode === 'grid' && (
          <button type="button" className="sim-btn" onClick={() => setCells(START.join('').split('').map(Number))}>
            Về hình ban đầu
          </button>
        )}
      </div>
      {mode === 'grid' ? (
        <>
          <div className="grid grid-cols-2 gap-4 sm:gap-8">
            <div>
              <span className="sim-label">Ảnh A</span>
              {grid(gridIn, undefined, true)}
            </div>
            <div>
              <span className="sim-label">Kết quả</span>
              {grid(gridOut, gridIn)}
            </div>
          </div>
          <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[0.8rem] text-[var(--text-secondary)]">
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <rect x="1" y="1" width="10" height="10" rx="2" fill="none" stroke="var(--data-2)" strokeWidth="2" />
              </svg>
              Điểm bị xóa
            </span>
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <circle cx="6" cy="6" r="5" fill="var(--data-1)" />
              </svg>
              Điểm được thêm
            </span>
            <span>
              Số điểm 1: {Array.from(gridIn.data).filter(Boolean).length} → {Array.from(gridOut.data).filter(Boolean).length}
            </span>
          </div>
        </>
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 sm:gap-5">
            <div>
              <span className="sim-label">Sau tách ngưỡng</span>
              <GrayCanvas img={coinsIn ? toGray(coinsIn) : null} label="Ảnh đồng xu sau tách ngưỡng" />
            </div>
            <div>
              <span className="sim-label">Kết quả</span>
              <GrayCanvas img={coinsOut ? toGray(coinsOut) : null} label="Ảnh đồng xu sau phép hình thái" />
            </div>
          </div>
          {countIn && countOut && (
            <p className="m-0 mt-3 text-[0.9rem]" aria-live="polite">
              Vùng trắng: <span className="sim-num">{countIn.objects}</span> → <span className="sim-num">{countOut.objects}</span>. Lỗ:{' '}
              <span className="sim-num">{countIn.holes}</span> → <span className="sim-num">{countOut.holes}</span>.
            </p>
          )}
        </>
      )}
    </SimFrame>
  );
};

export default MorphGrid;
