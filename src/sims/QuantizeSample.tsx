import React, { useMemo, useState } from 'react';
import { quantizeImage, quantizeValue, sampleImage } from './math/xla';
import { GrayCanvas, Seg, SimFrame, useGrayImage } from './ui';
import type { SimProps } from './registry';

const SIZES = ['256', '128', '64', '32', '16'] as const;
const LEVELS = ['256', '32', '16', '8', '4', '2'] as const;
type Size = (typeof SIZES)[number];
type Levels = (typeof LEVELS)[number];

/** Staircase of the linear quantizer (textbook Hình 2.24) for the chosen L. */
const Staircase: React.FC<{ levels: number }> = ({ levels }) => {
  const S = 120;
  let d = '';
  for (let x = 0; x <= 255; x++) {
    const y = quantizeValue(x, levels);
    d += `${x === 0 ? 'M' : 'L'}${(x / 255) * S} ${S - (y / 255) * S}`;
  }
  return (
    <svg viewBox={`-14 -6 ${S + 22} ${S + 22}`} className="block w-full max-w-[12rem]" role="img" aria-label={`Bậc thang lượng tử với ${levels} mức`}>
      <line x1="0" y1={S} x2={S} y2={S} stroke="var(--border-strong)" />
      <line x1="0" y1="0" x2="0" y2={S} stroke="var(--border-strong)" />
      <line x1="0" y1={S} x2={S} y2="0" stroke="var(--border-strong)" strokeDasharray="3 3" />
      <path d={d} fill="none" stroke="var(--data-1)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      <text x={S / 2} y={S + 14} textAnchor="middle" className="fill-[var(--text-secondary)] text-[9px]">
        giá trị vào x
      </text>
      <text x="-6" y={S / 2} textAnchor="middle" transform={`rotate(-90 -6 ${S / 2})`} className="fill-[var(--text-secondary)] text-[9px]">
        mức ra
      </text>
    </svg>
  );
};

const QuantizeSample: React.FC<SimProps> = ({ params }) => {
  const img = useGrayImage('images/xla/camera.png');
  const startSize = (SIZES as readonly unknown[]).includes(params.size) ? (params.size as Size) : '256';
  const startLevels = (LEVELS as readonly unknown[]).includes(params.levels) ? (params.levels as Levels) : '256';
  const [size, setSize] = useState<Size>(startSize);
  const [levels, setLevels] = useState<Levels>(startLevels);
  const n = Number(size);
  const L = Number(levels);

  const out = useMemo(() => {
    if (!img) return null;
    const sampled = sampleImage(img, 256 / n);
    return L === 256 ? sampled : quantizeImage(sampled, L);
  }, [img, n, L]);

  const bits = Math.log2(L);
  const bytes = (n * n * bits) / 8;

  return (
    <SimFrame
      caption={
        <>
          Lấy mẫu giữ lại một điểm trong mỗi khối rồi phóng to cho bằng ảnh gốc. Lượng tử hóa dùng bộ lượng tử tuyến tính (2.5) với M = 255.
          Đường gạch trong biểu đồ bậc thang là trường hợp giữ nguyên giá trị.
        </>
      }
    >
      <div className="sim-controls mb-4">
        <Seg label="Số điểm ảnh mỗi chiều" value={size} options={SIZES.map((s) => ({ value: s, label: s }))} onChange={setSize} />
        <Seg label="Số mức xám L" value={levels} options={LEVELS.map((s) => ({ value: s, label: s }))} onChange={setLevels} />
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-[1fr_1fr_auto] sm:gap-5">
        <div>
          <span className="sim-label">Ảnh gốc 256 × 256, 256 mức</span>
          <GrayCanvas img={img} label="Ảnh gốc" />
        </div>
        <div>
          <span className="sim-label">
            Ảnh số {n} × {n}, {L} mức
          </span>
          <GrayCanvas img={out} label={`Ảnh lấy mẫu ${n} × ${n} và lượng tử ${L} mức`} />
        </div>
        <div className="col-span-2 sm:col-span-1">
          <span className="sim-label">Bậc thang lượng tử</span>
          <Staircase levels={L} />
        </div>
      </div>
      <p className="m-0 mt-3 text-[0.88rem] text-[var(--text-secondary)]">
        Mỗi điểm cần {bits} bit. Cả ảnh: {n} × {n} × {bits} = <span className="sim-num">{(n * n * bits).toLocaleString('vi-VN')}</span> bit, tức{' '}
        <span className="sim-num">{bytes.toLocaleString('vi-VN')}</span> byte.
      </p>
    </SimFrame>
  );
};

export default QuantizeSample;
