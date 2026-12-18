import React, { useMemo, useState } from 'react';
import { histogram, type GrayImage } from './math/image';
import { bestThreshold, countRegions, diskImage, smoothMean5, thresholdBinary, withinVariance, type BinaryImage } from './math/xla';
import { GrayCanvas, Seg, SimFrame, Slider, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

type Source = 'disk' | 'coins';

const SOURCES: { value: Source; label: string }[] = [
  { value: 'disk', label: 'Đĩa thử' },
  { value: 'coins', label: 'Đồng xu' },
];
const NOISE: { value: string; label: string }[] = [
  { value: '10', label: 'σ = 10' },
  { value: '25', label: 'σ = 25' },
  { value: '40', label: 'σ = 40' },
];
const SMOOTH: { value: string; label: string }[] = [
  { value: 'no', label: 'Không' },
  { value: 'yes', label: 'Trung bình 5 × 5' },
];

const W = 256;
const H = 80;

/** One series over the gray levels 0..255 with a dashed marker at A. */
const LevelChart: React.FC<{ values: number[]; a: number; kind: 'bars' | 'line'; label: string }> = ({ values, a, kind, label }) => {
  const finite = values.filter((v) => Number.isFinite(v));
  const max = Math.max(...finite, 1e-9);
  const y = (v: number) => H - (v / max) * (H - 6);
  let path = '';
  if (kind === 'line') {
    let pen = false;
    values.forEach((v, i) => {
      if (!Number.isFinite(v)) {
        pen = false;
        return;
      }
      path += `${pen ? 'L' : 'M'}${i + 0.5} ${y(v).toFixed(2)}`;
      pen = true;
    });
  }
  return (
    <svg viewBox={`-2 0 ${W + 4} ${H + 14}`} className="block w-full" role="img" aria-label={label}>
      <line x1="0" y1={H} x2={W} y2={H} stroke="var(--border-strong)" />
      {kind === 'bars' &&
        values.map((v, i) => (v > 0 ? <rect key={i} x={i} y={y(v)} width="1" height={H - y(v)} fill="var(--data-1)" /> : null))}
      {kind === 'line' && <path d={path} fill="none" stroke="var(--data-1)" strokeWidth="2" vectorEffect="non-scaling-stroke" />}
      <line x1={a + 0.5} y1="0" x2={a + 0.5} y2={H} stroke="var(--text-primary)" strokeDasharray="3 2" vectorEffect="non-scaling-stroke" />
      <text x="0" y={H + 11} className="fill-[var(--text-secondary)] text-[9px]">0</text>
      <text x={a + 0.5} y={H + 11} textAnchor="middle" className="fill-[var(--text-primary)] text-[9px]">A</text>
      <text x={W} y={H + 11} textAnchor="end" className="fill-[var(--text-secondary)] text-[9px]">255</text>
    </svg>
  );
};

const asImage = (b: BinaryImage): GrayImage => ({ width: b.width, height: b.height, data: Float64Array.from(b.data, (v) => v * 255) });

const ThresholdSeg: React.FC<SimProps> = ({ params }) => {
  const coins = useGrayImage('images/xla/coins.png');
  const [source, setSource] = useState<Source>(params.image === 'coins' ? 'coins' : 'disk');
  const [noise, setNoise] = useState('25');
  const [smooth, setSmooth] = useState('no');
  const [a, setA] = useState(118);

  const disk = useMemo(() => diskImage(Number(noise)), [noise]);
  const img = useMemo(() => {
    const base = source === 'coins' ? coins : disk.img;
    if (!base) return null;
    return smooth === 'yes' ? smoothMean5(base) : base;
  }, [source, coins, disk, smooth]);
  const hist = useMemo(() => (img ? histogram(img.data, 256) : null), [img]);
  const within = useMemo(() => (hist ? withinVariance(hist) : null), [hist]);
  const best = useMemo(() => (hist ? bestThreshold(hist) : 0), [hist]);
  const binary = useMemo(() => (img ? thresholdBinary(img, a) : null), [img, a]);

  const result = useMemo(() => {
    if (!binary) return null;
    if (source === 'coins') return `${countRegions(binary).objects} vùng sáng liên thông 4 phía`;
    let wrong = 0;
    for (let i = 0; i < binary.data.length; i++) if (binary.data[i] !== disk.truth.data[i]) wrong++;
    return `phân sai ${fmtShort((100 * wrong) / binary.data.length, 2)}% điểm ảnh`;
  }, [binary, source, disk]);

  return (
    <SimFrame
      caption={
        <>
          Đĩa thử: mức 160, bán kính 70, trên nền 90, cộng nhiễu Gaussian rồi làm tròn về 0..255. Điểm sáng hơn A thành trắng. Đường gạch đứng
          trên hai biểu đồ là vị trí của A; biểu đồ dưới là độ lệch nội nhóm (6.42), thấp nhất ở ngưỡng tốt nhất.
        </>
      }
    >
      <div className="sim-controls mb-3">
        <Seg label="Ảnh" value={source} options={SOURCES} onChange={setSource} />
        {source === 'disk' && <Seg label="Nhiễu" value={noise} options={NOISE} onChange={setNoise} />}
        <Seg label="Làm mượt trước" value={smooth} options={SMOOTH} onChange={setSmooth} />
      </div>
      <div className="sim-controls mb-4">
        <Slider label="Ngưỡng A" value={a} min={0} max={254} onChange={setA} />
        <button type="button" className="sim-btn" onClick={() => setA(best)}>
          Chọn A nhỏ nhất theo (6.42)
        </button>
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-[1fr_1fr_1.3fr] sm:gap-5">
        <div>
          <span className="sim-label">Ảnh vào</span>
          <GrayCanvas img={img} label="Ảnh vào" />
        </div>
        <div>
          <span className="sim-label">Điểm sáng hơn A</span>
          <GrayCanvas img={binary ? asImage(binary) : null} label="Ảnh nhị phân sau tách ngưỡng" />
        </div>
        <div className="col-span-2 sm:col-span-1">
          <span className="sim-label">Lược đồ xám H(i)</span>
          {hist && <LevelChart values={hist} a={a} kind="bars" label="Lược đồ xám của ảnh vào" />}
          <span className="sim-label mt-2">Độ lệch nội nhóm σ²w(A)</span>
          {within && <LevelChart values={within} a={a} kind="line" label="Độ lệch nội nhóm theo ngưỡng A" />}
        </div>
        <p className="col-span-2 m-0 text-[0.9rem] sm:col-span-3" aria-live="polite">
          A = <span className="sim-num">{a}</span>
          {within && Number.isFinite(within[a]) && (
            <>
              , σ²w = <span className="sim-num">{fmtShort(within[a], 2)}</span>
            </>
          )}
          . Ngưỡng tốt nhất của ảnh này: <span className="sim-num">{best}</span>. {result && <>Kết quả: {result}.</>}
        </p>
      </div>
    </SimFrame>
  );
};

export default ThresholdSeg;
