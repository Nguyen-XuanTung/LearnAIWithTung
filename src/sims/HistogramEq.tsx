import React, { useMemo, useState } from 'react';
import { cumulative, equalizationMap, histogram, mapLevels, type GrayImage } from './math/image';
import { GrayCanvas, Seg, SimFrame, fmt, useGrayImage } from './ui';
import type { SimProps } from './registry';

type Variant = 'orig' | 'dark' | 'bright' | 'low' | 'coins';

const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'dark', label: 'Ảnh tối' },
  { value: 'bright', label: 'Ảnh sáng' },
  { value: 'low', label: 'Tương phản thấp' },
  { value: 'orig', label: 'Ảnh gốc' },
  { value: 'coins', label: 'Đồng xu' },
];

function pointMap(img: GrayImage, f: (v: number) => number): GrayImage {
  const data = new Float64Array(img.data.length);
  for (let i = 0; i < data.length; i++) data[i] = Math.round(f(img.data[i]));
  return { width: img.width, height: img.height, data };
}

const W = 256;
const H = 96;
const HC = 48;

/**
 * Histogram bars and the cumulative sum T(r) drawn as two charts on the same level axis,
 * so each keeps its own vertical scale. The dashed diagonal is the T(r) of a perfectly flat histogram.
 */
const HistogramChart: React.FC<{ counts: number[]; label: string; tall?: boolean }> = ({ counts, label, tall }) => {
  const [hover, setHover] = useState<number | null>(null);
  const cdf = useMemo(() => cumulative(counts), [counts]);
  const max = Math.max(1, ...counts);
  const total = counts.reduce((s, c) => s + c, 0);
  const bars = counts
    .map((c, i) => (c > 0 ? `M${i + 0.5} ${H}V${H - (c / max) * (H - 4)}` : ''))
    .join('');
  const line = cdf.map((t, i) => `${i === 0 ? 'M' : 'L'}${i + 0.5} ${HC - 1 - t * (HC - 4)}`).join('');

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const level = Math.max(0, Math.min(255, Math.floor(((e.clientX - rect.left) / rect.width) * 256)));
    setHover(level);
  };
  const pointer = {
    onPointerMove: onMove,
    onPointerDown: onMove,
    onPointerLeave: () => setHover(null),
  };
  const cursor = (h: number) =>
    hover !== null && (
      <line x1={hover + 0.5} x2={hover + 0.5} y1="0" y2={h} stroke="var(--accent)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
    );

  return (
    <div role="group" aria-label={label}>
      <p className="m-0 mb-1 text-[0.72rem] text-[var(--text-secondary)]">Số điểm ảnh ở mỗi mức xám</p>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className={`block w-full touch-none rounded-md bg-[var(--chart-surface)] ${tall ? 'h-32 sm:h-40' : 'h-24'}`}
        role="img"
        aria-label={`${label}: số điểm ảnh ở mỗi mức xám`}
        {...pointer}
      >
        <line x1="0" x2={W} y1={H - 0.5} y2={H - 0.5} stroke="var(--border-strong)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
        <path d={bars} stroke="var(--text-secondary)" strokeWidth="1" vectorEffect="non-scaling-stroke" opacity="0.85" />
        {cursor(H)}
      </svg>
      <p className="m-0 mb-1 mt-2.5 flex items-center gap-1.5 text-[0.72rem] text-[var(--text-secondary)]">
        <span className="inline-block h-[2px] w-4 bg-[var(--data-2)]" aria-hidden="true" />
        Tổng tích lũy T(r), từ 0 đến 1
        <span className="ml-2 inline-block w-4 border-t border-dashed border-[var(--text-muted)]" aria-hidden="true" />
        <span className="text-[var(--text-muted)]">lược đồ phẳng tuyệt đối</span>
      </p>
      <svg
        viewBox={`0 0 ${W} ${HC}`}
        preserveAspectRatio="none"
        className={`block w-full touch-none rounded-md bg-[var(--chart-surface)] ${tall ? 'h-16 sm:h-20' : 'h-14'}`}
        role="img"
        aria-label={`${label}: tổng tích lũy`}
        {...pointer}
      >
        <line x1="0" x2={W} y1={HC - 1} y2="3" stroke="var(--text-muted)" strokeWidth="1" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
        <path d={line} fill="none" stroke="var(--data-2)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        {cursor(HC)}
      </svg>
      <div className="sim-num mt-1 flex justify-between gap-2 text-[0.7rem] text-[var(--text-muted)]">
        <span>0</span>
        <span className="text-center">
          {hover === null
            ? 'Chạm hoặc rê lên biểu đồ để xem số liệu'
            : `Mức ${hover}: ${counts[hover]} điểm (${fmt((counts[hover] / total) * 100, 1)}%), T = ${fmt(cdf[hover], 2)}`}
        </span>
        <span>255</span>
      </div>
    </div>
  );
};

function levelRange(counts: number[]): string {
  const lo = counts.findIndex((c) => c > 0);
  let hi = counts.length - 1;
  while (hi > 0 && counts[hi] === 0) hi--;
  const used = counts.filter((c) => c > 0).length;
  return `Dùng ${used} mức xám, từ ${lo} đến ${hi}`;
}

const Panel: React.FC<{ title: string; img: GrayImage | null; counts: number[] | null }> = ({ title, img, counts }) => (
  <div className="min-w-0">
    <span className="sim-label">{title}</span>
    <div className="mx-auto max-w-[17rem]">
      <GrayCanvas img={img} label={title} />
    </div>
    <div className="mt-3">{counts && <HistogramChart counts={counts} label={`Lược đồ xám: ${title}`} />}</div>
    {counts && <p className="m-0 mt-1 text-[0.75rem] text-[var(--text-muted)]">{levelRange(counts)}</p>}
  </div>
);

const HistogramEq: React.FC<SimProps> = ({ params }) => {
  const explore = params.explore === true;
  const camera = useGrayImage('images/xla/camera.png');
  const coins = useGrayImage('images/xla/coins.png');
  const [variant, setVariant] = useState<Variant>('dark');

  const source = useMemo(() => {
    if (variant === 'coins') return coins;
    if (!camera) return null;
    if (variant === 'dark') return pointMap(camera, (v) => v * 0.3);
    if (variant === 'bright') return pointMap(camera, (v) => 178 + v * 0.3);
    if (variant === 'low') return pointMap(camera, (v) => 96 + v * 0.25);
    return camera;
  }, [variant, camera, coins]);

  const data = useMemo(() => {
    if (!source) return null;
    const counts = histogram(source.data, 256);
    const eq = mapLevels(source, equalizationMap(counts, 'L-1'));
    return { counts, eq, eqCounts: histogram(eq.data, 256) };
  }, [source]);

  return (
    <SimFrame
      caption={
        explore
          ? 'Ảnh tối, sáng và tương phản thấp được tạo từ ảnh gốc bằng cách nén thang xám. Lược đồ hiện ra các khe trống vì nhiều mức xám không còn được dùng.'
          : 'Cân bằng theo quy ước nhân với L − 1 = 255 và làm tròn. Ảnh đồng xu là ảnh chụp thật có nền tối và tương phản thấp.'
      }
    >
      <div className="sim-controls mb-4">
        <Seg label="Ảnh" value={variant} options={explore ? VARIANTS.filter((v) => v.value !== 'coins') : VARIANTS} onChange={setVariant} />
      </div>
      {explore ? (
        <div className="grid gap-4 sm:grid-cols-2 sm:items-start">
          <div className="mx-auto w-full max-w-[17rem]">
            <GrayCanvas img={source} label="Ảnh đang xem" />
          </div>
          <div>
            {data && <HistogramChart counts={data.counts} label="Lược đồ xám của ảnh đang xem" tall />}
            {data && <p className="m-0 mt-1 text-[0.75rem] text-[var(--text-muted)]">{levelRange(data.counts)}</p>}
          </div>
        </div>
      ) : (
        <div className="grid gap-6 sm:grid-cols-2">
          <Panel title="Trước khi cân bằng" img={source} counts={data?.counts ?? null} />
          <Panel title="Sau khi cân bằng" img={data?.eq ?? null} counts={data?.eqCounts ?? null} />
        </div>
      )}
    </SimFrame>
  );
};

export default HistogramEq;
