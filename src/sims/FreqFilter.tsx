import React, { useMemo, useState } from 'react';
import type { GrayImage } from './math/image';
import {
  fft2,
  filterSpectrum,
  ifft2Real,
  keptEnergy,
  periodicNoise,
  spectrumDisplay,
  transfer,
  type FilterBand,
  type FilterShape,
  type FreqFilter as Filter,
} from './math/xla';
import { GrayCanvas, Seg, SimFrame, Slider, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

const BANDS: { value: FilterBand; label: string }[] = [
  { value: 'lowpass', label: 'Thông thấp' },
  { value: 'highpass', label: 'Thông cao' },
  { value: 'bandreject', label: 'Chặn dải' },
];
const SHAPES: { value: FilterShape; label: string }[] = [
  { value: 'ideal', label: 'Lý tưởng' },
  { value: 'butterworth', label: 'Butterworth' },
  { value: 'gaussian', label: 'Gaussian' },
];

/** H as a function of the distance D, one series on one axis. */
const Profile: React.FC<{ f: Filter }> = ({ f }) => {
  const W = 220;
  const H = 90;
  const maxD = 128;
  let d = '';
  for (let i = 0; i <= 256; i++) {
    const dist = (i / 256) * maxD;
    d += `${i === 0 ? 'M' : 'L'}${((dist / maxD) * W).toFixed(1)} ${(H - 12 - transfer(dist, f) * (H - 20)).toFixed(1)}`;
  }
  const x0 = (f.d0 / maxD) * W;
  return (
    <svg viewBox={`-16 0 ${W + 22} ${H + 4}`} className="block w-full max-w-[16rem]" role="img" aria-label="Mặt cắt của H theo khoảng cách D">
      <line x1="0" y1={H - 12} x2={W} y2={H - 12} stroke="var(--border-strong)" />
      <line x1="0" y1="8" x2="0" y2={H - 12} stroke="var(--border-strong)" />
      <line x1={x0} y1="8" x2={x0} y2={H - 12} stroke="var(--border-strong)" strokeDasharray="3 3" />
      <path d={d} fill="none" stroke="var(--data-1)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      <text x="-4" y="11" textAnchor="end" className="fill-[var(--text-secondary)] text-[8px]">1</text>
      <text x="-4" y={H - 10} textAnchor="end" className="fill-[var(--text-secondary)] text-[8px]">0</text>
      <text x={x0} y={H + 2} textAnchor="middle" className="fill-[var(--text-secondary)] text-[8px]">D0</text>
      <text x={W} y={H + 2} textAnchor="end" className="fill-[var(--text-secondary)] text-[8px]">D</text>
    </svg>
  );
};

/** Spectrum display with H applied as brightness, so the kept part is visible. */
function maskedSpectrum(base: GrayImage, f: Filter): GrayImage {
  const { width: w, height: h } = base;
  const data = new Float64Array(w * h);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const d = Math.hypot(r - h / 2, c - w / 2);
      data[r * w + c] = base.data[r * w + c] * (0.15 + 0.85 * transfer(d, f));
    }
  }
  return { width: w, height: h, data };
}

const FreqFilter: React.FC<SimProps> = ({ params }) => {
  const camera = useGrayImage('images/xla/camera.png');
  const [band, setBand] = useState<FilterBand>((BANDS.some((b) => b.value === params.band) ? params.band : 'lowpass') as FilterBand);
  const [shape, setShape] = useState<FilterShape>('ideal');
  const [d0, setD0] = useState(band === 'bandreject' ? 60 : 30);
  const [n, setN] = useState(2);
  const [w, setW] = useState(6);

  const source = useMemo(() => (camera ? (band === 'bandreject' ? periodicNoise(camera) : camera) : null), [camera, band]);
  const spec = useMemo(() => (source ? fft2(source) : null), [source]);
  const specView = useMemo(() => (spec ? spectrumDisplay(spec) : null), [spec]);
  const filter: Filter = useMemo(() => ({ band, shape, d0, n, w }), [band, shape, d0, n, w]);
  const out = useMemo(() => {
    if (!spec) return null;
    const img = ifft2Real(filterSpectrum(spec, filter));
    if (band !== 'highpass') return img;
    return { ...img, data: img.data.map((v) => 128 + v) };
  }, [spec, filter, band]);
  const masked = useMemo(() => (specView ? maskedSpectrum(specView, filter) : null), [specView, filter]);
  const energy = useMemo(() => (spec && band !== 'bandreject' ? keptEnergy(spec, filter) : null), [spec, filter, band]);
  const rmse = useMemo(() => {
    if (!out || !camera || band !== 'bandreject') return null;
    let s = 0;
    for (let i = 0; i < out.data.length; i++) s += (out.data[i] - camera.data[i]) ** 2;
    return Math.sqrt(s / out.data.length);
  }, [out, camera, band]);

  const changeBand = (b: FilterBand) => {
    setBand(b);
    setD0(b === 'bandreject' ? 60 : 30);
  };

  return (
    <SimFrame
      caption={
        <>
          Ảnh 256 × 256. Phổ đã dời tâm, phần bị bộ lọc chặn được làm tối đi. Với thông cao, ảnh ra được cộng thêm 128 để giá trị âm vẫn
          nhìn thấy được. Chế độ chặn dải dùng ảnh đã cộng nhiễu tuần hoàn 40 cos(2π(36x + 48y)/256).
        </>
      }
    >
      <div className="sim-controls mb-3">
        <Seg label="Loại bộ lọc" value={band} options={BANDS} onChange={changeBand} />
        <Seg label="Dạng" value={shape} options={SHAPES} onChange={setShape} />
      </div>
      <div className="sim-controls mb-4">
        <Slider label={band === 'bandreject' ? 'Bán kính dải D0' : 'Tần số cắt D0'} value={d0} min={2} max={120} onChange={setD0} />
        {shape === 'butterworth' && <Slider label="Bậc n" value={n} min={1} max={10} onChange={setN} />}
        {band === 'bandreject' && <Slider label="Độ rộng dải W" value={w} min={2} max={30} onChange={setW} />}
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 sm:gap-5">
        <div>
          <span className="sim-label">{band === 'bandreject' ? 'Ảnh có nhiễu' : 'Ảnh vào'}</span>
          <GrayCanvas img={source} label="Ảnh vào" />
        </div>
        <div>
          <span className="sim-label">Phổ sau khi nhân H</span>
          <GrayCanvas img={masked} label="Phổ biên độ, phần bị chặn làm tối" />
        </div>
        <div>
          <span className="sim-label">Ảnh ra</span>
          <GrayCanvas img={out} label="Ảnh sau khi lọc" />
        </div>
        <div className="col-span-2 flex flex-wrap items-end gap-x-6 gap-y-2 sm:col-span-3">
          <div className="min-w-[12rem] flex-1">
            <span className="sim-label">Mặt cắt H theo khoảng cách D tới tâm</span>
            <Profile f={filter} />
          </div>
          <p className="m-0 text-[0.9rem]" aria-live="polite">
            {energy !== null && (
              <>
                Bộ lọc giữ <span className="sim-num">{fmtShort(energy, 2)}%</span> năng lượng của ảnh.
              </>
            )}
            {rmse !== null && (
              <>
                RMSE so với ảnh sạch: <span className="sim-num">{fmtShort(rmse, 2)}</span> (ảnh nhiễu là 28,28).
              </>
            )}
          </p>
        </div>
      </div>
    </SimFrame>
  );
};

export default FreqFilter;
