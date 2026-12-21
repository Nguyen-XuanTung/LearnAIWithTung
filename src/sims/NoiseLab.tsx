import React, { useDeferredValue, useMemo, useState } from 'react';
import {
  addGaussianNoise,
  addSaltPepper,
  applyOrderFilter,
  applyWindow,
  rmse,
  stripesImage,
  type GrayImage,
  type OrderFilter,
} from './math/image';
import { GrayCanvas, Seg, SelectBox, SimFrame, Slider, fmt, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

type NoiseKind = 'sp' | 'salt' | 'pepper' | 'gauss' | 'none';
type FilterKind = OrderFilter | 'gaussian' | 'none';

const NOISES: { value: NoiseKind; label: string }[] = [
  { value: 'sp', label: 'Muối tiêu' },
  { value: 'salt', label: 'Chỉ muối' },
  { value: 'pepper', label: 'Chỉ tiêu' },
  { value: 'gauss', label: 'Gaussian' },
  { value: 'none', label: 'Không nhiễu' },
];

const FILTERS: { value: FilterKind; label: string }[] = [
  { value: 'none', label: 'Không lọc' },
  { value: 'arithmetic', label: 'Trung bình số học' },
  { value: 'gaussian', label: 'Gaussian (hệ số nhị thức)' },
  { value: 'geometric', label: 'Trung bình hình học' },
  { value: 'harmonic', label: 'Trung bình điều hòa' },
  { value: 'contraharmonic', label: 'Điều hòa nghịch' },
  { value: 'median', label: 'Trung vị' },
  { value: 'max', label: 'Cực đại' },
  { value: 'min', label: 'Cực tiểu' },
  { value: 'midpoint', label: 'Điểm giữa' },
  { value: 'alpha', label: 'Alpha thu gọn' },
];

function binomialKernel(size: number): number[][] {
  const row = [1];
  for (let i = 1; i < size; i++) row.push((row[i - 1] * (size - i)) / i);
  const total = row.reduce((s, v) => s + v, 0) ** 2;
  return row.map((a) => row.map((b) => (a * b) / total));
}

interface Settings {
  source: 'camera' | 'stripes';
  noise: NoiseKind;
  amount: number;
  filter: FilterKind;
  size: number;
  q: number;
  d: number;
}

function addNoise(img: GrayImage, noise: NoiseKind, amount: number): GrayImage {
  const p = amount / 100;
  if (noise === 'sp') return addSaltPepper(img, p / 2, p / 2);
  if (noise === 'salt') return addSaltPepper(img, p, 0);
  if (noise === 'pepper') return addSaltPepper(img, 0, p);
  if (noise === 'gauss') return addGaussianNoise(img, amount);
  return img;
}

function runFilter(img: GrayImage, s: Settings): GrayImage {
  if (s.filter === 'none') return img;
  if (s.filter === 'gaussian') return applyWindow(img, binomialKernel(s.size), 'replicate');
  return applyOrderFilter(img, s.size, s.filter, { q: s.q, d: s.d });
}

const STRIPES = stripesImage();

/** Filters shown in the first noise lessons (chapter 4.1.1); the full list belongs to 4.2.3. */
const BASIC_FILTERS: FilterKind[] = ['none', 'arithmetic', 'gaussian', 'median'];

const NoiseLab: React.FC<SimProps> = ({ params }) => {
  const camera = useGrayImage('images/xla/camera.png');
  const basic = params.filters === 'basic';
  const filterOptions = basic ? FILTERS.filter((f) => BASIC_FILTERS.includes(f.value)) : FILTERS;
  const startNoise = NOISES.some((n) => n.value === params.noise) ? (params.noise as NoiseKind) : 'sp';
  const startFilter = filterOptions.some((f) => f.value === params.filter) ? (params.filter as FilterKind) : 'median';
  const [settings, setSettings] = useState<Settings>({
    source: 'camera',
    noise: startNoise,
    amount: startNoise === 'gauss' ? 20 : 10,
    filter: startFilter,
    size: 3,
    q: 1.5,
    d: 2,
  });
  const [left, setLeft] = useState<'noisy' | 'orig'>('noisy');
  const deferred = useDeferredValue(settings);
  const busy = deferred !== settings;

  const set = <K extends keyof Settings>(key: K, value: Settings[K]) =>
    setSettings((prev) => {
      const next = { ...prev, [key]: value };
      if (key === 'noise') next.amount = value === 'gauss' ? 20 : 10;
      if (key === 'size') next.d = Math.min(next.d, (value as number) ** 2 - 1);
      return next;
    });

  const original = deferred.source === 'stripes' ? STRIPES : camera;

  const noisy = useMemo(
    () => (original ? addNoise(original, deferred.noise, deferred.amount) : null),
    [original, deferred.noise, deferred.amount],
  );
  const filtered = useMemo(() => (noisy ? runFilter(noisy, deferred) : null), [noisy, deferred]);

  const noisyErr = original && noisy ? rmse(original, noisy) : null;
  const filteredErr = original && filtered ? rmse(original, filtered) : null;
  const isImpulse = settings.noise !== 'gauss';

  return (
    <SimFrame caption="Nhiễu sinh từ một hạt giống cố định. RMSE đo độ lệch so với ảnh gốc theo công thức (7.9), tr.209: càng nhỏ càng tốt. Ảnh sọc là ảnh của bài tập 4.1, tr.148.">
      <div className="sim-controls mb-3">
        <Seg
          label="Ảnh"
          value={settings.source}
          options={[
            { value: 'camera', label: 'Ảnh chụp' },
            { value: 'stripes', label: 'Ảnh sọc BT 4.1' },
          ]}
          onChange={(v) => set('source', v)}
        />
        <Seg label="Loại nhiễu" value={settings.noise} options={NOISES} onChange={(v) => set('noise', v)} />
      </div>
      <div className="sim-controls mb-3">
        {settings.noise !== 'none' && (
          <Slider
            label={isImpulse ? 'Tỉ lệ điểm bị nhiễu' : 'Độ lệch chuẩn của nhiễu'}
            value={settings.amount}
            min={isImpulse ? 1 : 2}
            max={isImpulse ? 40 : 50}
            onChange={(v) => set('amount', v)}
            display={isImpulse ? `${settings.amount}%` : `σ = ${settings.amount}`}
          />
        )}
        <SelectBox label="Bộ lọc" value={settings.filter} options={filterOptions} onChange={(v) => set('filter', v)} />
        <Seg
          label="Cửa sổ"
          value={String(settings.size)}
          options={[3, 5, 7, 9].map((n) => ({ value: String(n), label: `${n} × ${n}` }))}
          onChange={(v) => set('size', Number(v))}
        />
      </div>
      {(settings.filter === 'contraharmonic' || settings.filter === 'alpha') && (
        <div className="sim-controls mb-3">
          {settings.filter === 'contraharmonic' && (
            <Slider label="Bậc Q" value={settings.q} min={-3} max={3} step={0.5} onChange={(v) => set('q', v)} display={fmtShort(settings.q, 1)} />
          )}
          {settings.filter === 'alpha' && (
            <Slider
              label="Số giá trị bỏ đi d"
              value={settings.d}
              min={0}
              max={settings.size ** 2 - 1}
              onChange={(v) => set('d', v)}
            />
          )}
        </div>
      )}

      <div className={`grid grid-cols-2 gap-3 transition-opacity sm:gap-5 ${busy ? 'opacity-70' : ''}`}>
        <div className="min-w-0">
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <div className="seg">
              <button type="button" aria-pressed={left === 'noisy'} onClick={() => setLeft('noisy')}>
                Ảnh nhiễu
              </button>
              <button type="button" aria-pressed={left === 'orig'} onClick={() => setLeft('orig')}>
                Ảnh gốc
              </button>
            </div>
          </div>
          <GrayCanvas img={left === 'orig' ? original : noisy} label={left === 'orig' ? 'Ảnh gốc' : 'Ảnh bị nhiễu'} />
          <p className="m-0 mt-1.5 text-[0.8rem] text-[var(--text-secondary)] sim-num">
            {left === 'orig' ? 'Ảnh gốc, RMSE = 0' : `RMSE = ${noisyErr === null ? '...' : fmt(noisyErr, 1)}`}
          </p>
        </div>
        <div className="min-w-0">
          <div className="mb-1.5 flex h-9 items-center">
            <span className="text-[0.8rem] font-semibold text-[var(--text-primary)]">Sau khi lọc</span>
          </div>
          <GrayCanvas img={filtered} label="Ảnh sau khi lọc" />
          <p className="m-0 mt-1.5 text-[0.8rem] text-[var(--text-secondary)] sim-num">
            RMSE = <strong className="text-[var(--text-primary)]">{filteredErr === null ? '...' : fmt(filteredErr, 1)}</strong>
            {busy && <span className="ml-2 text-[var(--text-muted)]">đang tính</span>}
          </p>
        </div>
      </div>
    </SimFrame>
  );
};

export default NoiseLab;
