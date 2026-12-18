import React, { useMemo, useState } from 'react';
import type { GrayImage } from './math/image';
import { canny, edgeMap, edgeStrength, gaussianNoise, type BinaryImage, type EdgeOp } from './math/xla';
import { GrayCanvas, Seg, SimFrame, Slider, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

type Mode = EdgeOp | 'canny';

const MODES: { value: Mode; label: string }[] = [
  { value: 'roberts', label: 'Roberts' },
  { value: 'prewitt', label: 'Prewitt' },
  { value: 'sobel', label: 'Sobel' },
  { value: 'laplace4', label: 'Laplace 4' },
  { value: 'laplace8', label: 'Laplace 8' },
  { value: 'canny', label: 'Canny' },
];
const NOISE: { value: string; label: string }[] = [
  { value: '0', label: 'Không' },
  { value: '10', label: 'σ = 10' },
  { value: '20', label: 'σ = 20' },
];

/** Strength scaled so that the largest value is white. */
function scaled(img: GrayImage): GrayImage {
  let max = 0;
  for (const v of img.data) if (v > max) max = v;
  const k = max > 0 ? 255 / max : 0;
  return { ...img, data: img.data.map((v) => v * k) };
}

/** Edge points drawn black on white, like ink on paper. */
const inked = (b: BinaryImage): GrayImage => ({ width: b.width, height: b.height, data: Float64Array.from(b.data, (v) => (v ? 0 : 255)) });

const count = (b: BinaryImage) => b.data.reduce((s, v) => s + v, 0);

const EdgeDetect: React.FC<SimProps> = ({ params }) => {
  const camera = useGrayImage('images/xla/camera.png');
  const [mode, setMode] = useState<Mode>((MODES.some((m) => m.value === params.op) ? params.op : 'sobel') as Mode);
  const [noise, setNoise] = useState('0');
  const [percent, setPercent] = useState(20);
  const [low, setLow] = useState(60);
  const [high, setHigh] = useState(150);

  const source = useMemo(() => {
    if (!camera) return null;
    const sigma = Number(noise);
    if (sigma === 0) return camera;
    const n = gaussianNoise(camera.data.length, sigma);
    return { ...camera, data: camera.data.map((v, i) => v + n[i]) };
  }, [camera, noise]);

  const result = useMemo(() => {
    if (!source) return null;
    if (mode === 'canny') {
      const c = canny(source, low, high);
      return { view: scaled(c.thin), edges: c.edges, strong: c.strong };
    }
    const s = edgeStrength(source, mode);
    return { view: scaled(s), edges: edgeMap(s, percent / 100), strong: null };
  }, [source, mode, percent, low, high]);

  const total = source ? source.data.length : 1;
  const found = result ? count(result.edges) : 0;

  return (
    <SimFrame
      caption={
        <>
          Ảnh camera 256 × 256, biên ảnh được lặp lại. Hình thứ hai là độ lớn cạnh, chia cho giá trị lớn nhất để điểm mạnh nhất là trắng; với
          Canny đó là độ lớn còn lại sau bước giữ cực đại. Hình thứ ba là các điểm được chọn làm cạnh, tô đen. Nhiễu Gaussian được sinh với cùng một hạt
          giống nên mỗi lần mở ra đều giống nhau.
        </>
      }
    >
      <div className="sim-controls mb-3">
        <Seg label="Phương pháp" value={mode} options={MODES} onChange={setMode} />
        <Seg label="Nhiễu" value={noise} options={NOISE} onChange={setNoise} />
      </div>
      <div className="sim-controls mb-4">
        {mode === 'canny' ? (
          <>
            <Slider label="Ngưỡng thấp" value={low} min={10} max={300} step={10} onChange={(v) => { setLow(v); if (v > high) setHigh(v); }} />
            <Slider label="Ngưỡng cao" value={high} min={10} max={400} step={10} onChange={(v) => { setHigh(v); if (v < low) setLow(v); }} />
          </>
        ) : (
          <Slider label="Ngưỡng, % độ lớn lớn nhất" value={percent} min={5} max={60} step={5} onChange={setPercent} display={`${percent}%`} />
        )}
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 sm:gap-5">
        <div>
          <span className="sim-label">Ảnh vào</span>
          <GrayCanvas img={source} label="Ảnh vào" />
        </div>
        <div>
          <span className="sim-label">{mode === 'canny' ? 'Sau bước 3' : 'Độ lớn cạnh'}</span>
          <GrayCanvas img={result?.view ?? null} label="Độ lớn cạnh" />
        </div>
        <div>
          <span className="sim-label">Điểm cạnh</span>
          <GrayCanvas img={result ? inked(result.edges) : null} label="Bản đồ cạnh, điểm cạnh màu đen" />
        </div>
        <p className="col-span-2 m-0 self-center text-[0.9rem] sm:col-span-3" aria-live="polite">
          {result && (
            <>
              {result.strong !== null && (
                <>
                  Cạnh mạnh: <span className="sim-num">{result.strong}</span> điểm.{' '}
                </>
              )}
              Điểm cạnh: <span className="sim-num">{found}</span> ({fmtShort((100 * found) / total, 2)}% ảnh).
            </>
          )}
        </p>
      </div>
    </SimFrame>
  );
};

export default EdgeDetect;
