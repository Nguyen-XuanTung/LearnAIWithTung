import React, { useMemo, useState } from 'react';
import type { GrayImage } from './math/image';
import { degradeImage, gaussianNoise, restoreImage, turbulenceH } from './math/xla';
import { GrayCanvas, Seg, SimFrame, Slider, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

type Method = 'inverse' | 'wiener';

const rmse = (a: GrayImage, b: GrayImage) => {
  let s = 0;
  for (let i = 0; i < a.data.length; i++) s += (a.data[i] - b.data[i]) ** 2;
  return Math.sqrt(s / a.data.length);
};

const KS = [-5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0];

const WienerSim: React.FC<SimProps> = () => {
  const camera = useGrayImage('images/xla/camera.png');
  const [kTurb, setKTurb] = useState(0.0025);
  const [sigma, setSigma] = useState(2);
  const [method, setMethod] = useState<Method>('wiener');
  const [kIdx, setKIdx] = useState(6);
  const K = 10 ** KS[kIdx];

  const h = useMemo(() => (d: number) => turbulenceH(d, kTurb), [kTurb]);
  const noise = useMemo(() => gaussianNoise(256 * 256, sigma), [sigma]);
  const degraded = useMemo(() => (camera ? degradeImage(camera, h, noise) : null), [camera, h, noise]);
  const restored = useMemo(() => (degraded ? restoreImage(degraded, h, method === 'inverse' ? null : K) : null), [degraded, h, method, K]);
  const errs = useMemo(
    () => (camera && degraded && restored ? { g: rmse(degraded, camera), r: rmse(restored, camera) } : null),
    [camera, degraded, restored],
  );

  return (
    <SimFrame
      caption={
        <>
          Ảnh gốc bị làm nhòe theo mô hình nhiễu động khí quyển (4.66) với hệ số k, rồi cộng nhiễu Gaussian độ lệch chuẩn σ. Bộ khôi phục biết
          chính xác H, chỉ không biết nhiễu. Ảnh hiển thị được kẹp vào [0, 255]; RMSE tính trên giá trị chưa kẹp.
        </>
      }
    >
      <div className="sim-controls mb-3">
        <Slider label="Độ nhòe k" value={kTurb} min={0.0005} max={0.004} step={0.0005} onChange={setKTurb} display={fmtShort(kTurb, 4)} />
        <Slider label="Nhiễu σ" value={sigma} min={0} max={10} step={0.5} onChange={setSigma} />
      </div>
      <div className="sim-controls mb-4">
        <Seg
          label="Cách khôi phục"
          value={method}
          options={[
            { value: 'inverse', label: 'Lọc ngược' },
            { value: 'wiener', label: 'Wiener' },
          ]}
          onChange={setMethod}
        />
        {method === 'wiener' && (
          <Slider label="Hằng số K" value={kIdx} min={0} max={KS.length - 1} onChange={setKIdx} display={K.toExponential(1).replace('.', ',')} />
        )}
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 sm:gap-5">
        <div className="hidden sm:block">
          <span className="sim-label">Ảnh gốc f</span>
          <GrayCanvas img={camera} label="Ảnh gốc" />
        </div>
        <div>
          <span className="sim-label">Ảnh thu được g</span>
          <GrayCanvas img={degraded} label="Ảnh bị nhòe và nhiễu" />
        </div>
        <div>
          <span className="sim-label">Ảnh khôi phục</span>
          <GrayCanvas img={restored} label="Ảnh sau khi khôi phục" />
        </div>
      </div>
      {errs && (
        <p className="m-0 mt-3 text-[0.9rem]" aria-live="polite">
          RMSE so với ảnh gốc: ảnh thu được <span className="sim-num">{fmtShort(errs.g, 2)}</span>, ảnh khôi phục{' '}
          <span className="sim-num">{errs.r > 1000 ? Math.round(errs.r).toLocaleString('vi-VN') : fmtShort(errs.r, 2)}</span>.
        </p>
      )}
    </SimFrame>
  );
};

export default WienerSim;
