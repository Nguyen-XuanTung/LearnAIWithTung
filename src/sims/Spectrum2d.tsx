import React, { useMemo, useState } from 'react';
import type { GrayImage } from './math/image';
import { fft2, spectrumDisplay } from './math/xla';
import { GrayCanvas, Seg, SimFrame, useGrayImage } from './ui';
import type { SimProps } from './registry';

type Pattern = 'camera' | 'vertical' | 'horizontal' | 'diagonal' | 'square';
const N = 256;

function pattern(fn: (r: number, c: number) => number): GrayImage {
  const data = new Float64Array(N * N);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) data[r * N + c] = fn(r, c);
  return { width: N, height: N, data };
}

const PATTERNS: Record<Exclude<Pattern, 'camera'>, { img: () => GrayImage; note: string }> = {
  vertical: {
    img: () => pattern((_, c) => 128 + 100 * Math.cos((2 * Math.PI * 8 * c) / N)),
    note: 'Sọc dọc: độ sáng chỉ đổi theo chiều ngang, 8 chu kỳ trên ảnh. Phổ có hai chấm nằm trên trục ngang, cách tâm 8, cộng với chấm ở tâm.',
  },
  horizontal: {
    img: () => pattern((r) => 128 + 100 * Math.cos((2 * Math.PI * 20 * r) / N)),
    note: 'Sọc ngang dày hơn, 20 chu kỳ: hai chấm nằm trên trục dọc, xa tâm hơn.',
  },
  diagonal: {
    img: () => pattern((r, c) => 128 + 100 * Math.cos((2 * Math.PI * (10 * r + 10 * c)) / N)),
    note: 'Sọc chéo: hai chấm nằm trên đường chéo, vuông góc với hướng của sọc.',
  },
  square: {
    img: () => pattern((r, c) => (Math.abs(r - 128) < 16 && Math.abs(c - 128) < 16 ? 255 : 0)),
    note: 'Ô vuông sáng: cạnh sắc cần rất nhiều tần số, phổ là hình chữ thập các vạch tắt dần.',
  },
};

const Spectrum2d: React.FC<SimProps> = () => {
  const camera = useGrayImage('images/xla/camera.png');
  const [which, setWhich] = useState<Pattern>('camera');
  const img = useMemo(() => (which === 'camera' ? camera : PATTERNS[which].img()), [which, camera]);
  const spec = useMemo(() => (img ? spectrumDisplay(fft2(img)) : null), [img]);

  return (
    <SimFrame
      caption={
        <>
          Phổ biên độ được dời tâm (gốc tần số ở giữa) và hiển thị theo thang log(1 + |F|), nếu không chấm ở tâm sẽ sáng tới mức che hết phần
          còn lại.
        </>
      }
    >
      <div className="sim-controls mb-4">
        <Seg
          label="Ảnh"
          value={which}
          options={[
            { value: 'camera', label: 'Ảnh thật' },
            { value: 'vertical', label: 'Sọc dọc' },
            { value: 'horizontal', label: 'Sọc ngang' },
            { value: 'diagonal', label: 'Sọc chéo' },
            { value: 'square', label: 'Ô vuông' },
          ]}
          onChange={setWhich}
        />
      </div>
      <div className="grid grid-cols-2 gap-3 sm:gap-5">
        <div>
          <span className="sim-label">Ảnh f(x, y)</span>
          <GrayCanvas img={img} label="Ảnh" />
        </div>
        <div>
          <span className="sim-label">Phổ biên độ |F(u, v)|</span>
          <GrayCanvas img={spec} label="Phổ biên độ của ảnh" />
        </div>
      </div>
      <p className="m-0 mt-3 text-[0.88rem] text-[var(--text-secondary)]">
        {which === 'camera'
          ? 'Ảnh thật: năng lượng dồn quanh tâm vì phần lớn ảnh là vùng phẳng. Mỗi cạnh thẳng dài trong ảnh tạo một vệt sáng vuông góc với nó: các vệt xiên đến từ chân máy quay và vạt áo, vệt ngang và dọc đến từ mép ảnh (DFT coi ảnh lặp tuần hoàn, mép trái nối với mép phải).'
          : PATTERNS[which].note}
      </p>
    </SimFrame>
  );
};

export default Spectrum2d;
