import React, { useMemo, useState } from 'react';
import { applyWindow, type GrayImage } from './math/image';
import { GrayCanvas, Seg, SimFrame, useGrayImage } from './ui';
import type { SimProps } from './registry';

type KernelId = 'mean3' | 'mean7' | 'mean15' | 'gauss' | 'dx' | 'dy';

function box(n: number): number[][] {
  return Array.from({ length: n }, () => Array.from({ length: n }, () => 1 / (n * n)));
}

const KERNELS: Record<KernelId, { label: string; k: number[][]; signed: boolean; note: string }> = {
  mean3: { label: 'Trung bình 3 × 3', k: box(3), signed: false, note: 'Mờ rất nhẹ, khó nhận ra ở kích thước này.' },
  mean7: { label: 'Trung bình 7 × 7', k: box(7), signed: false, note: 'Các chi tiết nhỏ như vân cỏ bắt đầu nhòe.' },
  mean15: { label: 'Trung bình 15 × 15', k: box(15), signed: false, note: 'Chỉ còn lại các mảng lớn.' },
  gauss: {
    label: 'Trọng số 1-2-1',
    k: [
      [1 / 16, 2 / 16, 1 / 16],
      [2 / 16, 4 / 16, 2 / 16],
      [1 / 16, 2 / 16, 1 / 16],
    ],
    signed: false,
    note: 'Mờ nhẹ hơn cả trung bình 3 × 3 vì tâm được coi trọng hơn.',
  },
  dx: {
    label: 'Đạo hàm ngang',
    k: [
      [0, 0, 0],
      [0, -1, 1],
      [0, 0, 0],
    ],
    signed: true,
    note: 'Sáng hoặc tối ở các cạnh đứng, nơi độ sáng thay đổi theo chiều ngang.',
  },
  dy: {
    label: 'Đạo hàm dọc',
    k: [
      [0, 0, 0],
      [0, -1, 0],
      [0, 1, 0],
    ],
    signed: true,
    note: 'Sáng hoặc tối ở các cạnh nằm ngang, ví dụ đường chân trời.',
  },
};

/** Signed results are shown around mid grey: 128 means 0. */
function displayPixels(out: GrayImage, signed: boolean): Uint8ClampedArray {
  const px = new Uint8ClampedArray(out.data.length);
  for (let i = 0; i < px.length; i++) px[i] = signed ? 128 + out.data[i] : out.data[i];
  return px;
}

const ImageWindow: React.FC<SimProps> = () => {
  const img = useGrayImage('images/xla/camera.png');
  const [kernelId, setKernelId] = useState<KernelId>('mean7');
  const kernel = KERNELS[kernelId];

  const result = useMemo(() => {
    if (!img) return null;
    const out = applyWindow(img, kernel.k, 'replicate');
    return { out, pixels: displayPixels(out, kernel.signed) };
  }, [img, kernel]);

  return (
    <SimFrame
      caption={
        <>
          Ảnh chụp người quay phim, 256 × 256 điểm ảnh, xử lý biên bằng cách sao chép. Với cửa sổ đạo hàm, màu xám giữa là 0, sáng hơn
          là dương, tối hơn là âm.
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
      </div>
      <div className="grid grid-cols-2 gap-3 sm:gap-5">
        <div>
          <span className="sim-label">Ảnh vào</span>
          <GrayCanvas img={img} label="Ảnh gốc" />
        </div>
        <div>
          <span className="sim-label">Ảnh ra</span>
          <GrayCanvas img={result?.out ?? null} pixels={result?.pixels} label={`Ảnh sau khi áp cửa sổ ${kernel.label}`} />
        </div>
      </div>
      <p className="m-0 mt-3 text-[0.85rem] text-[var(--text-secondary)]">{kernel.note}</p>
    </SimFrame>
  );
};

export default ImageWindow;
