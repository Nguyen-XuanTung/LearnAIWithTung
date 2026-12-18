import React, { useMemo, useState } from 'react';
import type { GrayImage } from './math/image';
import { blockAt, jpegBlock, jpegImage } from './math/xla';
import { GrayCanvas, Seg, SimFrame, fmtShort, useGrayImage } from './ui';
import type { SimProps } from './registry';

const BLOCKS: { value: string; label: string; row: number; col: number }[] = [
  { value: 'sky', label: 'Bầu trời', row: 32, col: 224 },
  { value: 'grass', label: 'Bãi cỏ', row: 232, col: 192 },
  { value: 'camera', label: 'Máy quay', row: 80, col: 80 },
  { value: 'coat', label: 'Áo khoác', row: 152, col: 16 },
];
const QS = ['0.5', '1', '2', '4', '8'].map((v) => ({ value: v, label: `Qs = ${v.replace('.', ',')}` }));

const toImage = (m: number[][]): GrayImage => ({ width: 8, height: 8, data: Float64Array.from(m.flat()) });

/** Image with the chosen 8 x 8 block outlined. */
const Framed: React.FC<{ img: GrayImage | null; row: number; col: number; label: string }> = ({ img, row, col, label }) => (
  <div className="relative">
    <GrayCanvas img={img} label={label} />
    <span
      aria-hidden="true"
      className="pointer-events-none absolute border-2 border-[var(--data-2)]"
      style={{ left: `${(col / 256) * 100}%`, top: `${(row / 256) * 100}%`, width: '3.125%', height: '3.125%', minWidth: 6, minHeight: 6 }}
    />
  </div>
);

const DctBlock: React.FC<SimProps> = ({ params }) => {
  const camera = useGrayImage('images/xla/camera.png');
  const [which, setWhich] = useState(BLOCKS.some((b) => b.value === params.block) ? String(params.block) : 'grass');
  const [qs, setQs] = useState('1');
  const spot = BLOCKS.find((b) => b.value === which) ?? BLOCKS[1];

  const whole = useMemo(() => (camera ? jpegImage(camera, Number(qs)) : null), [camera, qs]);
  const rmse = useMemo(() => {
    if (!camera || !whole) return 0;
    let s = 0;
    for (let i = 0; i < camera.data.length; i++) s += (camera.data[i] - whole.rec.data[i]) ** 2;
    return Math.sqrt(s / camera.data.length);
  }, [camera, whole]);
  const block = useMemo(() => (camera ? blockAt(camera, spot.row, spot.col) : null), [camera, spot]);
  const coded = useMemo(() => (block ? jpegBlock(block, Number(qs)) : null), [block, qs]);
  const nonzero = coded ? coded.Fq.flat().filter((v) => v !== 0).length : 0;
  const sad = block && coded ? block.flat().reduce((s, v, i) => s + Math.abs(v - coded.rec.flat()[i]), 0) : 0;

  return (
    <SimFrame
      caption={
        <>
          Mỗi khối 8 × 8 được trừ 128, biến đổi DCT, chia cho bảng lượng tử (7.15) nhân Qs rồi làm tròn; giải nén làm ngược lại. Ô vuông màu cam
          đánh dấu khối đang xem. Trong bảng hệ số, góc trên trái là tần số thấp, số 0 được làm mờ.
        </>
      }
    >
      <div className="sim-controls mb-4">
        <Seg label="Khối" value={which} options={BLOCKS} onChange={setWhich} />
        <Seg label="Hệ số Qs" value={qs} options={QS} onChange={setQs} />
      </div>
      <div className="grid grid-cols-2 gap-3 sm:gap-5">
        <div>
          <span className="sim-label">Ảnh gốc</span>
          <Framed img={camera} row={spot.row} col={spot.col} label="Ảnh camera gốc" />
        </div>
        <div>
          <span className="sim-label">Sau nén và giải nén</span>
          <Framed img={whole?.rec ?? null} row={spot.row} col={spot.col} label="Ảnh sau khi nén và giải nén" />
        </div>
      </div>
      <p className="m-0 mt-3 text-[0.9rem]" aria-live="polite">
        Toàn ảnh: <span className="sim-num">{fmtShort(100 * (whole?.zeroFraction ?? 0), 2)}%</span> hệ số bằng 0, RMSE (7.9) ={' '}
        <span className="sim-num">{fmtShort(rmse, 2)}</span>.
      </p>
      {block && coded && (
        <div className="mt-4 grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-3 sm:grid-cols-[1fr_1fr_1.6fr] sm:gap-5">
          <div>
            <span className="sim-label">Khối gốc</span>
            <GrayCanvas img={toImage(block)} label="Khối 8 × 8 gốc, phóng to" />
          </div>
          <div>
            <span className="sim-label">Khối giải nén</span>
            <GrayCanvas img={toImage(coded.rec)} label="Khối 8 × 8 sau giải nén, phóng to" />
          </div>
          <div className="col-span-2 min-w-0 sm:col-span-1">
            <span className="sim-label">Hệ số sau lượng tử F̂(u, v)</span>
            <div className="grid grid-cols-8 gap-y-1 text-center text-[0.8rem]" role="table" aria-label="Hệ số sau lượng tử">
              {coded.Fq.flat().map((v, k) => (
                <span key={k} role="cell" className={`sim-num whitespace-nowrap ${v === 0 ? 'opacity-35' : ''}`}>
                  {v + 0}
                </span>
              ))}
            </div>
          </div>
          <p className="col-span-2 m-0 text-[0.9rem] sm:col-span-3">
            Khối này: <span className="sim-num">{nonzero}</span> hệ số khác 0, SAD (7.8) = <span className="sim-num">{sad}</span>.
          </p>
        </div>
      )}
    </SimFrame>
  );
};

export default DctBlock;
