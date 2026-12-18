import React, { useEffect, useMemo, useRef, useState } from 'react';
import { hsiToRgb, rgbToCmy, rgbToHsi, rgbToYcbcr, type Rgb } from './math/xla';
import { Seg, SimFrame, Slider, fmtShort } from './ui';
import type { SimProps } from './registry';

const PRESETS: { label: string; rgb: Rgb }[] = [
  { label: 'Đỏ', rgb: [1, 0, 0] },
  { label: 'Lục', rgb: [0, 1, 0] },
  { label: 'Lam', rgb: [0, 0, 1] },
  { label: 'Vàng', rgb: [1, 1, 0] },
  { label: 'Lục lam', rgb: [0, 1, 1] },
  { label: 'Đỏ tươi', rgb: [1, 0, 1] },
  { label: 'Cam', rgb: [0.8, 0.4, 0.2] },
  { label: 'Xám', rgb: [0.5, 0.5, 0.5] },
];

type Model = 'rgb' | 'hsi' | 'ycbcr';
const S = 128;

/** Test picture: hue changes from left to right, saturation from top (full) to bottom (grey). */
function palette(): Rgb[] {
  const out: Rgb[] = [];
  for (let r = 0; r < S; r++) {
    for (let c = 0; c < S; c++) {
      const h = (c / S) * 6;
      const k = Math.floor(h);
      const f = h - k;
      const base: Rgb = [
        [1, 1 - f, 0, 0, f, 1][k],
        [f, 1, 1, 1 - f, 0, 0][k],
        [0, 0, f, 1, 1, 1 - f][k],
      ] as Rgb;
      const sat = 1 - r / (S - 1);
      out.push(base.map((v) => 0.7 * (0.5 + sat * (v - 0.5))) as Rgb);
    }
  }
  return out;
}

const ColorCanvas: React.FC<{ pixels: Rgb[]; label: string }> = ({ pixels, label }) => {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext('2d');
    if (!cv || !ctx) return;
    cv.width = S;
    cv.height = S;
    const img = ctx.createImageData(S, S);
    pixels.forEach((p, i) => {
      img.data[i * 4] = Math.round(Math.max(0, Math.min(1, p[0])) * 255);
      img.data[i * 4 + 1] = Math.round(Math.max(0, Math.min(1, p[1])) * 255);
      img.data[i * 4 + 2] = Math.round(Math.max(0, Math.min(1, p[2])) * 255);
      img.data[i * 4 + 3] = 255;
    });
    ctx.putImageData(img, 0, 0);
  }, [pixels]);
  return <canvas ref={ref} role="img" aria-label={label} className="pixel-canvas" />;
};

const Row: React.FC<{ name: string; values: string[] }> = ({ name, values }) => (
  <tr>
    <th scope="row" className="py-1 pr-2 text-left font-semibold whitespace-nowrap">
      {name}
    </th>
    {values.map((v, i) => (
      <td key={i} className="sim-num py-1 pl-2 text-right whitespace-nowrap">
        {v}
      </td>
    ))}
  </tr>
);

const ColorSpace: React.FC<SimProps> = () => {
  const [rgb, setRgb] = useState<Rgb>([0.8, 0.4, 0.2]);
  const [model, setModel] = useState<Model>('hsi');
  const set = (k: number) => (v: number) => setRgb((c) => c.map((x, j) => (j === k ? v / 255 : x)) as Rgb);
  const cmy = rgbToCmy(rgb);
  const hsi = rgbToHsi(rgb);
  const ycc = rgbToYcbcr(rgb);
  const back = hsiToRgb(hsi);
  const hex = `rgb(${rgb.map((v) => Math.round(v * 255)).join(',')})`;

  const pal = useMemo(palette, []);
  const channels = useMemo(() => {
    const conv = pal.map((p) => (model === 'rgb' ? p : model === 'hsi' ? rgbToHsi(p) : rgbToYcbcr(p)));
    const scale = (k: number, v: number) => {
      if (model === 'hsi' && k === 0) return v / 360;
      if (model === 'ycbcr' && k > 0) return v + 0.5;
      return v;
    };
    return [0, 1, 2].map((k) => conv.map((p) => [scale(k, p[k]), scale(k, p[k]), scale(k, p[k])] as Rgb));
  }, [pal, model]);
  const names = model === 'rgb' ? ['R', 'G', 'B'] : model === 'hsi' ? ['H', 'S', 'I'] : ['Y', 'Cb', 'Cr'];

  return (
    <SimFrame
      caption={
        <>
          Giá trị chuẩn hóa về [0, 1], H tính bằng độ. Cb, Cr theo (5.17), nhận giá trị âm và dương; khi vẽ thành ảnh xám được cộng 0,5. Màu
          xám không có độ màu, quy ước H = 0.
        </>
      }
    >
      <div className="grid gap-5 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <div className="mb-3 flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <button key={p.label} type="button" className="sim-btn" onClick={() => setRgb(p.rgb)}>
                {p.label}
              </button>
            ))}
          </div>
          <div className="grid gap-3">
            <Slider label="R" value={Math.round(rgb[0] * 255)} min={0} max={255} onChange={set(0)} />
            <Slider label="G" value={Math.round(rgb[1] * 255)} min={0} max={255} onChange={set(1)} />
            <Slider label="B" value={Math.round(rgb[2] * 255)} min={0} max={255} onChange={set(2)} />
          </div>
        </div>
        <div className="flex min-w-0 flex-col gap-3 sm:flex-row">
          <div className="h-10 w-full shrink-0 rounded-lg border border-[var(--border-strong)] sm:h-24 sm:w-16" style={{ background: hex }} aria-hidden="true" />
          <table className="w-full text-[0.82rem] sm:w-auto">
            <tbody>
              <Row name="RGB" values={rgb.map((v) => fmtShort(v, 3))} />
              <Row name="CMY" values={cmy.map((v) => fmtShort(v, 3))} />
              <Row name="HSI" values={[`${fmtShort(hsi[0], 1)}°`, fmtShort(hsi[1], 3), fmtShort(hsi[2], 3)]} />
              <Row name="YCbCr" values={ycc.map((v) => fmtShort(v, 3))} />
              <Row name="HSI → RGB" values={back.map((v) => fmtShort(v, 3))} />
            </tbody>
          </table>
        </div>
      </div>
      <div className="sim-controls mt-4 mb-3">
        <Seg
          label="Tách bảng màu thành ba kênh"
          value={model}
          options={[
            { value: 'rgb', label: 'R, G, B' },
            { value: 'hsi', label: 'H, S, I' },
            { value: 'ycbcr', label: 'Y, Cb, Cr' },
          ]}
          onChange={setModel}
        />
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div>
          <span className="sim-label">Bảng màu</span>
          <ColorCanvas pixels={pal} label="Bảng màu: độ màu đổi theo chiều ngang, độ bão hòa giảm từ trên xuống" />
        </div>
        {channels.map((ch, k) => (
          <div key={names[k]}>
            <span className="sim-label">Kênh {names[k]}</span>
            <ColorCanvas pixels={ch} label={`Kênh ${names[k]} hiển thị dạng ảnh xám`} />
          </div>
        ))}
      </div>
    </SimFrame>
  );
};

export default ColorSpace;
