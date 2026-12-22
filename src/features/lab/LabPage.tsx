import React, { useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Download, ImageUp } from 'lucide-react';
import { assetPath, curriculum } from '../../lib/contentLoader';
import { SimBlock } from '../../sims/SimBlock';
import { Seg, SelectBox, Slider, fmtShort } from '../../sims/ui';
import type { GrayImage } from '../../sims/math/image';
import { DEFAULT_SETTINGS, KERNELS, prepareImage, runTool, type KernelId, type LabImage, type RgbImage, type ToolId, type ToolSettings } from './labMath';

/** Sample pictures shipped with the site; licences in public/images/xla/samples/LICENSES.md. */
const SAMPLES: { path: string; label: string }[] = [
  { path: 'images/xla/camera.png', label: 'Người quay phim' },
  { path: 'images/xla/coins.png', label: 'Đồng xu' },
  { path: 'images/xla/samples/astronaut.png', label: 'Phi hành gia (màu)' },
  { path: 'images/xla/samples/coffee.png', label: 'Tách cà phê (màu)' },
  { path: 'images/xla/samples/chelsea.png', label: 'Con mèo (màu)' },
  { path: 'images/xla/samples/rocket.png', label: 'Tên lửa (màu)' },
  { path: 'images/xla/samples/brick.png', label: 'Tường gạch' },
  { path: 'images/xla/samples/clock.png', label: 'Đồng hồ' },
  { path: 'images/xla/samples/horse.png', label: 'Bóng con ngựa' },
];

interface ToolInfo {
  id: ToolId;
  label: string;
  what: string;
  lessons: string[];
}

const TOOLS: ToolInfo[] = [
  { id: 'sample', label: 'Lấy mẫu', what: 'Giữ một mẫu trong mỗi ô vuông và lặp lại nó, như ảnh có ít điểm hơn.', lessons: ['xla-18'] },
  { id: 'quantize', label: 'Lượng tử hóa', what: 'Làm tròn mức xám về 2^k mức bằng bộ lượng tử tuyến tính (2.5)-(2.6).', lessons: ['xla-19'] },
  { id: 'negative', label: 'Âm tính', what: 'Đổi mỗi mức f thành 255 − f.', lessons: ['xla-22'] },
  { id: 'gamma', label: 'Gamma', what: 'Luật số mũ (3.13) với c chọn để 0 và 255 giữ nguyên.', lessons: ['xla-22'] },
  { id: 'stretch', label: 'Tương phản', what: 'Kéo đoạn mức r1..r2 ra cả thang 0..255 theo (4.13).', lessons: ['xla-02'] },
  { id: 'histeq', label: 'Lược đồ xám', what: 'Cân bằng lược đồ xám, s = round(255 · T(r)).', lessons: ['xla-24', 'xla-03'] },
  { id: 'noise', label: 'Nhiễu và lọc', what: 'Thêm nhiễu Gaussian hoặc muối tiêu rồi lọc bằng trung bình, Gaussian hay trung vị.', lessons: ['xla-30', 'xla-26', 'xla-27'] },
  { id: 'kernel', label: 'Tích chập', what: 'Áp một cửa sổ lên cả ảnh, theo tương quan hoặc tích chập, biên lặp lại điểm gần nhất.', lessons: ['xla-21', 'xla-49'] },
  { id: 'threshold', label: 'Tách ngưỡng', what: 'Điểm sáng hơn ngưỡng thành trắng. Ngưỡng mặc định là ngưỡng có độ lệch nội nhóm nhỏ nhất.', lessons: ['xla-12'] },
  { id: 'morph', label: 'Hình thái', what: 'Tách ngưỡng rồi xói mòn, mở rộng, opening hoặc closing ảnh nhị phân.', lessons: ['xla-23', 'xla-05'] },
  { id: 'edges', label: 'Cạnh', what: 'Độ lớn gradient của Roberts, Prewitt, Sobel, Laplace, hoặc bộ tách cạnh Canny.', lessons: ['xla-40', 'xla-41', 'xla-11'] },
  { id: 'channels', label: 'Kênh màu', what: 'Tách một kênh của mô hình RGB, HSI hoặc YCbCr thành ảnh xám.', lessons: ['xla-33', 'xla-35', 'xla-10'] },
  { id: 'jpeg', label: 'JPEG', what: 'Nén từng khối 8 × 8 của ảnh xám bằng DCT và bảng lượng tử chuẩn nhân với một hệ số.', lessons: ['xla-14'] },
];

const isTool = (v: string | null): v is ToolId => TOOLS.some((t) => t.id === v);
const lessonTitle = (id: string) => curriculum.lessons.find((l) => l.id === id)?.title ?? id;

function decode(el: HTMLImageElement): LabImage {
  const canvas = document.createElement('canvas');
  canvas.width = el.naturalWidth;
  canvas.height = el.naturalHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('canvas');
  ctx.drawImage(el, 0, 0);
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return prepareImage(data, canvas.width, canvas.height);
}

function loadUrl(url: string): Promise<LabImage> {
  return new Promise((resolve, reject) => {
    const el = new Image();
    el.onload = () => {
      try {
        resolve(decode(el));
      } catch (e) {
        reject(e);
      }
    };
    el.onerror = () => reject(new Error('decode'));
    el.src = url;
  });
}

type Zoom = 'fit' | '2' | '4';

/** Draws a gray or colour image 1:1 into a canvas; CSS scales it with crisp pixels. */
const LabCanvas: React.FC<{ gray?: GrayImage; rgb?: RgbImage | null; label: string; zoom: Zoom; canvasRef?: React.Ref<HTMLCanvasElement> }> = ({
  gray,
  rgb,
  label,
  zoom,
  canvasRef,
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const w = rgb?.width ?? gray?.width ?? 0;
  const h = rgb?.height ?? gray?.height ?? 0;
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !w) return;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const out = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const r = rgb ? rgb.r[i] : gray!.data[i];
      const g = rgb ? rgb.g[i] : gray!.data[i];
      const b = rgb ? rgb.b[i] : gray!.data[i];
      out.data[i * 4] = r;
      out.data[i * 4 + 1] = g;
      out.data[i * 4 + 2] = b;
      out.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
  }, [gray, rgb, w, h]);
  const setRef = (el: HTMLCanvasElement | null) => {
    ref.current = el;
    if (typeof canvasRef === 'function') canvasRef(el);
    else if (canvasRef) (canvasRef as React.MutableRefObject<HTMLCanvasElement | null>).current = el;
  };
  const style: React.CSSProperties = zoom === 'fit' ? { width: '100%' } : { width: w * Number(zoom), maxWidth: 'none' };
  return (
    <div className={zoom === 'fit' ? '' : 'max-h-[70vh] overflow-auto rounded-md border border-[var(--border-color)]'}>
      <canvas ref={setRef} role="img" aria-label={label} className="pixel-canvas block rounded-md" style={style} />
    </div>
  );
};

/** 256 bars, one series, its own vertical scale; an optional marker line for a threshold. */
const Histogram: React.FC<{ counts: number[]; colour: string; label: string; marker?: number }> = ({ counts, colour, label, marker }) => {
  const max = Math.max(1, ...counts);
  return (
    <figure className="m-0">
      <svg viewBox="0 0 256 64" preserveAspectRatio="none" className="block h-16 w-full rounded bg-[var(--chart-surface)]" role="img" aria-label={label}>
        {counts.map((c, i) =>
          c > 0 ? <rect key={i} x={i} width={1} y={64 - (60 * c) / max} height={(60 * c) / max} fill={colour} /> : null,
        )}
        {marker !== undefined && <line x1={marker + 0.5} x2={marker + 0.5} y1={0} y2={64} stroke="var(--text-primary)" strokeWidth={1} />}
      </svg>
      <figcaption className="mt-1 flex justify-between text-[0.75rem] text-[var(--text-muted)]">
        <span>0</span>
        <span>{label}</span>
        <span>255</span>
      </figcaption>
    </figure>
  );
};

const Panel: React.FC<{ title: string; children: React.ReactNode }> = ({ title, children }) => (
  <figure className="m-0 min-w-0">
    {children}
    <figcaption className="mt-1.5 text-center text-[0.85rem] text-[var(--text-secondary)]">{title}</figcaption>
  </figure>
);

export const LabPage: React.FC = () => {
  const [params, setParams] = useSearchParams();
  const toolParam = params.get('tool');
  const tool: ToolId = isTool(toolParam) ? toolParam : 'histeq';
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [source, setSource] = useState<string>(SAMPLES[0].path);
  const [uploadName, setUploadName] = useState<string | null>(null);
  const [img, setImg] = useState<LabImage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState<Zoom>('fit');
  const outRef = useRef<HTMLCanvasElement | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (uploadName) return;
    let alive = true;
    loadUrl(assetPath(source))
      .then((im) => alive && (setImg(im), setError(null)))
      .catch(() => alive && setError('Không tải được ảnh mẫu.'));
    return () => {
      alive = false;
    };
  }, [source, uploadName]);

  const onFile = (file: File | undefined) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    loadUrl(url)
      .then((im) => {
        setImg(im);
        setUploadName(file.name);
        setError(null);
      })
      .catch(() => setError('Không đọc được tệp này. Hãy chọn một ảnh PNG, JPEG hoặc WebP.'))
      .finally(() => URL.revokeObjectURL(url));
  };

  const current = settings[tool] as ToolSettings;
  const deferred = useDeferredValue(current);
  const result = useMemo(() => (img ? runTool(img, deferred) : null), [img, deferred]);
  const info = TOOLS.find((t) => t.id === tool)!;

  function update<K extends ToolId>(id: K, patch: Partial<Extract<ToolSettings, { tool: K }>>) {
    setSettings((s) => ({ ...s, [id]: { ...s[id], ...patch } }));
  }

  const download = () => {
    const canvas = outRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (!blob) return;
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `ket-qua-${tool}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }, 'image/png');
  };

  const controls = (() => {
    const s = current;
    switch (s.tool) {
      case 'sample':
        return <Seg label="Bước lấy mẫu" value={String(s.step)} options={['1', '2', '4', '8', '16'].map((v) => ({ value: v, label: v }))} onChange={(v) => update('sample', { step: Number(v) })} />;
      case 'quantize':
        return <Slider label="Số bit k" value={s.bits} min={1} max={8} onChange={(v) => update('quantize', { bits: v })} display={`${s.bits} bit, ${2 ** s.bits} mức`} />;
      case 'gamma':
        return <Slider label="γ" value={s.gamma} min={0.1} max={4} step={0.05} onChange={(v) => update('gamma', { gamma: v })} display={fmtShort(s.gamma)} />;
      case 'stretch':
        return (
          <div className="flex flex-wrap gap-4">
            <Slider label="r1" value={s.r1} min={0} max={254} onChange={(v) => update('stretch', { r1: Math.min(v, s.r2 - 1) })} />
            <Slider label="r2" value={s.r2} min={1} max={255} onChange={(v) => update('stretch', { r2: Math.max(v, s.r1 + 1) })} />
          </div>
        );
      case 'noise':
        return (
          <div className="flex flex-wrap gap-4">
            <Seg
              label="Nhiễu"
              value={s.noise}
              options={[
                { value: 'saltpepper', label: 'Muối tiêu' },
                { value: 'gaussian', label: 'Gaussian' },
              ]}
              onChange={(v) => update('noise', { noise: v, amount: v === 'gaussian' ? 20 : 0.1 })}
            />
            {s.noise === 'gaussian' ? (
              <Slider label="σ" value={s.amount} min={0} max={60} onChange={(v) => update('noise', { amount: v })} />
            ) : (
              <Slider label="Tỉ lệ điểm nhiễu" value={s.amount} min={0} max={0.5} step={0.01} onChange={(v) => update('noise', { amount: v })} display={`${Math.round(s.amount * 100)}%`} />
            )}
            <SelectBox
              label="Bộ lọc"
              value={s.filter}
              options={[
                { value: 'none', label: 'Không lọc' },
                { value: 'mean3', label: 'Trung bình 3 × 3' },
                { value: 'gauss5', label: 'Gaussian 5 × 5' },
                { value: 'median3', label: 'Trung vị 3 × 3' },
                { value: 'median5', label: 'Trung vị 5 × 5' },
              ]}
              onChange={(v) => update('noise', { filter: v })}
            />
          </div>
        );
      case 'kernel':
        return (
          <div className="flex flex-wrap gap-4">
            <SelectBox
              label="Cửa sổ"
              value={s.kernel}
              options={(Object.keys(KERNELS) as KernelId[]).map((k) => ({ value: k, label: KERNELS[k].label }))}
              onChange={(v) => update('kernel', { kernel: v })}
            />
            <Seg
              label="Phép tính"
              value={s.mode}
              options={[
                { value: 'corr', label: 'Tương quan' },
                { value: 'conv', label: 'Tích chập' },
              ]}
              onChange={(v) => update('kernel', { mode: v })}
            />
          </div>
        );
      case 'threshold':
        return (
          <div className="flex flex-wrap items-end gap-4">
            <Slider label="Ngưỡng" value={s.t ?? (result?.hist?.marker ?? 128)} min={0} max={254} onChange={(v) => update('threshold', { t: v })} />
            <button type="button" className="sim-btn h-9" onClick={() => update('threshold', { t: null })}>
              Dùng ngưỡng tự động
            </button>
          </div>
        );
      case 'morph':
        return (
          <div className="flex flex-wrap gap-4">
            <SelectBox
              label="Phép"
              value={s.op}
              options={[
                { value: 'erode', label: 'Xói mòn' },
                { value: 'dilate', label: 'Mở rộng' },
                { value: 'open', label: 'Opening' },
                { value: 'close', label: 'Closing' },
                { value: 'open-close', label: 'Opening rồi closing' },
              ]}
              onChange={(v) => update('morph', { op: v })}
            />
            <Seg
              label="Cấu tử"
              value={s.se}
              options={[
                { value: 'square3', label: 'Vuông 3' },
                { value: 'cross3', label: 'Chữ thập 3' },
                { value: 'diamond5', label: 'Thoi 5' },
              ]}
              onChange={(v) => update('morph', { se: v })}
            />
          </div>
        );
      case 'edges':
        return (
          <div className="flex flex-wrap gap-4">
            <SelectBox
              label="Toán tử"
              value={s.op}
              options={[
                { value: 'roberts', label: 'Roberts' },
                { value: 'prewitt', label: 'Prewitt' },
                { value: 'sobel', label: 'Sobel' },
                { value: 'laplace4', label: 'Laplace 4 hướng' },
                { value: 'laplace8', label: 'Laplace 8 hướng' },
                { value: 'canny', label: 'Canny' },
              ]}
              onChange={(v) => update('edges', { op: v })}
            />
            {s.op === 'canny' && <Slider label="Ngưỡng cao (ngưỡng thấp = 0,4 lần)" value={s.level} min={20} max={600} step={10} onChange={(v) => update('edges', { level: v })} />}
          </div>
        );
      case 'channels':
        return (
          <div className="flex flex-wrap gap-4">
            <Seg
              label="Mô hình"
              value={s.model}
              options={[
                { value: 'rgb', label: 'RGB' },
                { value: 'hsi', label: 'HSI' },
                { value: 'ycbcr', label: 'YCbCr' },
              ]}
              onChange={(v) => update('channels', { model: v })}
            />
            <Seg
              label="Kênh"
              value={String(s.channel) as '0' | '1' | '2'}
              options={({ rgb: ['R', 'G', 'B'], hsi: ['H', 'S', 'I'], ycbcr: ['Y', 'Cb', 'Cr'] }[s.model]).map((n, i) => ({ value: String(i) as '0' | '1' | '2', label: n }))}
              onChange={(v) => update('channels', { channel: Number(v) as 0 | 1 | 2 })}
            />
          </div>
        );
      case 'jpeg':
        return <Slider label="Hệ số nhân bảng lượng tử" value={s.qs} min={0.25} max={10} step={0.25} onChange={(v) => update('jpeg', { qs: v })} display={fmtShort(s.qs)} />;
      default:
        return <p className="m-0 text-[0.9rem] text-[var(--text-secondary)]">Phép này không có tham số.</p>;
    }
  })();

  const cols = result?.middle ? 'md:grid-cols-3' : 'sm:grid-cols-2';

  return (
    <div className="mx-auto w-full max-w-[72rem]">
      <header className="mb-6">
        <h1 className="m-0 text-[2rem] font-semibold leading-tight tracking-[-0.02em]">Phòng thí nghiệm ảnh</h1>
        <p className="m-0 mt-3 max-w-[44rem] font-[family-name:var(--font-reading)] text-[1.05rem] leading-relaxed text-[var(--text-secondary)]">
          Chọn một ảnh mẫu hoặc ảnh của bạn, chọn một phép xử lý, rồi xem ảnh vào và ảnh ra cạnh nhau. Mọi phép tính dùng đúng các hàm đã kiểm thử của
          các mô phỏng trong khóa Xử lý ảnh.
        </p>
      </header>

      <section aria-label="Chọn ảnh" className="mb-6 rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4">
        <div className="flex flex-wrap items-end gap-4">
          <SelectBox
            label="Ảnh mẫu"
            value={uploadName ? '' : source}
            options={[...(uploadName ? [{ value: '', label: `Ảnh của bạn: ${uploadName}` }] : []), ...SAMPLES.map((s) => ({ value: s.path, label: s.label }))]}
            onChange={(v) => {
              if (!v) return;
              setUploadName(null);
              setSource(v);
            }}
          />
          <div>
            <input
              ref={fileRef}
              type="file"
              accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"
              className="sr-only"
              id="lab-file"
              data-testid="lab-file"
              onChange={(e) => {
                onFile(e.target.files?.[0]);
                e.target.value = '';
              }}
            />
            <label htmlFor="lab-file" className="sim-btn inline-flex h-9 cursor-pointer items-center gap-2">
              <ImageUp className="h-4 w-4" aria-hidden="true" />
              Chọn ảnh từ máy
            </label>
          </div>
          <Seg
            label="Phóng to"
            value={zoom}
            options={[
              { value: 'fit', label: 'Vừa khung' },
              { value: '2', label: '2×' },
              { value: '4', label: '4×' },
            ]}
            onChange={setZoom}
          />
        </div>
        <p className="m-0 mt-3 text-[0.85rem] leading-relaxed text-[var(--text-secondary)]">
          Ảnh của bạn được đọc và xử lý ngay trong trình duyệt này. Trang không gửi ảnh đi đâu và không lưu lại; tải lại trang là mất. Ảnh lớn được thu
          nhỏ để cạnh dài nhất còn 256 điểm, và cắt hai cạnh về bội số của 8.
        </p>
        {error && (
          <p role="alert" className="m-0 mt-2 text-[0.9rem] text-[var(--danger,#b42318)]">
            {error}
          </p>
        )}
      </section>

      <nav aria-label="Phép xử lý" className="mb-4 flex flex-wrap gap-2">
        {TOOLS.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-pressed={t.id === tool}
            onClick={() => setParams({ tool: t.id }, { replace: true })}
            className={`rounded-full border px-3 py-1.5 text-[0.9rem] ${
              t.id === tool
                ? 'border-[var(--accent)] bg-[var(--accent)] text-white'
                : 'border-[var(--border-color)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:border-[var(--accent)]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <section aria-label={info.label} className="mb-10">
        <p className="m-0 mb-1 text-[0.95rem] text-[var(--text-primary)]">{info.what}</p>
        <p className="m-0 mb-4 text-[0.85rem] text-[var(--text-secondary)]">
          Bài học:{' '}
          {info.lessons.map((id, i) => (
            <React.Fragment key={id}>
              {i > 0 && ', '}
              <Link to={`/lesson/${id}`} className="font-medium text-[var(--accent)] underline underline-offset-2">
                {lessonTitle(id)}
              </Link>
            </React.Fragment>
          ))}
          .
        </p>

        <div className="mb-5">{controls}</div>

        {img && result ? (
          <>
            <div className={`grid gap-4 ${cols}`}>
              <Panel title={`Ảnh vào, ${img.gray.width} × ${img.gray.height}${img.rgb && tool !== 'channels' ? ', xử lý trên bản xám' : ''}`}>
                <LabCanvas rgb={img.rgb} gray={img.gray} label="Ảnh vào" zoom={zoom} />
              </Panel>
              {result.middle && (
                <Panel title={result.middle.label}>
                  <LabCanvas gray={result.middle.img} label={result.middle.label} zoom={zoom} />
                </Panel>
              )}
              <Panel title={result.outputLabel}>
                <LabCanvas gray={result.output} label={`Ảnh ra: ${result.outputLabel}`} zoom={zoom} canvasRef={outRef} />
              </Panel>
            </div>

            {result.hist && (
              <div className={`mt-4 grid gap-4 ${result.hist.output ? 'sm:grid-cols-2' : ''}`}>
                <Histogram counts={result.hist.input} colour="var(--data-1)" label="Lược đồ xám ảnh vào" marker={result.hist.marker} />
                {result.hist.output && <Histogram counts={result.hist.output} colour="var(--data-2)" label="Lược đồ xám ảnh ra" />}
              </div>
            )}

            <div className="mt-4 flex flex-wrap items-start justify-between gap-4">
              <dl className="m-0 grid grid-cols-[auto_auto] gap-x-4 gap-y-1 text-[0.9rem]" data-testid="lab-notes">
                {result.notes.map((n) => (
                  <React.Fragment key={n.label}>
                    <dt className="text-[var(--text-secondary)]">{n.label}</dt>
                    <dd className="m-0 sim-num text-[var(--text-primary)]">{n.value}</dd>
                  </React.Fragment>
                ))}
              </dl>
              <button type="button" className="sim-btn inline-flex h-9 items-center gap-2" onClick={download}>
                <Download className="h-4 w-4" aria-hidden="true" />
                Tải ảnh ra (PNG)
              </button>
            </div>
          </>
        ) : (
          !error && <p className="m-0 text-[var(--text-secondary)]">Đang tải ảnh...</p>
        )}
      </section>

      <section aria-labelledby="lab-conv" className="mb-10">
        <h2 id="lab-conv" className="m-0 mb-2 text-[1.35rem] font-semibold">
          Tích chập từng bước
        </h2>
        <p className="m-0 mb-4 max-w-[44rem] font-[family-name:var(--font-reading)] leading-relaxed text-[var(--text-secondary)]">
          Bấm vào một ô để đặt cửa sổ lên đó và xem từng tích được cộng lại. Tương quan dùng cửa sổ như nó được viết; tích chập lật cửa sổ 180° trước khi
          nhân. Với cửa sổ đối xứng như trung bình, hai phép cho cùng kết quả; với cửa sổ dịch chuyển hay đạo hàm thì khác, đúng như phép Tích chập ở
          trên cho thấy trên cả ảnh.
        </p>
        <SimBlock spec="window-grid kernel=shift" />
      </section>
    </div>
  );
};
