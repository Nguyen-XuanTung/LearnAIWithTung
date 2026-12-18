import React, { useEffect, useId, useRef, useState } from 'react';
import { assetPath } from '../lib/contentLoader';
import type { GrayImage } from './math/image';

/** Vietnamese number formatting: comma as decimal separator. */
export function fmt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return value > 0 ? '∞' : '·';
  const fixed = value.toFixed(digits);
  // Drop trailing zeros only when the caller asks for a compact number (digits < 0 handled by caller).
  return fixed.replace('-', '−').replace('.', ',');
}

/** Like fmt, but trims useless zeros: 3,00 -> 3 and 4,50 -> 4,5. */
export function fmtShort(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return '·';
  const rounded = Number(value.toFixed(digits));
  const s = String(Object.is(rounded, -0) ? 0 : rounded);
  return s.replace('-', '−').replace('.', ',');
}

export interface Option<T extends string> {
  value: T;
  label: string;
}

export function Seg<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (v: T) => void;
}) {
  const id = useId();
  return (
    <div role="group" aria-labelledby={id} className="min-w-0">
      <span id={id} className="sim-label">
        {label}
      </span>
      <div className="seg">
        {options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  display,
  className = '',
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  display?: string;
  className?: string;
}) {
  const id = useId();
  return (
    <div className={`min-w-[9rem] flex-1 ${className}`}>
      {/* .sim-label sets display:block, so the flex row lives on an inner span. */}
      <label htmlFor={id} className="sim-label">
        <span className="flex justify-between gap-3">
          <span>{label}</span>
          <span className="sim-num text-[var(--text-primary)]">{display ?? fmtShort(value)}</span>
        </span>
      </label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

export function SelectBox<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (v: T) => void;
}) {
  const id = useId();
  return (
    <div className="min-w-0">
      <label htmlFor={id} className="sim-label">
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value as T)}
        className="h-9 w-full min-w-[11rem] rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 text-sm text-[var(--text-primary)]"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

/** Draws a grayscale image 1:1 into a canvas; CSS scales it up with crisp pixels. */
export const GrayCanvas: React.FC<{
  img: GrayImage | null;
  pixels?: Uint8ClampedArray;
  label: string;
  className?: string;
}> = ({ img, pixels, label, className = '' }) => {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !img) return;
    canvas.width = img.width;
    canvas.height = img.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const out = ctx.createImageData(img.width, img.height);
    const src = pixels ?? img.data;
    for (let i = 0; i < img.width * img.height; i++) {
      const v = Math.max(0, Math.min(255, Math.round(src[i])));
      out.data[i * 4] = v;
      out.data[i * 4 + 1] = v;
      out.data[i * 4 + 2] = v;
      out.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(out, 0, 0);
  }, [img, pixels]);
  return <canvas ref={ref} role="img" aria-label={label} className={`pixel-canvas ${className}`} />;
};

const imageCache = new Map<string, Promise<GrayImage>>();

export function loadGrayImage(path: string): Promise<GrayImage> {
  const cached = imageCache.get(path);
  if (cached) return cached;
  const promise = new Promise<GrayImage>((resolve, reject) => {
    const el = new Image();
    el.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = el.naturalWidth;
      canvas.height = el.naturalHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('canvas'));
        return;
      }
      ctx.drawImage(el, 0, 0);
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const gray = new Float64Array(canvas.width * canvas.height);
      for (let i = 0; i < gray.length; i++) gray[i] = data[i * 4];
      resolve({ width: canvas.width, height: canvas.height, data: gray });
    };
    el.onerror = () => reject(new Error(`Không tải được ảnh ${path}`));
    el.src = assetPath(path);
  });
  imageCache.set(path, promise);
  return promise;
}

export function useGrayImage(path: string): GrayImage | null {
  const [img, setImg] = useState<GrayImage | null>(null);
  useEffect(() => {
    let alive = true;
    loadGrayImage(path)
      .then((g) => alive && setImg(g))
      .catch(() => alive && setImg(null));
    return () => {
      alive = false;
    };
  }, [path]);
  return img;
}

export const SimFrame: React.FC<{
  title?: string;
  caption?: React.ReactNode;
  children: React.ReactNode;
}> = ({ title, caption, children }) => (
  <figure className="sim wide">
    {title && <p className="m-0 mb-3 text-[0.95rem] font-semibold text-[var(--text-primary)]">{title}</p>}
    {children}
    {caption && <figcaption className="sim-caption">{caption}</figcaption>}
  </figure>
);
