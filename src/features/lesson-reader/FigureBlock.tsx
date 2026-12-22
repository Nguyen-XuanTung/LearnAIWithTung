import React, { useCallback, useContext, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ChevronLeft, ChevronRight, X, ZoomIn } from 'lucide-react';
import { assetPath } from '../../lib/contentLoader';
import { parseFigureSpec, type FigureItem } from './figureSpec';
import { ImageSizeContext } from './imageSizes';

/** Gray-level histogram of an image file, computed in the browser so it always matches the picture. */
function useHistogram(src: string, enabled: boolean): number[] | null {
  const [hist, setHist] = useState<number[] | null>(null);
  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const counts = new Array<number>(256).fill(0);
      for (let i = 0; i < data.length; i += 4) {
        const y = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
        counts[y] += 1;
      }
      if (alive) setHist(counts);
    };
    img.src = assetPath(src);
    return () => {
      alive = false;
    };
  }, [src, enabled]);
  return hist;
}

const HistogramStrip: React.FC<{ src: string; label: string }> = ({ src, label }) => {
  const hist = useHistogram(src, true);
  if (!hist) return <div className="fig-hist" aria-hidden="true" />;
  const max = Math.max(...hist);
  let d = '';
  hist.forEach((c, i) => {
    if (c > 0) d += `M${i + 0.5} 60V${(60 - (c / max) * 58).toFixed(2)}`;
  });
  return (
    <div className="fig-hist">
      <svg viewBox="0 0 256 60" preserveAspectRatio="none" role="img" aria-label={`Lược đồ xám của ${label}`}>
        <rect x="0" y="0" width="256" height="60" className="fig-hist-bg" />
        <path d={d} className="fig-hist-bar" />
      </svg>
      <div className="fig-hist-axis" aria-hidden="true">
        <span>0</span>
        <span>mức xám</span>
        <span>255</span>
      </div>
    </div>
  );
};

const Lightbox: React.FC<{ items: FigureItem[]; index: number; onClose: () => void; onMove: (i: number) => void; pixelated: boolean }> = ({
  items,
  index,
  onClose,
  onMove,
  pixelated,
}) => {
  const closeRef = useRef<HTMLButtonElement>(null);
  const item = items[index];
  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      if (e.key === 'ArrowRight' && index < items.length - 1) onMove(index + 1);
      if (e.key === 'ArrowLeft' && index > 0) onMove(index - 1);
    };
    window.addEventListener('keydown', onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      window.removeEventListener('keydown', onKey);
      document.body.style.overflow = prev;
    };
  }, [index, items.length, onClose, onMove]);

  return createPortal(
    <div className="fig-lightbox" role="dialog" aria-modal="true" aria-label={item.alt} onClick={onClose}>
      <div className="fig-lightbox-inner" onClick={(e) => e.stopPropagation()}>
        <img
          src={assetPath(item.src)}
          alt={item.alt}
          className={pixelated || item.pixelated ? 'fig-pixelated' : undefined}
        />
        <div className="fig-lightbox-bar">
          <button type="button" onClick={() => onMove(index - 1)} disabled={index === 0} aria-label="Ảnh trước">
            <ChevronLeft className="h-5 w-5" aria-hidden="true" />
          </button>
          <p>
            {item.caption || item.alt}
            {items.length > 1 && <span className="fig-lightbox-count">{` ${index + 1}/${items.length}`}</span>}
          </p>
          <button type="button" onClick={() => onMove(index + 1)} disabled={index === items.length - 1} aria-label="Ảnh sau">
            <ChevronRight className="h-5 w-5" aria-hidden="true" />
          </button>
          <button type="button" ref={closeRef} onClick={onClose} aria-label="Đóng">
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
};

/** Images side by side (2 to 4 columns on wide screens, at most 2 on phones), each can be enlarged. */
export const FigureBlock: React.FC<{ source: string }> = ({ source }) => {
  const spec = parseFigureSpec(source);
  const [open, setOpen] = useState<number | null>(null);
  const close = useCallback(() => setOpen(null), []);
  const sizes = useContext(ImageSizeContext);
  if (spec.items.length === 0) return null;
  const style = { '--fig-cols': spec.cols, '--fig-cols-sm': spec.phoneCols } as React.CSSProperties;
  return (
    <figure className={`fig-block ${spec.items.length > 1 || spec.cols > 1 ? 'wide' : 'fig-single'}`}>
      <div className="fig-grid" style={style}>
        {spec.items.map((item, i) => (
          <div key={item.src + i} className="fig-cell">
            <button type="button" className="fig-zoom" onClick={() => setOpen(i)} aria-label={`Phóng to: ${item.alt}`}>
              <img
                src={assetPath(item.src)}
                alt={item.alt}
                width={sizes[item.src]?.[0]}
                height={sizes[item.src]?.[1]}
                loading="lazy"
                className={spec.pixelated || item.pixelated ? 'fig-pixelated' : undefined}
              />
              <span className="fig-zoom-icon" aria-hidden="true">
                <ZoomIn className="h-4 w-4" />
              </span>
            </button>
            {item.hist && <HistogramStrip src={item.src} label={item.caption || 'ảnh'} />}
            {item.caption && <p className="fig-cell-caption">{item.caption}</p>}
          </div>
        ))}
      </div>
      {spec.caption && <figcaption>{spec.caption}</figcaption>}
      {open !== null && <Lightbox items={spec.items} index={open} onClose={close} onMove={setOpen} pixelated={spec.pixelated} />}
    </figure>
  );
};
