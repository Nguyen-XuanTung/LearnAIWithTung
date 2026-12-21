import React from 'react';
import { parseMatrixSpec, type MatrixCell, type MatrixItem } from './figureSpec';

function shadeStyle(cell: MatrixCell, shade: number | null): React.CSSProperties | undefined {
  if (shade === null || cell.value === null || cell.tone === 'empty') return undefined;
  const t = Math.max(0, Math.min(1, cell.value / shade));
  const g = Math.round(28 + t * 222);
  return { backgroundColor: `rgb(${g},${g},${g})`, color: g > 140 ? '#1c1b19' : '#f5f4f0' };
}

const MatrixView: React.FC<{ m: MatrixItem }> = ({ m }) => {
  const cols = Math.max(...m.rows.map((r) => r.length));
  return (
    <div className="mx-item">
      {m.title && <div className="mx-title">{m.title}</div>}
      <div className="mx-grid" style={{ gridTemplateColumns: `repeat(${cols}, auto)` }} role="table" aria-label={m.title || 'Ma trận'}>
        {m.rows.map((row, ri) => (
          <div key={ri} role="row" className="contents">
            {Array.from({ length: cols }, (_, ci) => {
              const cell = row[ci] ?? { text: '', tone: 'empty' as const, value: null };
              return (
                <span key={ci} role="cell" className={`mx-cell mx-${cell.tone}${m.shade !== null ? ' mx-shaded' : ''}`} style={shadeStyle(cell, m.shade)}>
                  {cell.text}
                </span>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
};

/** Small numeric matrices for worked examples: neighbourhoods, kernels, results, side by side. */
export const MatrixBlock: React.FC<{ source: string }> = ({ source }) => {
  const spec = parseMatrixSpec(source);
  return (
    <figure className="mx-block">
      <div className="mx-row">
        {spec.parts.map((p, i) =>
          p.kind === 'op' ? (
            <span key={i} className="mx-op" aria-hidden={p.text.length < 3 ? undefined : true}>
              {p.text}
            </span>
          ) : (
            <MatrixView key={i} m={p} />
          ),
        )}
      </div>
      {spec.caption && <figcaption>{spec.caption}</figcaption>}
    </figure>
  );
};
