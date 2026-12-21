import React, { useRef, useState } from 'react';
import { EMBEDDING_POINTS, EMBEDDING_QUERIES, type EmbeddingPoint } from './data/llmData';
import { cosine } from './math/llm';
import { SimFrame, fmt } from './ui';
import type { SimProps } from './registry';

const SIZE = 300;
const R = 1.05;
const sx = (x: number) => SIZE / 2 + (x / R) * (SIZE / 2);
const sy = (y: number) => SIZE / 2 - (y / R) * (SIZE / 2);

const GROUP: Record<EmbeddingPoint['group'], { label: string; color: string }> = {
  animal: { label: 'Con vật', color: 'var(--data-1)' },
  vehicle: { label: 'Phương tiện', color: 'var(--data-2)' },
  food: { label: 'Món ăn', color: 'var(--data-3)' },
};

function Mark({ p, size = 6 }: { p: EmbeddingPoint; size?: number }) {
  const x = sx(p.v[0]);
  const y = sy(p.v[1]);
  const fill = GROUP[p.group].color;
  if (p.group === 'animal') return <circle cx={x} cy={y} r={size} fill={fill} stroke="var(--chart-surface)" strokeWidth="1.5" />;
  if (p.group === 'vehicle')
    return <rect x={x - size} y={y - size} width={size * 2} height={size * 2} rx="1.5" fill={fill} stroke="var(--chart-surface)" strokeWidth="1.5" />;
  return (
    <polygon
      points={`${x},${y - size - 1} ${x + size + 1},${y + size} ${x - size - 1},${y + size}`}
      fill={fill}
      stroke="var(--chart-surface)"
      strokeWidth="1.5"
    />
  );
}

const VectorSim: React.FC<SimProps> = () => {
  const [query, setQuery] = useState<{ label: string; v: [number, number] }>(EMBEDDING_QUERIES[0]);
  const svgRef = useRef<SVGSVGElement>(null);

  const ranked = EMBEDDING_POINTS.map((p) => ({ p, c: cosine(query.v, p.v) })).sort((a, b) => b.c - a.c);
  const top = ranked.slice(0, 4);

  const place = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return;
    const x = ((e.clientX - rect.left) / rect.width - 0.5) * 2 * R;
    const y = -((e.clientY - rect.top) / rect.height - 0.5) * 2 * R;
    if (Math.hypot(x, y) < 0.05) return;
    setQuery({ label: 'điểm bạn chọn', v: [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000] });
  };

  return (
    <SimFrame
      title="Tìm vector gần nhất"
      caption={
        <>
          Mô phỏng: mỗi cụm từ là một mũi tên từ gốc tọa độ. Vị trí được đặt tay cho dễ nhìn trong hai chiều; embedding thật có vài trăm đến
          vài nghìn chiều và do mô hình học ra. Độ tương đồng cosine chỉ phụ thuộc vào góc giữa hai mũi tên, không phụ thuộc độ dài.
        </>
      }
    >
      <div className="flex flex-wrap gap-1.5">
        {EMBEDDING_QUERIES.map((q) => (
          <button key={q.label} type="button" className="sim-btn" aria-pressed={q.label === query.label} onClick={() => setQuery(q)}>
            {q.label}
          </button>
        ))}
      </div>
      <div className="mt-4 grid items-start gap-5 sm:grid-cols-[minmax(0,19rem)_1fr]">
        <div>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${SIZE} ${SIZE}`}
            className="block w-full max-w-[19rem] cursor-crosshair touch-none rounded-lg bg-[var(--chart-surface)]"
            role="img"
            aria-label="Mặt phẳng hai chiều với các cụm từ và câu hỏi"
            onPointerDown={place}
          >
            <line x1={0} y1={SIZE / 2} x2={SIZE} y2={SIZE / 2} stroke="var(--chart-grid)" />
            <line x1={SIZE / 2} y1={0} x2={SIZE / 2} y2={SIZE} stroke="var(--chart-grid)" />
            {top.map(({ p }) => (
              <line key={p.label} x1={SIZE / 2} y1={SIZE / 2} x2={sx(p.v[0])} y2={sy(p.v[1])} stroke="var(--border-strong)" strokeDasharray="3 3" />
            ))}
            {EMBEDDING_POINTS.map((p) => (
              <g key={p.label}>
                <Mark p={p} />
                <text x={sx(p.v[0])} y={sy(p.v[1]) - 9} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
                  {p.label}
                </text>
              </g>
            ))}
            <line x1={SIZE / 2} y1={SIZE / 2} x2={sx(query.v[0])} y2={sy(query.v[1])} stroke="var(--accent)" strokeWidth="2.5" />
            <circle cx={sx(query.v[0])} cy={sy(query.v[1])} r={5} fill="var(--accent)" />
          </svg>
          <p className="m-0 mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[0.75rem] text-[var(--text-secondary)]">
            {Object.values(GROUP).map((g) => (
              <span key={g.label} className="inline-flex items-center gap-1">
                <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: g.color }} aria-hidden="true" />
                {g.label}
              </span>
            ))}
            <span className="inline-flex items-center gap-1">
              <span className="inline-block h-0.5 w-4 bg-[var(--accent)]" aria-hidden="true" />
              Câu hỏi
            </span>
          </p>
          <p className="m-0 mt-1 text-[0.75rem] text-[var(--text-muted)]">Chạm vào hình để đặt câu hỏi ở chỗ khác.</p>
        </div>
        <div>
          <p className="sim-label">Gần với "{query.label}" nhất</p>
          <ol className="m-0 list-none space-y-1.5 p-0">
            {ranked.map(({ p, c }, i) => (
              <li
                key={p.label}
                className={`grid grid-cols-[1.2rem_1fr_3.4rem] items-center gap-2 text-[0.85rem] ${i >= 4 ? 'text-[var(--text-muted)]' : ''}`}
              >
                <span className="sim-num text-[var(--text-muted)]">{i + 1}</span>
                <span>{p.label}</span>
                <span className="sim-num text-right">{fmt(c, 2)}</span>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </SimFrame>
  );
};

export default VectorSim;
