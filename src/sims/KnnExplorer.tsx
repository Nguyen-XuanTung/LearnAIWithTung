import React, { useId, useRef, useState } from 'react';
import { majorityVote, sortByDistance, type LabeledPoint } from './math/knn';
import { Seg, SimFrame, fmt } from './ui';
import type { SimProps } from './registry';

const POINTS: LabeledPoint[] = [
  { id: 'A', x: 2, y: 5, label: 'Trượt' },
  { id: 'B', x: 3, y: 4, label: 'Trượt' },
  { id: 'C', x: 6, y: 1, label: 'Đỗ' },
  { id: 'D', x: 7, y: 2, label: 'Đỗ' },
  { id: 'E', x: 4, y: 2, label: 'Đỗ' },
  { id: 'F', x: 5, y: 5, label: 'Trượt' },
];

const X_MAX = 9;
const Y_MAX = 7;
const W = 360;
const H = 290;
const PAD = { l: 34, r: 12, t: 12, b: 34 };
const sx = (x: number) => PAD.l + (x / X_MAX) * (W - PAD.l - PAD.r);
const sy = (y: number) => H - PAD.b - (y / Y_MAX) * (H - PAD.t - PAD.b);
const unitX = (W - PAD.l - PAD.r) / X_MAX;
const unitY = (H - PAD.t - PAD.b) / Y_MAX;

const COLOR: Record<string, string> = { Đỗ: 'var(--data-1)', Trượt: 'var(--data-2)' };

function Marker({ x, y, label, size = 7 }: { x: number; y: number; label: string; size?: number }) {
  if (label === 'Đỗ') return <circle cx={x} cy={y} r={size} fill={COLOR[label]} stroke="var(--chart-surface)" strokeWidth="2" />;
  return (
    <rect
      x={x - size}
      y={y - size}
      width={size * 2}
      height={size * 2}
      rx="2"
      fill={COLOR[label]}
      stroke="var(--chart-surface)"
      strokeWidth="2"
    />
  );
}

const KnnExplorer: React.FC<SimProps> = ({ params }) => {
  const allowScale = params.scale === true;
  const clipId = `knn-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const [q, setQ] = useState({ x: 4, y: 4 });
  const [k, setK] = useState(3);
  const [minutes, setMinutes] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);

  const scale = minutes ? 90 : 1;
  const sorted = sortByDistance(POINTS, q.x, q.y, scale);
  const vote = majorityVote(sorted, k);
  const radius = sorted[k - 1]?.distance ?? 0;

  const moveTo = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const py = ((clientY - rect.top) / rect.height) * H;
    const x = Math.round(((px - PAD.l) / (W - PAD.l - PAD.r)) * X_MAX * 10) / 10;
    const y = Math.round(((H - PAD.b - py) / (H - PAD.t - PAD.b)) * Y_MAX * 10) / 10;
    setQ({ x: Math.max(0, Math.min(X_MAX, x)), y: Math.max(0, Math.min(Y_MAX, y)) });
  };

  const onKey = (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 1 : 0.5;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, step],
      ArrowDown: [0, -step],
    };
    const m = moves[e.key];
    if (!m) return;
    e.preventDefault();
    setQ((p) => ({ x: Math.max(0, Math.min(X_MAX, p.x + m[0])), y: Math.max(0, Math.min(Y_MAX, p.y + m[1])) }));
  };

  const counts = Object.entries(vote.counts)
    .sort((a, b) => b[1] - a[1])
    .map(([label, c]) => `${label} ${c}`)
    .join(', ');

  return (
    <SimFrame
      caption={
        allowScale
          ? 'Khi đo bằng phút, một buổi nghỉ thành 90 đơn vị. Vòng tròn láng giềng bị ép dẹt thành một vệt ngang: chỉ những người có cùng số buổi nghỉ mới được coi là gần.'
          : 'Kéo điểm Q, hoặc bấm vào điểm Q rồi dùng phím mũi tên. Đường tròn đi qua láng giềng thứ K.'
      }
    >
      <div className="sim-controls mb-3">
        <Seg
          label="Số láng giềng K"
          value={String(k)}
          options={[1, 3, 5, 6].map((n) => ({ value: String(n), label: String(n) }))}
          onChange={(v) => setK(Number(v))}
        />
        {allowScale && (
          <Seg
            label="Đơn vị của số buổi nghỉ"
            value={minutes ? 'min' : 'buoi'}
            options={[
              { value: 'buoi', label: 'Buổi' },
              { value: 'min', label: 'Phút (× 90)' },
            ]}
            onChange={(v) => setMinutes(v === 'min')}
          />
        )}
      </div>

      <div className="grid gap-4 md:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] md:items-start">
        <div>
          <div className="mb-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[0.75rem] text-[var(--text-secondary)]">
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <circle cx="6" cy="6" r="5" fill="var(--data-1)" />
              </svg>
              Đỗ
            </span>
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <rect x="1" y="1" width="10" height="10" rx="2" fill="var(--data-2)" />
              </svg>
              Trượt
            </span>
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <circle cx="6" cy="6" r="4.5" fill="var(--chart-surface)" stroke="var(--text-primary)" strokeWidth="2" />
              </svg>
              Sinh viên mới Q
            </span>
          </div>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            className="block w-full touch-none select-none rounded-lg bg-[var(--chart-surface)]"
            role="application"
            aria-label={`Biểu đồ sáu sinh viên. Điểm Q đang ở ${fmt(q.x, 1)} giờ, ${fmt(q.y, 1)} buổi nghỉ.`}
            onPointerDown={(e) => {
              dragging.current = true;
              (e.target as Element).setPointerCapture?.(e.pointerId);
              moveTo(e.clientX, e.clientY);
            }}
            onPointerMove={(e) => dragging.current && moveTo(e.clientX, e.clientY)}
            onPointerUp={() => {
              dragging.current = false;
            }}
            onPointerCancel={() => {
              dragging.current = false;
            }}
          >
            {Array.from({ length: X_MAX + 1 }, (_, i) => (
              <g key={`x${i}`}>
                <line x1={sx(i)} x2={sx(i)} y1={sy(0)} y2={sy(Y_MAX)} stroke="var(--chart-grid)" />
                <text x={sx(i)} y={H - PAD.b + 14} textAnchor="middle" fontSize="10" fill="var(--text-muted)">
                  {i}
                </text>
              </g>
            ))}
            {Array.from({ length: Y_MAX + 1 }, (_, i) => (
              <g key={`y${i}`}>
                <line x1={sx(0)} x2={sx(X_MAX)} y1={sy(i)} y2={sy(i)} stroke="var(--chart-grid)" />
                <text x={PAD.l - 8} y={sy(i) + 3.5} textAnchor="end" fontSize="10" fill="var(--text-muted)">
                  {i}
                </text>
              </g>
            ))}
            <text x={(PAD.l + W - PAD.r) / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--text-secondary)">
              Giờ tự học mỗi tuần
            </text>
            <text
              x={11}
              y={(PAD.t + H - PAD.b) / 2}
              textAnchor="middle"
              fontSize="10.5"
              fill="var(--text-secondary)"
              transform={`rotate(-90 11 ${(PAD.t + H - PAD.b) / 2})`}
            >
              Số buổi nghỉ
            </text>

            <clipPath id={clipId}>
              <rect x={sx(0)} y={sy(Y_MAX)} width={sx(X_MAX) - sx(0)} height={sy(0) - sy(Y_MAX)} />
            </clipPath>
            <ellipse
              clipPath={`url(#${clipId})`}
              cx={sx(q.x)}
              cy={sy(q.y)}
              rx={radius * unitX}
              ry={(radius / scale) * unitY}
              fill="color-mix(in srgb, var(--accent) 7%, transparent)"
              stroke="var(--accent)"
              strokeDasharray="4 3"
              strokeWidth="1.2"
            />
            {sorted.slice(0, k).map((p) => (
              <line key={`l${p.id}`} x1={sx(q.x)} y1={sy(q.y)} x2={sx(p.x)} y2={sy(p.y)} stroke="var(--text-primary)" strokeWidth="1.3" opacity="0.55" />
            ))}
            {POINTS.map((p) => (
              <g key={p.id}>
                <Marker x={sx(p.x)} y={sy(p.y)} label={p.label} />
                <text x={sx(p.x) + 11} y={sy(p.y) - 10} fontSize="11" fontWeight="600" fill="var(--text-primary)">
                  {p.id}
                </text>
              </g>
            ))}
            <g
              tabIndex={0}
              role="slider"
              aria-label="Điểm Q"
              aria-valuetext={`${fmt(q.x, 1)} giờ, ${fmt(q.y, 1)} buổi`}
              onKeyDown={onKey}
              style={{ cursor: 'grab', outline: 'none' }}
            >
              <circle cx={sx(q.x)} cy={sy(q.y)} r="16" fill="transparent" />
              <circle cx={sx(q.x)} cy={sy(q.y)} r="7.5" fill="var(--chart-surface)" stroke="var(--text-primary)" strokeWidth="2.5" />
              <text x={sx(q.x) + 11} y={sy(q.y) + 15} fontSize="11" fontWeight="700" fill="var(--text-primary)">
                Q
              </text>
            </g>
          </svg>
        </div>

        <div className="min-w-0">
          <p className="m-0 mb-2 text-[0.85rem] text-[var(--text-secondary)] sim-num">
            Q = ({fmt(q.x, 1)}; {fmt(q.y, 1)})
          </p>
          <table className="w-full border-collapse text-[0.82rem] sim-num">
            <thead>
              <tr className="text-left text-[0.72rem] text-[var(--text-muted)]">
                <th className="py-1 pr-2 font-semibold">#</th>
                <th className="py-1 pr-2 font-semibold">Người</th>
                <th className="py-1 pr-2 font-semibold">Kết quả</th>
                <th className="py-1 text-right font-semibold">Khoảng cách</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((p, i) => (
                <tr
                  key={p.id}
                  className={`border-t border-[var(--border-color)] ${i < k ? 'font-semibold text-[var(--text-primary)]' : 'text-[var(--text-muted)]'}`}
                >
                  <td className="py-1 pr-2">{i + 1}</td>
                  <td className="py-1 pr-2">{p.id}</td>
                  <td className="py-1 pr-2">
                    <span className="inline-flex items-center gap-1.5">
                      <svg width="10" height="10" aria-hidden="true">
                        {p.label === 'Đỗ' ? (
                          <circle cx="5" cy="5" r="4.5" fill="var(--data-1)" />
                        ) : (
                          <rect x="0.5" y="0.5" width="9" height="9" rx="2" fill="var(--data-2)" />
                        )}
                      </svg>
                      {p.label}
                    </span>
                  </td>
                  <td className="py-1 text-right">{fmt(p.distance, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="m-0 mt-3 rounded-lg bg-[var(--bg-subtle)] px-3 py-2 text-[0.85rem]">
            {k} láng giềng gần nhất: {counts}.{' '}
            <strong>{vote.winner ? `Dự đoán: ${vote.winner}` : 'Hòa, không có nhãn thắng.'}</strong>
          </p>
        </div>
      </div>
    </SimFrame>
  );
};

export default KnnExplorer;
