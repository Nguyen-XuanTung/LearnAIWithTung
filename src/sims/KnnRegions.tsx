import React, { useMemo, useState } from 'react';
import { curvedDataset, type LabeledPoint } from './math/knn';
import { SimFrame, Slider, fmt } from './ui';
import type { SimProps } from './registry';

const TRAIN = curvedDataset(60, 3);
const TEST = curvedDataset(200, 99);
const GRID = 48;
const DOMAIN = 10;
const SIZE = 320;
const cell = SIZE / GRID;
const toPx = (v: number) => (v / DOMAIN) * SIZE;

/** Labels of all training points sorted by distance from (x, y); reused for every K. */
function sortedLabels(points: LabeledPoint[], x: number, y: number): string[] {
  return points
    .map((p) => ({ d: (p.x - x) ** 2 + (p.y - y) ** 2, l: p.label }))
    .sort((a, b) => a.d - b.d)
    .map((p) => p.l);
}

function vote(labels: string[], k: number): string {
  let a = 0;
  for (let i = 0; i < k; i++) if (labels[i] === 'A') a++;
  return a > k - a ? 'A' : 'B';
}

const KnnRegions: React.FC<SimProps> = () => {
  const [k, setK] = useState(1);

  const pre = useMemo(() => {
    const cells: string[][] = [];
    for (let r = 0; r < GRID; r++)
      for (let c = 0; c < GRID; c++) cells.push(sortedLabels(TRAIN, ((c + 0.5) / GRID) * DOMAIN, DOMAIN - ((r + 0.5) / GRID) * DOMAIN));
    const train = TRAIN.map((p) => sortedLabels(TRAIN, p.x, p.y));
    const test = TEST.map((p) => sortedLabels(TRAIN, p.x, p.y));
    return { cells, train, test };
  }, []);

  const regions = useMemo(() => pre.cells.map((labels) => vote(labels, k)), [pre, k]);
  const trainAcc = pre.train.filter((labels, i) => vote(labels, k) === TRAIN[i].label).length / TRAIN.length;
  const testAcc = pre.test.filter((labels, i) => vote(labels, k) === TEST[i].label).length / TEST.length;

  const curve = Array.from({ length: 101 }, (_, i) => {
    const x = (i / 100) * DOMAIN;
    const y = 5 + 2.2 * Math.sin(x / 1.6);
    return `${i === 0 ? 'M' : 'L'}${toPx(x).toFixed(1)} ${(SIZE - toPx(y)).toFixed(1)}`;
  }).join('');

  return (
    <SimFrame caption="60 điểm sinh ngẫu nhiên với hạt giống cố định, khoảng 10% bị cố ý gán nhầm nhóm. 200 điểm mới được sinh theo cùng cách nhưng không vẽ ra, chỉ dùng để chấm điểm.">
      <div className="sim-controls mb-3">
        <Slider label="Số láng giềng K" value={k} min={1} max={59} step={2} onChange={setK} />
      </div>
      <div className="grid gap-4 md:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] md:items-start">
        <div>
          <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="block w-full rounded-lg" role="img" aria-label={`Vùng quyết định của KNN với K = ${k}`}>
            {regions.map((lab, i) => (
              <rect
                key={i}
                x={(i % GRID) * cell}
                y={Math.floor(i / GRID) * cell}
                width={cell + 0.5}
                height={cell + 0.5}
                fill={lab === 'A' ? 'var(--data-1-tint)' : 'var(--data-2-tint)'}
              />
            ))}
            <path d={curve} fill="none" stroke="var(--text-primary)" strokeWidth="1.5" strokeDasharray="5 4" opacity="0.7" />
            {TRAIN.map((p) =>
              p.label === 'A' ? (
                <circle key={p.id} cx={toPx(p.x)} cy={SIZE - toPx(p.y)} r="4.5" fill="var(--data-1)" stroke="var(--chart-surface)" strokeWidth="1.5" />
              ) : (
                <rect
                  key={p.id}
                  x={toPx(p.x) - 4.5}
                  y={SIZE - toPx(p.y) - 4.5}
                  width="9"
                  height="9"
                  rx="1.5"
                  fill="var(--data-2)"
                  stroke="var(--chart-surface)"
                  strokeWidth="1.5"
                />
              ),
            )}
          </svg>
        </div>
        <div className="min-w-0 space-y-3 text-[0.85rem]">
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-[0.75rem] text-[var(--text-secondary)]">
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <circle cx="6" cy="6" r="5" fill="var(--data-1)" />
              </svg>
              Nhóm 1
            </span>
            <span className="inline-flex items-center gap-1.5">
              <svg width="12" height="12" aria-hidden="true">
                <rect x="1" y="1" width="10" height="10" rx="2" fill="var(--data-2)" />
              </svg>
              Nhóm 2
            </span>
            <span className="inline-flex items-center gap-1.5">
              <svg width="18" height="6" aria-hidden="true">
                <line x1="0" x2="18" y1="3" y2="3" stroke="var(--text-primary)" strokeWidth="1.5" strokeDasharray="4 3" />
              </svg>
              Ranh giới thật
            </span>
          </div>
          <dl className="m-0 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 sim-num">
            <dt className="text-[var(--text-secondary)]">Đoán đúng trên 60 điểm đã có</dt>
            <dd className="m-0 text-right font-semibold">{fmt(trainAcc * 100, 0)}%</dd>
            <dt className="text-[var(--text-secondary)]">Đoán đúng trên 200 điểm mới</dt>
            <dd className="m-0 text-right font-semibold text-[var(--accent)]">{fmt(testAcc * 100, 1)}%</dd>
          </dl>
          <p className="m-0 text-[var(--text-muted)]">
            Với K = 1, mỗi điểm đã có tự bỏ phiếu cho chính nó nên luôn đúng 100%. Con số đáng tin là dòng thứ hai.
          </p>
        </div>
      </div>
    </SimFrame>
  );
};

export default KnnRegions;
