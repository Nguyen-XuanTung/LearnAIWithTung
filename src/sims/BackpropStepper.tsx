import React, { useState } from 'react';
import { twoLayerStep } from './math/backprop';
import { SimFrame, Slider, fmtShort } from './ui';
import type { SimProps } from './registry';

const X = 2;
const Y = 7;
const LR = 0.01;

/**
 * Stages: 0 nothing computed, 1-4 forward (z, h, yHat, L), 5-9 backward
 * (dL/dyHat, dL/dw2, dL/dh, through ReLU, dL/dw1).
 */
const STAGE_TEXT = [
  'Bấm "Bước tiếp" để chạy xuôi từ trái sang phải.',
  'z = w₁ · x',
  'h = ReLU(z) = max(0, z)',
  'ŷ = w₂ · h',
  'L = (ŷ − y)²',
  'Bắt đầu chạy ngược: ∂L/∂ŷ = 2(ŷ − y)',
  '∂L/∂w₂ = ∂L/∂ŷ · h',
  '∂L/∂h = ∂L/∂ŷ · w₂',
  'Qua ReLU: nhân với 1 nếu z > 0, với 0 nếu z ≤ 0',
  '∂L/∂w₁ = ∂L/∂z · x. Đã có đủ gradient, có thể cập nhật trọng số.',
];

const n = (v: number) => fmtShort(v, 3);

function Node({
  x,
  y,
  title,
  value,
  grad,
  showValue,
  showGrad,
  active,
}: {
  x: number;
  y: number;
  title: string;
  value: number;
  grad?: number;
  showValue: boolean;
  showGrad: boolean;
  active: boolean;
}) {
  return (
    <g>
      <rect
        x={x - 28}
        y={y - 24}
        width="56"
        height="48"
        rx="10"
        fill="var(--chart-surface)"
        stroke={active ? 'var(--accent)' : 'var(--border-strong)'}
        strokeWidth={active ? 2.5 : 1.2}
      />
      <text className="bp-t" x={x} y={y - 6} textAnchor="middle" fontSize="11" fill="var(--text-muted)">
        {title}
      </text>
      <text className="bp-v" x={x} y={y + 12} textAnchor="middle" fontSize="14" fontWeight="650" fill="var(--text-primary)">
        {showValue ? n(value) : '?'}
      </text>
      {grad !== undefined && (
        <text className="bp-g" x={x} y={y + 42} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={showGrad ? 'var(--data-2)' : 'transparent'}>
          {showGrad ? `∂L = ${n(grad)}` : '.'}
        </text>
      )}
    </g>
  );
}

const BackpropStepper: React.FC<SimProps> = () => {
  const [w1, setW1] = useState(0.5);
  const [w2, setW2] = useState(3);
  const [stage, setStage] = useState(0);
  const [history, setHistory] = useState<number[]>([]);

  const s = twoLayerStep(X, Y, w1, w2);
  const fwd = (k: number) => stage >= k;

  const changeWeights = (a: number, b: number) => {
    setW1(a);
    setW2(b);
    setStage(0);
  };

  const update = () => {
    setHistory((h) => [...h, s.loss].slice(-30));
    setW1(Number((w1 - LR * s.dLdw1).toFixed(6)));
    setW2(Number((w2 - LR * s.dLdw2).toFixed(6)));
    setStage(9);
  };

  const losses = [...history, s.loss];
  const maxLoss = Math.max(...losses, 1);
  const spark = losses
    .map((l, i) => `${i === 0 ? 'M' : 'L'}${(i / Math.max(1, losses.length - 1)) * 200} ${54 - (l / maxLoss) * 50}`)
    .join('');

  const yRow = 50;
  // Compact enough that all five nodes fit a 390px phone without scrolling.
  const xs = [32, 104, 176, 248, 320];

  return (
    <SimFrame caption="Mạng z = w₁x, h = ReLU(z), ŷ = w₂h với x = 2, y = 7. Số màu cam dưới mỗi ô là gradient của L theo đại lượng đó, chỉ hiện ra khi lượt chạy ngược đi tới.">
      <div className="sim-controls mb-3">
        <Slider label="Trọng số w₁" value={w1} min={-1} max={2} step={0.1} onChange={(v) => changeWeights(v, w2)} display={n(w1)} />
        <Slider label="Trọng số w₂" value={w2} min={-1} max={5} step={0.1} onChange={(v) => changeWeights(w1, v)} display={n(w2)} />
      </div>

      <div>
        <svg viewBox="0 0 352 104" className="mx-auto block w-full max-w-[32rem]" role="img" aria-label="Sơ đồ mạng hai tầng với giá trị chạy xuôi và gradient chạy ngược">
          {xs.slice(0, 4).map((x, i) => (
            <g key={i}>
              <line x1={x + 28} x2={xs[i + 1] - 28} y1={yRow} y2={yRow} stroke="var(--border-strong)" strokeWidth="1.5" />
              <polygon points={`${xs[i + 1] - 28},${yRow} ${xs[i + 1] - 34},${yRow - 3.5} ${xs[i + 1] - 34},${yRow + 3.5}`} fill="var(--border-strong)" />
            </g>
          ))}
          <text x={(xs[0] + xs[1]) / 2} className="bp-e" y={yRow - 31} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
            × w₁
          </text>
          <text x={(xs[1] + xs[2]) / 2} className="bp-e" y={yRow - 31} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
            ReLU
          </text>
          <text x={(xs[2] + xs[3]) / 2} className="bp-e" y={yRow - 31} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
            × w₂
          </text>
          <text x={(xs[3] + xs[4]) / 2} className="bp-e" y={yRow - 31} textAnchor="middle" fontSize="11" fill="var(--text-secondary)">
            (ŷ − 7)²
          </text>
          <Node x={xs[0]} y={yRow} title="x" value={X} showValue showGrad={false} active={false} />
          <Node x={xs[1]} y={yRow} title="z" value={s.z} grad={s.dLdz} showValue={fwd(1)} showGrad={fwd(8)} active={stage === 1 || stage === 8} />
          <Node x={xs[2]} y={yRow} title="h" value={s.h} grad={s.dLdh} showValue={fwd(2)} showGrad={fwd(7)} active={stage === 2 || stage === 7} />
          <Node x={xs[3]} y={yRow} title="ŷ" value={s.yHat} grad={s.dLdyHat} showValue={fwd(3)} showGrad={fwd(5)} active={stage === 3 || stage === 5} />
          <Node x={xs[4]} y={yRow} title="L" value={s.loss} showValue={fwd(4)} showGrad={false} active={stage === 4} />
        </svg>
      </div>

      <div className="mt-2 grid gap-3 sm:grid-cols-2">
        <div className="rounded-lg bg-[var(--bg-subtle)] px-3 py-2.5 text-[0.85rem]">
          <p className="m-0 font-semibold">
            Bước {stage}/9
          </p>
          <p className="m-0 mt-1 text-[var(--text-secondary)]">{STAGE_TEXT[stage]}</p>
        </div>
        <div className="rounded-lg border border-[var(--border-color)] px-3 py-2.5 text-[0.85rem] sim-num">
          <p className="m-0">
            ∂L/∂w₁ = <strong className={fwd(9) ? 'text-[var(--data-2)]' : 'text-[var(--text-muted)]'}>{fwd(9) ? n(s.dLdw1) : '?'}</strong>
          </p>
          <p className="m-0 mt-0.5">
            ∂L/∂w₂ = <strong className={fwd(6) ? 'text-[var(--data-2)]' : 'text-[var(--text-muted)]'}>{fwd(6) ? n(s.dLdw2) : '?'}</strong>
          </p>
          {fwd(9) && s.reluGate === 0 && (
            <p className="m-0 mt-1 text-[var(--danger)]">z ≤ 0 nên ReLU chặn gradient: neuron đã chết, cập nhật không thay đổi gì.</p>
          )}
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button type="button" className="sim-btn" onClick={() => setStage((v) => Math.max(0, v - 1))} disabled={stage === 0}>
          Lùi lại
        </button>
        <button type="button" className="sim-btn primary" onClick={() => setStage((v) => Math.min(9, v + 1))} disabled={stage === 9}>
          Bước tiếp
        </button>
        <button type="button" className="sim-btn" onClick={() => setStage(9)} disabled={stage === 9}>
          Chạy hết
        </button>
        <button type="button" className="sim-btn" onClick={update} disabled={stage < 9}>
          Cập nhật trọng số (η = 0,01)
        </button>
        <button
          type="button"
          className="sim-btn"
          onClick={() => {
            setHistory([]);
            changeWeights(0.5, 3);
          }}
        >
          Đặt lại
        </button>
      </div>

      {history.length > 0 && (
        <div className="mt-3 flex items-center gap-3">
          <svg viewBox="0 0 200 56" className="h-14 w-48 shrink-0" role="img" aria-label="Sai số sau mỗi lần cập nhật">
            <path d={spark} fill="none" stroke="var(--data-1)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
          </svg>
          <p className="m-0 text-[0.82rem] text-[var(--text-secondary)] sim-num">
            Sai số qua {history.length} lần cập nhật: {n(history[0])} → {n(s.loss)}
          </p>
        </div>
      )}
    </SimFrame>
  );
};

export default BackpropStepper;
