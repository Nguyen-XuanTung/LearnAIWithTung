import React, { useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  computeMatrixTransform,
  computeVectorOps,
  sampleGaussianHistogram,
  simulateGradientDescent1D,
} from './math/foundations';

export const VectorDotProductLab: React.FC = () => {
  const [ax, setAx] = useState(3);
  const [ay, setAy] = useState(1);
  const [bx, setBx] = useState(1);
  const [by, setBy] = useState(3);

  const res = computeVectorOps(ax, ay, bx, by);
  const toSvg = (x: number, y: number) => ({ cx: 140 + x * 22, cy: 140 - y * 22 });
  const pA = toSvg(ax, ay);
  const pB = toSvg(bx, by);
  const clampLabelX = (x: number) => Math.min(220, Math.max(12, x + 6));
  const clampLabelY = (y: number) => Math.min(266, Math.max(16, y - 4));

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Vector Operations và Cosine Similarity</h3>
        <button
          type="button"
          onClick={() => {
            setAx(3);
            setAy(1);
            setBx(1);
            setBy(3);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 280 280" className="w-full max-w-[280px] mx-auto rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="140" y1="12" x2="140" y2="268" stroke="#94a3b8" strokeDasharray="3 3" />
          <line x1="12" y1="140" x2="268" y2="140" stroke="#94a3b8" strokeDasharray="3 3" />
          <text x="262" y="135" fontSize="10" fill="#64748b">x</text>
          <text x="145" y="18" fontSize="10" fill="#64748b">y</text>
          <line x1="140" y1="140" x2={pA.cx} y2={pA.cy} stroke="#2563eb" strokeWidth="3" />
          <circle cx={pA.cx} cy={pA.cy} r="5" fill="#2563eb" />
          <text x={clampLabelX(pA.cx)} y={clampLabelY(pA.cy)} fontSize="11" fill="#2563eb">a({ax},{ay})</text>
          <line x1="140" y1="140" x2={pB.cx} y2={pB.cy} stroke="#16a34a" strokeWidth="3" />
          <circle cx={pB.cx} cy={pB.cy} r="5" fill="#16a34a" />
          <text x={clampLabelX(pB.cx)} y={clampLabelY(pB.cy)} fontSize="11" fill="#16a34a">b({bx},{by})</text>
        </svg>
        <div className="space-y-3 text-xs">
          <label className="block">a_x = {ax} <input type="range" min={-5} max={5} step={0.5} value={ax} onChange={(e) => setAx(Number(e.target.value))} className="w-full" /></label>
          <label className="block">a_y = {ay} <input type="range" min={-5} max={5} step={0.5} value={ay} onChange={(e) => setAy(Number(e.target.value))} className="w-full" /></label>
          <label className="block">b_x = {bx} <input type="range" min={-5} max={5} step={0.5} value={bx} onChange={(e) => setBx(Number(e.target.value))} className="w-full" /></label>
          <label className="block">b_y = {by} <input type="range" min={-5} max={5} step={0.5} value={by} onChange={(e) => setBy(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Dot product a . b = {res.dotProduct.toFixed(2)}</div>
            <div>||a|| = {res.normA.toFixed(3)}, ||b|| = {res.normB.toFixed(3)}</div>
            <div>
              Cosine similarity ={' '}
              {res.cosineSimilarity === null ? 'Không xác định (vector không)' : res.cosineSimilarity.toFixed(4)}
            </div>
            <div>
              Góc giữa hai vector ={' '}
              {res.angleDegrees === null ? 'Không xác định' : `${res.angleDegrees.toFixed(1)} độ`}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const MatrixTransformationLab: React.FC = () => {
  const [a, setA] = useState(1.2);
  const [b, setB] = useState(0.5);
  const [c, setC] = useState(0.0);
  const [d, setD] = useState(1.0);
  const res = computeMatrixTransform(a, b, c, d);
  const toSvg = (x: number, y: number) => `${140 + x * 35},${140 - y * 35}`;
  const pts = res.transformedUnitSquare.map(([x, y]) => toSvg(x, y)).join(' ');
  const isSingular = Math.abs(res.determinant) < 1e-6;

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Biến đổi tuyến tính 2x2 và Định thức</h3>
        <button
          type="button"
          onClick={() => {
            setA(1.2);
            setB(0.5);
            setC(0);
            setD(1);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 280 280" className="w-full max-w-[280px] mx-auto rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="140" y1="10" x2="140" y2="270" stroke="#94a3b8" strokeDasharray="3 3" />
          <line x1="10" y1="140" x2="270" y2="140" stroke="#94a3b8" strokeDasharray="3 3" />
          <text x="262" y="135" fontSize="10" fill="#64748b">x</text>
          <text x="145" y="18" fontSize="10" fill="#64748b">y</text>
          <rect x="140" y="105" width="35" height="35" fill="none" stroke="#94a3b8" strokeDasharray="2 2" />
          <polygon points={pts} fill="rgba(37,99,235,0.22)" stroke="#2563eb" strokeWidth="2" />
        </svg>
        <div className="space-y-2 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <label>a = {a} <input type="range" min={-2} max={2} step={0.1} value={a} onChange={(e) => setA(Number(e.target.value))} className="w-full" /></label>
            <label>b = {b} <input type="range" min={-2} max={2} step={0.1} value={b} onChange={(e) => setB(Number(e.target.value))} className="w-full" /></label>
            <label>c = {c} <input type="range" min={-2} max={2} step={0.1} value={c} onChange={(e) => setC(Number(e.target.value))} className="w-full" /></label>
            <label>d = {d} <input type="range" min={-2} max={2} step={0.1} value={d} onChange={(e) => setD(Number(e.target.value))} className="w-full" /></label>
          </div>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Determinant (tỷ lệ diện tích có dấu) = {res.determinant.toFixed(2)}</div>
            <div>Cột 1 mới: ({res.basisI[0].toFixed(1)}, {res.basisI[1].toFixed(1)})</div>
            <div>Cột 2 mới: ({res.basisJ[0].toFixed(1)}, {res.basisJ[1].toFixed(1)})</div>
            {isSingular && (
              <div className="text-[var(--danger)]">Ma trận suy biến (det = 0): không gian 2D bị sụp xuống đường thẳng/điểm!</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export const ProbabilitySamplingLab: React.FC = () => {
  const [mean, setMean] = useState(0);
  const [std, setStd] = useState(1);
  const [nSamples, setNSamples] = useState(200);
  const [seed, setSeed] = useState(42);

  const hist = sampleGaussianHistogram(mean, std, nSamples, seed);
  const maxCount = Math.max(1, ...hist.bins.map((b) => b.count));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">Lấy mẫu phân phối chuẩn (Gaussian Sampling)</h3>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => setSeed((s) => s + 1)}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
          >
            Đổi seed ({seed})
          </button>
          <button
            type="button"
            onClick={() => {
              setMean(0);
              setStd(1);
              setNSamples(200);
              setSeed(42);
            }}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
          </button>
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 320 185" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          {hist.bins.map((b, i) => {
            const h = (b.count / maxCount) * 125;
            return (
              <rect
                key={i}
                x={16 + i * 18}
                y={148 - h}
                width={15}
                height={h}
                fill="#2563eb"
                rx="2"
              />
            );
          })}
          <line x1="12" y1="148" x2="308" y2="148" stroke="#64748b" />
          <text x="16" y="165" fontSize="9" fill="#64748b">{hist.minVal.toFixed(1)}</text>
          <text x="150" y="165" fontSize="9" fill="#64748b" textAnchor="middle">{mean.toFixed(1)}</text>
          <text x="304" y="165" fontSize="9" fill="#64748b" textAnchor="end">{hist.maxVal.toFixed(1)}</text>
          <text x="160" y="178" fontSize="9" fill="#64748b" textAnchor="middle">Giá trị x</text>
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Mean (kỳ vọng lý thuyết) = {mean} <input type="range" min={-5} max={5} step={0.5} value={mean} onChange={(e) => setMean(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Std (độ lệch chuẩn) = {std} <input type="range" min={0.5} max={3} step={0.25} value={std} onChange={(e) => setStd(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Số mẫu n = {nSamples} <input type="range" min={20} max={1000} step={20} value={nSamples} onChange={(e) => setNSamples(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Sample Mean = {hist.sampleMean.toFixed(3)}</div>
            <div>Sample Std (ddof=1) = {hist.sampleStd.toFixed(3)}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const GradientDescent1DLab: React.FC = () => {
  const [x0, setX0] = useState(-4);
  const [lr, setLr] = useState(0.2);
  const [steps, setSteps] = useState(12);
  const traj = simulateGradientDescent1D(x0, lr, steps);
  const last = traj[traj.length - 1];
  const anyDiverged = traj.some((p) => p.diverged);

  const toX = (x: number) => Math.max(12, Math.min(308, 160 + x * 18));
  const toY = (fx: number) => Math.max(12, 160 - Math.min(fx, 45) * 3.2);
  const curvePts = Array.from({ length: 61 }, (_, i) => {
    const xv = -6 + i * 0.2;
    return `${toX(xv)},${toY((xv - 2) ** 2 + 1)}`;
  }).join(' ');

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Gradient Descent trên f(x) = (x - 2)^2 + 1</h3>
        <button
          type="button"
          onClick={() => {
            setX0(-4);
            setLr(0.2);
            setSteps(12);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 320 185" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="12" y1="162" x2="308" y2="162" stroke="#cbd5e1" />
          <polyline fill="none" stroke="#94a3b8" strokeWidth="2" points={curvePts} />
          <polyline
            fill="none"
            stroke="#dc2626"
            strokeWidth="1.5"
            points={traj.map((p) => `${toX(p.x)},${toY(p.fx)}`).join(' ')}
          />
          {traj.map((p) => (
            <circle key={p.step} cx={toX(p.x)} cy={toY(p.fx)} r={p.step === last.step ? 5 : 3} fill="#dc2626" />
          ))}
          <text x="160" y="177" fontSize="9" fill="#64748b" textAnchor="middle">x (cực tiểu tại x* = 2)</text>
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Điểm khởi tạo x0 = {x0} <input type="range" min={-5} max={8} step={0.5} value={x0} onChange={(e) => setX0(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Learning rate eta = {lr} <input type="range" min={0.05} max={1.05} step={0.05} value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Số bước = {steps} <input type="range" min={1} max={25} step={1} value={steps} onChange={(e) => setSteps(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Bước cuối ({last.step}): x = {last.x.toFixed(4)}</div>
            <div>f(x) = {last.fx.toFixed(4)} (tối ưu tại x = 2, f = 1)</div>
            <div>f&apos;(x) = {last.grad.toFixed(4)}</div>
            {anyDiverged && (
              <div className="text-[var(--danger)]">Cảnh báo: eta &gt;= 1.0 khiến bước nhảy phân kỳ (vượt giới hạn)!</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
