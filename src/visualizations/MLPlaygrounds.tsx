import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  computeConfusionMetrics,
  computeKMeansInertia,
  computePca2D,
  computeRocPrCurves,
  entropyImpurity,
  fitLinearRegression1D,
  fitPolynomialRidge1D,
  giniImpurity,
  predictKnn2DWithNeighbors,
  runDbscan2D,
  runKMeansStep,
  sigmoid,
  solveSvm2D,
  type LabeledPoint2D,
  type LinearRegressionPoint,
  type Svm2DPoint,
} from './math/ml';

const DEFAULT_LR_PTS: LinearRegressionPoint[] = [
  { x: 1, y: 2.1 },
  { x: 2, y: 3.8 },
  { x: 3, y: 5.2 },
  { x: 4, y: 6.9 },
  { x: 5, y: 8.7 },
  { x: 6, y: 10.4 },
];

const POLY_TRAIN_PTS: LinearRegressionPoint[] = [
  { x: -1.0, y: 1.15 },
  { x: -0.72, y: 0.42 },
  { x: -0.42, y: 0.28 },
  { x: -0.12, y: -0.08 },
  { x: 0.15, y: 0.14 },
  { x: 0.45, y: 0.12 },
  { x: 0.75, y: 0.72 },
  { x: 1.0, y: 0.88 },
];

const POLY_VAL_PTS: LinearRegressionPoint[] = [
  { x: -0.86, y: 0.74 },
  { x: -0.28, y: 0.08 },
  { x: 0.28, y: 0.08 },
  { x: 0.88, y: 0.77 },
];

const LOGISTIC_SAMPLES = [
  { x: -2.0, y: 0 },
  { x: -1.0, y: 0 },
  { x: -0.2, y: 0 },
  { x: 0.3, y: 1 },
  { x: 1.1, y: 1 },
  { x: 2.2, y: 1 },
];

const KNN_TRAIN: LabeledPoint2D[] = [
  { x1: 1, x2: 1.5, label: 0 },
  { x1: 2, x2: 1.2, label: 0 },
  { x1: 1.8, x2: 2.5, label: 0 },
  { x1: 4, x2: 3.8, label: 1 },
  { x1: 4.5, x2: 4.2, label: 1 },
  { x1: 3.6, x2: 4.5, label: 1 },
  { x1: 2.9, x2: 2.8, label: 1 },
];

const TREE_DATA = [
  { x: 1, y: 0 },
  { x: 2, y: 0 },
  { x: 3, y: 0 },
  { x: 4, y: 1 },
  { x: 5, y: 0 },
  { x: 6, y: 1 },
  { x: 7, y: 1 },
  { x: 8, y: 1 },
];

const SVM_POINTS: Svm2DPoint[] = [
  { x1: 1.0, x2: 1.0, y: -1 },
  { x1: 1.4, x2: 2.0, y: -1 },
  { x1: 2.0, x2: 1.2, y: -1 },
  { x1: 2.3, x2: 2.4, y: -1 },
  { x1: 3.6, x2: 3.4, y: 1 },
  { x1: 4.0, x2: 4.4, y: 1 },
  { x1: 4.4, x2: 3.6, y: 1 },
  { x1: 4.8, x2: 4.8, y: 1 },
];

const EVAL_Y_TRUE = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
const EVAL_Y_PROB = [0.92, 0.78, 0.56, 0.34, 0.71, 0.48, 0.42, 0.29, 0.15, 0.08];

const KMEANS_PTS: [number, number][] = [
  [1.0, 1.2],
  [1.4, 1.6],
  [1.8, 1.0],
  [4.2, 4.0],
  [4.7, 4.5],
  [4.0, 4.8],
];

const KMEANS_INIT: [number, number][] = [
  [1.0, 4.0],
  [4.5, 1.5],
];

const DBSCAN_PTS: [number, number][] = [
  [1.0, 1.0],
  [1.2, 1.3],
  [1.5, 1.1],
  [1.3, 1.6],
  [4.0, 4.0],
  [4.3, 4.2],
  [4.1, 4.5],
  [2.6, 4.8],
];

const CLUSTER_COLORS = ['#2563eb', '#16a34a', '#ea580c', '#9333ea', '#0d9488'];

export const LinearRegressionLab: React.FC = () => {
  const [slope, setSlope] = useState(1.65);
  const [intercept, setIntercept] = useState(0.4);
  const ols = useMemo(() => fitLinearRegression1D(DEFAULT_LR_PTS), []);

  const currentMse =
    DEFAULT_LR_PTS.reduce((s, p) => s + (p.y - (slope * p.x + intercept)) ** 2, 0) /
    DEFAULT_LR_PTS.length;
  const toX = (x: number) => 25 + x * 38;
  const toY = (y: number) => 165 - y * 13;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">Linear Regression: Khớp đường thẳng và OLS</h3>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => {
              setSlope(Number(ols.w.toFixed(2)));
              setIntercept(Number(ols.b.toFixed(2)));
            }}
            className="rounded bg-[var(--accent)] px-2.5 py-1 text-xs font-medium text-white"
          >
            Dùng nghiệm OLS tối ưu
          </button>
          <button
            type="button"
            onClick={() => {
              setSlope(1.65);
              setIntercept(0.4);
            }}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
          </button>
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 300 190" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="25" y1="165" x2="290" y2="165" stroke="#94a3b8" />
          <line x1="25" y1="15" x2="25" y2="165" stroke="#94a3b8" />
          <line x1={toX(0)} y1={toY(intercept)} x2={toX(7)} y2={toY(slope * 7 + intercept)} stroke="#2563eb" strokeWidth="2.5" />
          {DEFAULT_LR_PTS.map((p, i) => (
            <g key={i}>
              <line x1={toX(p.x)} y1={toY(p.y)} x2={toX(p.x)} y2={toY(slope * p.x + intercept)} stroke="#dc2626" strokeDasharray="3 2" />
              <circle cx={toX(p.x)} cy={toY(p.y)} r="4.5" fill="#0f172a" />
            </g>
          ))}
          <text x="155" y="182" fontSize="9" fill="#64748b" textAnchor="middle">x</text>
          <text x="14" y="90" fontSize="9" fill="#64748b">y</text>
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Hệ số góc w = {slope.toFixed(2)} <input type="range" min={0} max={3} step={0.05} value={slope} onChange={(e) => setSlope(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Hệ số chặn b = {intercept.toFixed(2)} <input type="range" min={-3} max={5} step={0.1} value={intercept} onChange={(e) => setIntercept(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>MSE hiện tại = {currentMse.toFixed(4)}</div>
            <div>Nghiệm OLS: w* = {ols.w.toFixed(4)}, b* = {ols.b.toFixed(4)}</div>
            <div>MSE tối thiểu (OLS) = {ols.mse.toFixed(4)}, R^2 = {ols.r2.toFixed(4)}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const PolynomialOverfittingLab: React.FC = () => {
  const [degree, setDegree] = useState(2);
  const { coeffs, trainMse } = useMemo(
    () => fitPolynomialRidge1D(POLY_TRAIN_PTS, degree, 1e-6),
    [degree],
  );
  const valMse =
    POLY_VAL_PTS.reduce((s, p) => {
      const pred = coeffs.reduce((acc, c, k) => acc + c * p.x ** k, 0);
      return s + (p.y - pred) ** 2;
    }, 0) / POLY_VAL_PTS.length;

  const toX = (x: number) => 150 + x * 110;
  const toY = (y: number) => 135 - y * 70;
  const curve = Array.from({ length: 51 }, (_, i) => {
    const xv = -1.05 + i * 0.042;
    const yv = coeffs.reduce((acc, c, k) => acc + c * xv ** k, 0);
    return `${toX(xv)},${Math.max(8, Math.min(172, toY(yv)))}`;
  }).join(' ');

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Polynomial Regression: Độ phức tạp và Overfitting</h3>
        <button type="button" onClick={() => setDegree(2)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại (Bậc 2)
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 300 185" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="25" y1="135" x2="275" y2="135" stroke="#cbd5e1" strokeDasharray="3 3" />
          <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={curve} />
          {POLY_TRAIN_PTS.map((p, i) => (
            <circle key={`t-${i}`} cx={toX(p.x)} cy={toY(p.y)} r="4" fill="#0f172a" />
          ))}
          {POLY_VAL_PTS.map((p, i) => (
            <circle key={`v-${i}`} cx={toX(p.x)} cy={toY(p.y)} r="4" fill="#16a34a" />
          ))}
          <text x="150" y="178" fontSize="9" fill="#64748b" textAnchor="middle">x (đen: Train, xanh: Validation)</text>
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Bậc đa thức d = {degree} <input type="range" min={1} max={7} step={1} value={degree} onChange={(e) => setDegree(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Train MSE (đen) = {trainMse.toFixed(5)}</div>
            <div>Validation MSE (xanh) = {valMse.toFixed(5)}</div>
            <div>
              Trạng thái:{' '}
              {degree === 1
                ? 'Underfitting (bias cao)'
                : degree >= 5
                  ? 'Overfitting (phương sai cao)'
                  : 'Cân bằng tốt'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const LogisticThresholdLab: React.FC = () => {
  const [threshold, setThreshold] = useState(0.5);
  const [weight, setWeight] = useState(1.8);
  const probs = LOGISTIC_SAMPLES.map((s) => sigmoid(weight * s.x));
  const metrics = computeConfusionMetrics(
    LOGISTIC_SAMPLES.map((s) => s.y),
    probs,
    threshold,
  );

  const curvePts = Array.from({ length: 41 }, (_, i) => {
    const xv = -3 + i * 0.15;
    const p = sigmoid(weight * xv);
    return `${150 + xv * 40},${150 - p * 120}`;
  }).join(' ');

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Sigmoid và Ngưỡng phân loại Logistic Regression</h3>
        <button
          type="button"
          onClick={() => {
            setThreshold(0.5);
            setWeight(1.8);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 300 175" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="20" y1="150" x2="280" y2="150" stroke="#94a3b8" />
          <line x1="20" y1={150 - threshold * 120} x2="280" y2={150 - threshold * 120} stroke="#dc2626" strokeDasharray="4 3" />
          <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={curvePts} />
          {LOGISTIC_SAMPLES.map((s, i) => (
            <circle key={i} cx={150 + s.x * 40} cy={150 - s.y * 120} r="4.5" fill={s.y === 1 ? '#16a34a' : '#475569'} />
          ))}
          <text x="150" y="168" fontSize="9" fill="#64748b" textAnchor="middle">x (đỏ nét đứt: ngưỡng P = {threshold.toFixed(2)})</text>
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Trọng số w = {weight.toFixed(1)} <input type="range" min={0.5} max={4} step={0.1} value={weight} onChange={(e) => setWeight(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Ngưỡng quyết định = {threshold.toFixed(2)} <input type="range" min={0.1} max={0.9} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Accuracy = {(metrics.accuracy * 100).toFixed(1)}% | F1 = {metrics.f1.toFixed(3)}</div>
            <div>Precision = {metrics.precision.toFixed(3)} | Recall = {metrics.recall.toFixed(3)}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const KnnBoundaryLab: React.FC = () => {
  const [k, setK] = useState(3);
  const [metric, setMetric] = useState<'euclidean' | 'manhattan'>('euclidean');
  const [qx, setQx] = useState(2.6);
  const [qy, setQy] = useState(2.6);
  const { label: pred, neighbors } = predictKnn2DWithNeighbors(KNN_TRAIN, qx, qy, k, metric);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">KNN: Khoảng cách và Bầu chọn láng giềng</h3>
        <button
          type="button"
          onClick={() => {
            setK(3);
            setMetric('euclidean');
            setQx(2.6);
            setQy(2.6);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          {neighbors.map((nb, i) => (
            <line
              key={`nb-${i}`}
              x1={qx * 40}
              y1={220 - qy * 40}
              x2={nb.x1 * 40}
              y2={220 - nb.x2 * 40}
              stroke="#16a34a"
              strokeDasharray="3 2"
              strokeWidth="1.5"
            />
          ))}
          {KNN_TRAIN.map((pt, i) => (
            <circle key={i} cx={pt.x1 * 40} cy={220 - pt.x2 * 40} r="6" fill={pt.label === 1 ? '#2563eb' : '#ea580c'} />
          ))}
          <circle cx={qx * 40} cy={220 - qy * 40} r="7" fill="none" stroke="#16a34a" strokeWidth="3" />
          <text x="120" y="234" fontSize="9" fill="#64748b" textAnchor="middle">Cam: Lớp 0 | Xanh dương: Lớp 1 | Xanh lá: Truy vấn</text>
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Số láng giềng K = {k} <input type="range" min={1} max={7} step={2} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Truy vấn x1 = {qx.toFixed(1)} <input type="range" min={0.5} max={5} step={0.1} value={qx} onChange={(e) => setQx(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Truy vấn x2 = {qy.toFixed(1)} <input type="range" min={0.5} max={5} step={0.1} value={qy} onChange={(e) => setQy(Number(e.target.value))} className="w-full" /></label>
          <div className="flex gap-2">
            {(['euclidean', 'manhattan'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMetric(m)}
                className={`rounded border px-2 py-1 ${metric === m ? 'bg-[var(--accent)] text-white' : ''}`}
              >
                {m}
              </button>
            ))}
          </div>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
            Dự đoán cho điểm xanh lá: Lớp {pred} (từ {k} láng giềng gần nhất)
          </div>
        </div>
      </div>
    </div>
  );
};

export const DecisionTreeSplitLab: React.FC = () => {
  const [split, setSplit] = useState(4.5);
  const left = TREE_DATA.filter((d) => d.x <= split);
  const right = TREE_DATA.filter((d) => d.x > split);
  const count = (arr: typeof TREE_DATA) => [
    arr.filter((d) => d.y === 0).length,
    arr.filter((d) => d.y === 1).length,
  ];
  const rootCounts = count(TREE_DATA);
  const lCounts = count(left);
  const rCounts = count(right);
  const gRoot = giniImpurity(rootCounts);
  const gWeighted =
    (left.length / TREE_DATA.length) * giniImpurity(lCounts) +
    (right.length / TREE_DATA.length) * giniImpurity(rCounts);
  const eRoot = entropyImpurity(rootCounts);
  const eWeighted =
    (left.length / TREE_DATA.length) * entropyImpurity(lCounts) +
    (right.length / TREE_DATA.length) * entropyImpurity(rCounts);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Decision Tree: Tính Gini và Information Gain</h3>
        <button type="button" onClick={() => setSplit(4.5)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <svg viewBox="0 0 320 68" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
        <line x1="20" y1="36" x2="300" y2="36" stroke="#cbd5e1" />
        <line x1={20 + split * 30} y1="8" x2={20 + split * 30} y2="58" stroke="#dc2626" strokeDasharray="4 2" strokeWidth="2" />
        {TREE_DATA.map((pt) => (
          <g key={pt.x}>
            <circle cx={20 + pt.x * 30} cy="36" r="6" fill={pt.y === 1 ? '#2563eb' : '#ea580c'} />
            <text x={20 + pt.x * 30} y="56" fontSize="9" fill="#64748b" textAnchor="middle">{pt.x}</text>
          </g>
        ))}
      </svg>
      <label className="block text-xs">Ngưỡng chia x &lt;= {split.toFixed(1)} <input type="range" min={1.5} max={7.5} step={1} value={split} onChange={(e) => setSplit(Number(e.target.value))} className="w-full" /></label>
      <div className="grid gap-3 sm:grid-cols-3 text-xs font-mono">
        <div className="rounded bg-[var(--bg-subtle)] p-3">Nhánh trái ({left.length} mẫu): Lớp 0={lCounts[0]}, Lớp 1={lCounts[1]}<br />Gini={giniImpurity(lCounts).toFixed(3)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-3">Nhánh phải ({right.length} mẫu): Lớp 0={rCounts[0]}, Lớp 1={rCounts[1]}<br />Gini={giniImpurity(rCounts).toFixed(3)}</div>
        <div className="rounded bg-[var(--accent-soft)] p-3">Gini Gain = {(gRoot - gWeighted).toFixed(4)}<br />Info Gain = {(eRoot - eWeighted).toFixed(4)}</div>
      </div>
    </div>
  );
};

export const BaggingVarianceLab: React.FC = () => {
  const [nTrees, setNTrees] = useState(10);
  const [corr, setCorr] = useState(0.25);
  const baseVariance = 0.36;
  const ensembleVariance = corr * baseVariance + ((1 - corr) / nTrees) * baseVariance;

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Bagging & Random Forest: Giảm phương sai theo số cây B</h3>
        <button
          type="button"
          onClick={() => {
            setNTrees(10);
            setCorr(0.25);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <p className="text-[var(--text-secondary)] m-0">
        Công thức: Var = rho * sigma^2 + ((1 - rho) / B) * sigma^2 với sigma^2 = {baseVariance}.
      </p>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">Số cây B = {nTrees} <input type="range" min={1} max={100} step={1} value={nTrees} onChange={(e) => setNTrees(Number(e.target.value))} className="w-full" /></label>
        <label className="block">Tương quan cặp cây rho = {corr.toFixed(2)} <input type="range" min={0} max={0.9} step={0.05} value={corr} onChange={(e) => setCorr(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>Phương sai 1 cây đơn lẻ = {baseVariance.toFixed(4)}</div>
        <div>Phương sai tổ hợp ({nTrees} cây, rho={corr.toFixed(2)}) = {ensembleVariance.toFixed(4)}</div>
        <div>Giới hạn khi B rất lớn (rho * sigma^2) = {(corr * baseVariance).toFixed(4)}</div>
      </div>
    </div>
  );
};

export const SvmMarginKernelLab: React.FC = () => {
  const [kernel, setKernel] = useState<'linear' | 'rbf'>('linear');
  const [cParam, setCParam] = useState(1.0);
  const [gamma, setGamma] = useState(0.5);

  const svm = useMemo(() => solveSvm2D(SVM_POINTS, cParam, kernel, gamma), [cParam, kernel, gamma]);
  const toX = (x: number) => 10 + x * 38;
  const toY = (y: number) => 220 - y * 38;

  const gridCells = useMemo(() => {
    const cells: { x: number; y: number; score: number }[] = [];
    const step = 0.3;
    for (let x1 = 0.3; x1 <= 5.5; x1 += step) {
      for (let x2 = 0.3; x2 <= 5.5; x2 += step) {
        cells.push({ x: x1, y: x2, score: svm.predictScore(x1, x2) });
      }
    }
    return cells;
  }, [svm]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">SVM 2D thật: Lề, Vector hỗ trợ, C và Gamma</h3>
        <button
          type="button"
          onClick={() => {
            setKernel('linear');
            setCParam(1.0);
            setGamma(0.5);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          {gridCells.map((cell, idx) => (
            <rect
              key={idx}
              x={toX(cell.x) - 5.5}
              y={toY(cell.y) - 5.5}
              width="11"
              height="11"
              fill={cell.score >= 0 ? 'rgba(37,99,235,0.14)' : 'rgba(234,88,12,0.14)'}
            />
          ))}
          {SVM_POINTS.map((pt, idx) => {
            const isSv = svm.supportVectorIndices.includes(idx);
            return (
              <g key={idx}>
                {isSv && <circle cx={toX(pt.x1)} cy={toY(pt.x2)} r="8.5" fill="none" stroke="#0f172a" strokeWidth="1.5" />}
                <circle cx={toX(pt.x1)} cy={toY(pt.x2)} r="5" fill={pt.y === 1 ? '#2563eb' : '#ea580c'} />
              </g>
            );
          })}
          <text x="120" y="233" fontSize="9" fill="#64748b" textAnchor="middle">Viền đen: Support Vectors ({svm.supportVectorIndices.length})</text>
        </svg>
        <div className="space-y-2">
          <div className="flex gap-2">
            {(['linear', 'rbf'] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setKernel(k)}
                className={`rounded border px-2.5 py-1 font-medium ${kernel === k ? 'bg-[var(--accent)] text-white' : ''}`}
              >
                Kernel: {k.toUpperCase()}
              </button>
            ))}
          </div>
          <label className="block">C = {cParam.toFixed(1)} <input type="range" min={0.1} max={10} step={0.3} value={cParam} onChange={(e) => setCParam(Number(e.target.value))} className="w-full" /></label>
          <label className="block">gamma (cho RBF) = {gamma.toFixed(2)} <input type="range" min={0.1} max={4} step={0.1} value={gamma} disabled={kernel === 'linear'} onChange={(e) => setGamma(Number(e.target.value))} className="w-full disabled:opacity-40" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Số Support Vector = {svm.supportVectorIndices.length} / {SVM_POINTS.length}</div>
            <div>Train Accuracy = {(svm.accuracy * 100).toFixed(1)}%</div>
            {svm.marginWidth !== null ? (
              <div>Độ rộng lề 2/||w||_2 = {svm.marginWidth.toFixed(3)}</div>
            ) : (
              <div>RBF bán kính ảnh hưởng ~ {(1 / Math.sqrt(2 * gamma)).toFixed(3)}</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export const ConfusionMatrixMetricsLab: React.FC = () => {
  const [th, setTh] = useState(0.5);
  const m = computeConfusionMetrics(EVAL_Y_TRUE, EVAL_Y_PROB, th);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Confusion Matrix và chỉ số đánh giá theo ngưỡng</h3>
        <button type="button" onClick={() => setTh(0.5)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <label className="block">Ngưỡng quyết định = {th.toFixed(2)} <input type="range" min={0.1} max={0.9} step={0.05} value={th} onChange={(e) => setTh(Number(e.target.value))} className="w-full" /></label>
      <div className="grid grid-cols-2 gap-2 max-w-xs font-mono text-center">
        <div className="rounded bg-[var(--success-soft)] p-2">TP: {m.tp}</div>
        <div className="rounded bg-[var(--danger-soft)] p-2">FP: {m.fp}</div>
        <div className="rounded bg-[var(--warning-soft)] p-2">FN: {m.fn}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2">TN: {m.tn}</div>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
        Accuracy={m.accuracy.toFixed(2)} | Precision={m.precision.toFixed(2)} | Recall={m.recall.toFixed(2)} | F1={m.f1.toFixed(2)}
      </div>
    </div>
  );
};

export const RocPrExplorerLab: React.FC = () => {
  const [th, setTh] = useState(0.5);
  const m = computeConfusionMetrics(EVAL_Y_TRUE, EVAL_Y_PROB, th);
  const curves = useMemo(() => computeRocPrCurves(EVAL_Y_TRUE, EVAL_Y_PROB), []);

  const rocPoly = curves.rocPoints.map((p) => `${28 + p.fpr * 180},${155 - p.tpr * 135}`).join(' ');
  const prPoly = curves.prPoints.map((p) => `${28 + p.recall * 180},${155 - p.precision * 135}`).join(' ');

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Đường cong ROC và Precision-Recall theo ngưỡng</h3>
        <button type="button" onClick={() => setTh(0.5)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <svg viewBox="0 0 230 180" className="w-full max-w-[230px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="28" y1="155" x2="208" y2="155" stroke="#94a3b8" />
          <line x1="28" y1="20" x2="28" y2="155" stroke="#94a3b8" />
          <line x1="28" y1="155" x2="208" y2="20" stroke="#cbd5e1" strokeDasharray="3 3" />
          <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={rocPoly} />
          <circle cx={28 + m.fpr * 180} cy={155 - m.recall * 135} r="5" fill="#dc2626" />
          <text x="118" y="172" fontSize="9" fill="#64748b" textAnchor="middle">FPR (ROC-AUC = {curves.rocAuc.toFixed(3)})</text>
          <text x="12" y="88" fontSize="9" fill="#64748b">TPR</text>
        </svg>
        <svg viewBox="0 0 230 180" className="w-full max-w-[230px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="28" y1="155" x2="208" y2="155" stroke="#94a3b8" />
          <line x1="28" y1="20" x2="28" y2="155" stroke="#94a3b8" />
          <polyline fill="none" stroke="#16a34a" strokeWidth="2.5" points={prPoly} />
          <circle cx={28 + m.recall * 180} cy={155 - m.precision * 135} r="5" fill="#dc2626" />
          <text x="118" y="172" fontSize="9" fill="#64748b" textAnchor="middle">Recall (PR-AUC = {curves.prAuc.toFixed(3)})</text>
          <text x="10" y="88" fontSize="9" fill="#64748b">Prec</text>
        </svg>
      </div>
      <label className="block">Ngưỡng t = {th.toFixed(2)} <input type="range" min={0.05} max={0.95} step={0.05} value={th} onChange={(e) => setTh(Number(e.target.value))} className="w-full" /></label>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
        TPR (Recall) = {m.recall.toFixed(2)} | FPR = {m.fpr.toFixed(2)} | Precision = {m.precision.toFixed(2)}
      </div>
    </div>
  );
};

export const KMeansStepperLab: React.FC = () => {
  const [centroids, setCentroids] = useState<[number, number][]>(KMEANS_INIT);
  const [stepCount, setStepCount] = useState(0);
  const currentState = useMemo(() => computeKMeansInertia(KMEANS_PTS, centroids), [centroids]);
  const nextStep = useMemo(() => runKMeansStep(KMEANS_PTS, centroids), [centroids]);
  const converged = nextStep.centroids.every(
    (c, idx) => Math.hypot(c[0] - centroids[idx][0], c[1] - centroids[idx][1]) < 1e-6,
  );

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">K-Means từng vòng lặp (Step {stepCount})</h3>
        <div className="flex gap-2">
          <button
            type="button"
            disabled={converged}
            onClick={() => {
              setCentroids(nextStep.centroids);
              setStepCount((s) => s + 1);
            }}
            className="rounded bg-[var(--accent)] px-3 py-1 font-semibold text-white disabled:opacity-50"
          >
            {converged ? 'Đã hội tụ' : 'Chạy 1 bước cập nhật'}
          </button>
          <button
            type="button"
            onClick={() => {
              setCentroids(KMEANS_INIT);
              setStepCount(0);
            }}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
          </button>
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          {KMEANS_PTS.map(([x, y], i) => (
            <circle key={i} cx={x * 40} cy={220 - y * 40} r="5" fill={currentState.assignments[i] === 0 ? '#2563eb' : '#ea580c'} />
          ))}
          {centroids.map(([cx, cy], cIdx) => (
            <rect key={cIdx} x={cx * 40 - 6} y={220 - cy * 40 - 6} width="12" height="12" fill={cIdx === 0 ? '#1d4ed8' : '#c2410c'} stroke="#fff" strokeWidth="2" />
          ))}
        </svg>
        <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
          <div>Inertia (SSE) hiện tại = {currentState.inertia.toFixed(4)}</div>
          <div>Centroid 0: ({centroids[0][0].toFixed(2)}, {centroids[0][1].toFixed(2)})</div>
          <div>Centroid 1: ({centroids[1][0].toFixed(2)}, {centroids[1][1].toFixed(2)})</div>
        </div>
      </div>
    </div>
  );
};

export const DbscanExplorerLab: React.FC = () => {
  const [eps, setEps] = useState(0.6);
  const [minSamples, setMinSamples] = useState(3);
  const labels = useMemo(() => runDbscan2D(DBSCAN_PTS, eps, minSamples), [eps, minSamples]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">DBSCAN: Tham số epsilon và min_samples</h3>
        <button
          type="button"
          onClick={() => {
            setEps(0.6);
            setMinSamples(3);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          {DBSCAN_PTS.map(([x, y], i) => {
            const lbl = labels[i];
            const color = lbl === -1 ? '#64748b' : CLUSTER_COLORS[lbl % CLUSTER_COLORS.length];
            return <circle key={i} cx={x * 40} cy={220 - y * 40} r="5.5" fill={color} />;
          })}
          <text x="120" y="233" fontSize="9" fill="#64748b" textAnchor="middle">Xám: Nhiễu (-1) | Màu: Cụm phát hiện</text>
        </svg>
        <div className="space-y-2">
          <label className="block">epsilon = {eps.toFixed(2)} <input type="range" min={0.2} max={1.5} step={0.1} value={eps} onChange={(e) => setEps(Number(e.target.value))} className="w-full" /></label>
          <label className="block">min_samples = {minSamples} <input type="range" min={2} max={5} step={1} value={minSamples} onChange={(e) => setMinSamples(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
            Số điểm nhiễu (-1): {labels.filter((l) => l === -1).length} | Số cụm: {new Set(labels.filter((l) => l >= 0)).size}
          </div>
        </div>
      </div>
    </div>
  );
};

export const PcaProjectionLab: React.FC = () => {
  const [corrStrength, setCorrStrength] = useState(0.8);
  const pts: [number, number][] = useMemo(
    () => [
      [-2, -2 * corrStrength + 0.2],
      [-1, -1 * corrStrength - 0.1],
      [0, 0.1],
      [1, 1 * corrStrength + 0.15],
      [2, 2 * corrStrength - 0.2],
    ],
    [corrStrength],
  );
  const pca = useMemo(() => computePca2D(pts), [pts]);
  const mx = 120 + pca.mean[0] * 35;
  const my = 120 - pca.mean[1] * 35;

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">PCA: Hướng phương sai cực đại (PC1, PC2)</h3>
        <button type="button" onClick={() => setCorrStrength(0.8)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line
            x1={mx - pca.pc1[0] * 85}
            y1={my + pca.pc1[1] * 85}
            x2={mx + pca.pc1[0] * 85}
            y2={my - pca.pc1[1] * 85}
            stroke="#dc2626"
            strokeWidth="2.5"
          />
          <line
            x1={mx - pca.pc2[0] * 45}
            y1={my + pca.pc2[1] * 45}
            x2={mx + pca.pc2[0] * 45}
            y2={my - pca.pc2[1] * 45}
            stroke="#16a34a"
            strokeDasharray="4 3"
            strokeWidth="1.8"
          />
          {pts.map(([x, y], i) => (
            <circle key={i} cx={120 + x * 35} cy={120 - y * 35} r="4.5" fill="#2563eb" />
          ))}
          <text x="120" y="233" fontSize="9" fill="#64748b" textAnchor="middle">Đỏ: PC1 | Xanh lá nét đứt: PC2</text>
        </svg>
        <div className="space-y-2">
          <label className="block">Độ tương quan dữ liệu = {corrStrength.toFixed(2)} <input type="range" min={0} max={1.2} step={0.1} value={corrStrength} onChange={(e) => setCorrStrength(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>PC1 = ({pca.pc1[0].toFixed(3)}, {pca.pc1[1].toFixed(3)})</div>
            <div>Explained Variance Ratio PC1 = {(pca.explainedVarianceRatio[0] * 100).toFixed(1)}%</div>
            <div>Explained Variance Ratio PC2 = {(pca.explainedVarianceRatio[1] * 100).toFixed(1)}%</div>
          </div>
        </div>
      </div>
    </div>
  );
};
