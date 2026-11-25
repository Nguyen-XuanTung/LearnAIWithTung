import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  computeConfusionMetrics,
  computePca2D,
  entropyImpurity,
  fitLinearRegression1D,
  fitPolynomialRidge1D,
  giniImpurity,
  predictKnn2D,
  runDbscan2D,
  runKMeansStep,
  sigmoid,
  type LabeledPoint2D,
  type LinearRegressionPoint,
} from './math/ml';

export const LinearRegressionLab: React.FC = () => {
  const defaultPts: LinearRegressionPoint[] = [
    { x: 1, y: 2.1 }, { x: 2, y: 3.8 }, { x: 3, y: 5.2 },
    { x: 4, y: 6.9 }, { x: 5, y: 8.7 }, { x: 6, y: 10.4 },
  ];
  const [slope, setSlope] = useState(1.65);
  const [intercept, setIntercept] = useState(0.4);
  const ols = useMemo(() => fitLinearRegression1D(defaultPts), []);

  const currentMse = defaultPts.reduce((s, p) => s + (p.y - (slope * p.x + intercept)) ** 2, 0) / defaultPts.length;
  const toX = (x: number) => 25 + x * 40;
  const toY = (y: number) => 170 - y * 13;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">Linear Regression: Khớp đường thẳng và OLS</h3>
        <div className="flex gap-2">
          <button type="button" onClick={() => { setSlope(Number(ols.w.toFixed(2))); setIntercept(Number(ols.b.toFixed(2))); }} className="rounded bg-[var(--accent)] px-2.5 py-1 text-xs font-medium text-white">
            Dùng nghiệm OLS tối ưu
          </button>
          <button type="button" onClick={() => { setSlope(1.0); setIntercept(0.5); }} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
            <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
          </button>
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 300 190" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1={toX(0)} y1={toY(intercept)} x2={toX(7)} y2={toY(slope * 7 + intercept)} stroke="#2563eb" strokeWidth="2.5" />
          {defaultPts.map((p, i) => (
            <g key={i}>
              <line x1={toX(p.x)} y1={toY(p.y)} x2={toX(p.x)} y2={toY(slope * p.x + intercept)} stroke="#dc2626" strokeDasharray="3 2" />
              <circle cx={toX(p.x)} cy={toY(p.y)} r="4.5" fill="#0f172a" />
            </g>
          ))}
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
  const trainPts: LinearRegressionPoint[] = [
    { x: -1.0, y: 0.9 }, { x: -0.6, y: 0.2 }, { x: -0.2, y: -0.1 },
    { x: 0.2, y: 0.15 }, { x: 0.6, y: 0.45 }, { x: 1.0, y: 1.1 },
  ];
  const valPts: LinearRegressionPoint[] = [
    { x: -0.8, y: 0.65 }, { x: 0.0, y: 0.0 }, { x: 0.8, y: 0.7 },
  ];
  const [degree, setDegree] = useState(2);
  const { coeffs, trainMse } = useMemo(() => fitPolynomialRidge1D(trainPts, degree, 1e-4), [degree]);
  const valMse = valPts.reduce((s, p) => {
    const pred = coeffs.reduce((acc, c, k) => acc + c * p.x ** k, 0);
    return s + (p.y - pred) ** 2;
  }, 0) / valPts.length;

  const toX = (x: number) => 150 + x * 110;
  const toY = (y: number) => 130 - y * 70;
  const curve = Array.from({ length: 45 }, (_, i) => {
    const xv = -1.1 + i * 0.05;
    const yv = coeffs.reduce((acc, c, k) => acc + c * xv ** k, 0);
    return `${toX(xv)},${Math.max(10, Math.min(175, toY(yv)))}`;
  }).join(' ');

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Polynomial Regression: Độ phức tạp và Overfitting</h3>
        <button type="button" onClick={() => setDegree(2)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Bậc 2
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 300 185" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={curve} />
          {trainPts.map((p, i) => <circle key={`t-${i}`} cx={toX(p.x)} cy={toY(p.y)} r="4" fill="#0f172a" />)}
          {valPts.map((p, i) => <circle key={`v-${i}`} cx={toX(p.x)} cy={toY(p.y)} r="4" fill="#16a34a" />)}
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Bậc đa thức d = {degree} <input type="range" min={1} max={5} step={1} value={degree} onChange={(e) => setDegree(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>Train MSE (đen) = {trainMse.toFixed(4)}</div>
            <div>Validation MSE (xanh) = {valMse.toFixed(4)}</div>
            <div>Trạng thái: {degree === 1 ? 'Underfitting' : degree >= 5 ? 'Nguy cơ Overfitting' : 'Cân bằng tốt'}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const LogisticThresholdLab: React.FC = () => {
  const [threshold, setThreshold] = useState(0.5);
  const [weight, setWeight] = useState(1.8);
  const samples = [
    { x: -2.0, y: 0 }, { x: -1.0, y: 0 }, { x: -0.2, y: 0 },
    { x: 0.3, y: 1 }, { x: 1.1, y: 1 }, { x: 2.2, y: 1 },
  ];
  const probs = samples.map((s) => sigmoid(weight * s.x));
  const metrics = computeConfusionMetrics(samples.map((s) => s.y), probs, threshold);

  const curvePts = Array.from({ length: 41 }, (_, i) => {
    const xv = -3 + i * 0.15;
    const p = sigmoid(weight * xv);
    return `${150 + xv * 40},${150 - p * 120}`;
  }).join(' ');

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Sigmoid và Ngưỡng phân loại Logistic Regression</h3>
        <button type="button" onClick={() => { setThreshold(0.5); setWeight(1.8); }} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 300 175" className="w-full rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="20" y1={150 - threshold * 120} x2="280" y2={150 - threshold * 120} stroke="#dc2626" strokeDasharray="4 3" />
          <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={curvePts} />
          {samples.map((s, i) => (
            <circle key={i} cx={150 + s.x * 40} cy={150 - s.y * 120} r="4.5" fill={s.y === 1 ? '#16a34a' : '#475569'} />
          ))}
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
  const train: LabeledPoint2D[] = [
    { x1: 1, x2: 1.5, label: 0 }, { x1: 2, x2: 1.2, label: 0 }, { x1: 1.8, x2: 2.5, label: 0 },
    { x1: 4, x2: 3.8, label: 1 }, { x1: 4.5, x2: 4.2, label: 1 }, { x1: 3.6, x2: 4.5, label: 1 },
    { x1: 2.9, x2: 2.8, label: 1 },
  ];
  const [k, setK] = useState(3);
  const [metric, setMetric] = useState<'euclidean' | 'manhattan'>('euclidean');
  const [qx, setQx] = useState(2.6);
  const [qy, setQy] = useState(2.6);
  const pred = predictKnn2D(train, qx, qy, k, metric);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">KNN: Khoảng cách và Bầu chọn láng giềng</h3>
        <button type="button" onClick={() => { setK(3); setQx(2.6); setQy(2.6); }} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded-lg border border-[var(--border-color)] bg-[var(--bg-page)]">
          {train.map((pt, i) => (
            <circle key={i} cx={pt.x1 * 40} cy={220 - pt.x2 * 40} r="6" fill={pt.label === 1 ? '#2563eb' : '#ea580c'} />
          ))}
          <circle cx={qx * 40} cy={220 - qy * 40} r="7" fill="none" stroke="#16a34a" strokeWidth="3" />
        </svg>
        <div className="space-y-2 text-xs">
          <label className="block">Số láng giềng K = {k} <input type="range" min={1} max={7} step={2} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Truy vấn x1 = {qx.toFixed(1)} <input type="range" min={0.5} max={5} step={0.1} value={qx} onChange={(e) => setQx(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Truy vấn x2 = {qy.toFixed(1)} <input type="range" min={0.5} max={5} step={0.1} value={qy} onChange={(e) => setQy(Number(e.target.value))} className="w-full" /></label>
          <div className="flex gap-2">
            {(['euclidean', 'manhattan'] as const).map((m) => (
              <button key={m} type="button" onClick={() => setMetric(m)} className={`rounded border px-2 py-1 ${metric === m ? 'bg-[var(--accent)] text-white' : ''}`}>{m}</button>
            ))}
          </div>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
            Dự đoán cho điểm xanh lá: Lớp {pred}
          </div>
        </div>
      </div>
    </div>
  );
};

export const DecisionTreeSplitLab: React.FC = () => {
  const data = [
    { x: 1, y: 0 }, { x: 2, y: 0 }, { x: 3, y: 0 }, { x: 4, y: 1 },
    { x: 5, y: 0 }, { x: 6, y: 1 }, { x: 7, y: 1 }, { x: 8, y: 1 },
  ];
  const [split, setSplit] = useState(4.5);
  const left = data.filter((d) => d.x <= split);
  const right = data.filter((d) => d.x > split);
  const count = (arr: typeof data) => [arr.filter((d) => d.y === 0).length, arr.filter((d) => d.y === 1).length];
  const rootCounts = count(data);
  const lCounts = count(left);
  const rCounts = count(right);
  const gRoot = giniImpurity(rootCounts);
  const gWeighted = (left.length / data.length) * giniImpurity(lCounts) + (right.length / data.length) * giniImpurity(rCounts);
  const eRoot = entropyImpurity(rootCounts);
  const eWeighted = (left.length / data.length) * entropyImpurity(lCounts) + (right.length / data.length) * entropyImpurity(rCounts);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Decision Tree: Tính Gini và Information Gain</h3>
        <button type="button" onClick={() => setSplit(4.5)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1 text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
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
  const baseVariance = 0.36;
  const corr = 0.25;
  const ensembleVariance = corr * baseVariance + ((1 - corr) / nTrees) * baseVariance;

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Bagging & Random Forest: Giảm phương sai theo số cây B</h3>
        <button type="button" onClick={() => setNTrees(10)} className="rounded border border-[var(--border-color)] px-2 py-1">Đặt lại</button>
      </div>
      <p className="text-[var(--text-secondary)] m-0">Minh họa công thức phương sai của trung bình B cây có hệ số tương quan cặp rho = 0.25 và sigma^2 = 0.36.</p>
      <label className="block">Số cây B = {nTrees} <input type="range" min={1} max={100} step={1} value={nTrees} onChange={(e) => setNTrees(Number(e.target.value))} className="w-full" /></label>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>Phương sai 1 cây đơn lẻ = {baseVariance.toFixed(4)}</div>
        <div>Phương sai tổ hợp ({nTrees} cây) = {ensembleVariance.toFixed(4)}</div>
        <div>Giới hạn khi B rất lớn (rho * sigma^2) = {(corr * baseVariance).toFixed(4)}</div>
      </div>
    </div>
  );
};

export const SvmMarginKernelLab: React.FC = () => {
  const [cParam, setCParam] = useState(1.0);
  const [gamma, setGamma] = useState(0.5);
  const marginWidth = Math.max(0.2, 1.8 / Math.sqrt(cParam));

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">SVM: Ảnh hưởng của C và Gamma (RBF Kernel)</h3>
        <button type="button" onClick={() => { setCParam(1); setGamma(0.5); }} className="rounded border border-[var(--border-color)] px-2 py-1">Đặt lại</button>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">C = {cParam.toFixed(1)} <input type="range" min={0.1} max={10} step={0.3} value={cParam} onChange={(e) => setCParam(Number(e.target.value))} className="w-full" /></label>
        <label className="block">gamma = {gamma.toFixed(2)} <input type="range" min={0.1} max={5} step={0.1} value={gamma} onChange={(e) => setGamma(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>Độ rộng lề minh họa ~ {marginWidth.toFixed(3)} (C càng lớn càng ít chấp nhận sai lệch trên tập train)</div>
        <div>Bán kính ảnh hưởng RBF ~ {(1 / Math.sqrt(2 * gamma)).toFixed(3)} (gamma lớn làm ranh giới uốn cục bộ mạnh)</div>
      </div>
    </div>
  );
};

export const ConfusionMatrixMetricsLab: React.FC = () => {
  const yTrue = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
  const yProb = [0.92, 0.78, 0.56, 0.34, 0.71, 0.48, 0.42, 0.29, 0.15, 0.08];
  const [th, setTh] = useState(0.5);
  const m = computeConfusionMetrics(yTrue, yProb, th);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Confusion Matrix và chỉ số đánh giá theo ngưỡng</h3>
        <button type="button" onClick={() => setTh(0.5)} className="rounded border border-[var(--border-color)] px-2 py-1">Đặt lại</button>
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
  const yTrue = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
  const yProb = [0.92, 0.78, 0.56, 0.34, 0.71, 0.48, 0.42, 0.29, 0.15, 0.08];
  const [th, setTh] = useState(0.5);
  const m = computeConfusionMetrics(yTrue, yProb, th);
  const thresholds = [0.95, 0.85, 0.75, 0.65, 0.5, 0.4, 0.3, 0.2, 0.05];
  const rocPts = thresholds.map((t) => {
    const r = computeConfusionMetrics(yTrue, yProb, t);
    return `${20 + r.fpr * 200},${160 - r.recall * 140}`;
  }).join(' ');

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">ROC và Precision-Recall theo ngưỡng</h3>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 180" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line x1="20" y1="160" x2="220" y2="20" stroke="#94a3b8" strokeDasharray="3 3" />
          <polyline fill="none" stroke="#2563eb" strokeWidth="2.5" points={rocPts} />
          <circle cx={20 + m.fpr * 200} cy={160 - m.recall * 140} r="5" fill="#dc2626" />
        </svg>
        <div className="space-y-2">
          <label className="block">Ngưỡng t = {th.toFixed(2)} <input type="range" min={0.1} max={0.9} step={0.05} value={th} onChange={(e) => setTh(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
            TPR (Recall) = {m.recall.toFixed(2)} | FPR = {m.fpr.toFixed(2)} | Precision = {m.precision.toFixed(2)}
          </div>
        </div>
      </div>
    </div>
  );
};

export const KMeansStepperLab: React.FC = () => {
  const pts: [number, number][] = [
    [1.0, 1.2], [1.4, 1.6], [1.8, 1.0],
    [4.2, 4.0], [4.7, 4.5], [4.0, 4.8],
  ];
  const initCentroids: [number, number][] = [[1.0, 4.0], [4.5, 1.5]];
  const [centroids, setCentroids] = useState<[number, number][]>(initCentroids);
  const [stepCount, setStepCount] = useState(0);
  const current = useMemo(() => runKMeansStep(pts, centroids), [centroids]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">K-Means từng vòng lặp (Step {stepCount})</h3>
        <div className="flex gap-2">
          <button type="button" onClick={() => { setCentroids(current.centroids); setStepCount((s) => s + 1); }} className="rounded bg-[var(--accent)] px-3 py-1 font-semibold text-white">
            Chạy 1 bước cập nhật
          </button>
          <button type="button" onClick={() => { setCentroids(initCentroids); setStepCount(0); }} className="rounded border border-[var(--border-color)] px-2.5 py-1">
            Đặt lại
          </button>
        </div>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          {pts.map(([x, y], i) => (
            <circle key={i} cx={x * 40} cy={220 - y * 40} r="5" fill={current.assignments[i] === 0 ? '#2563eb' : '#ea580c'} />
          ))}
          {centroids.map(([cx, cy], cIdx) => (
            <rect key={cIdx} x={cx * 40 - 6} y={220 - cy * 40 - 6} width="12" height="12" fill={cIdx === 0 ? '#1d4ed8' : '#c2410c'} stroke="#fff" strokeWidth="2" />
          ))}
        </svg>
        <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
          <div>Inertia (SSE) = {current.inertia.toFixed(4)}</div>
          <div>Centroid 0: ({centroids[0][0].toFixed(2)}, {centroids[0][1].toFixed(2)})</div>
          <div>Centroid 1: ({centroids[1][0].toFixed(2)}, {centroids[1][1].toFixed(2)})</div>
        </div>
      </div>
    </div>
  );
};

export const DbscanExplorerLab: React.FC = () => {
  const pts: [number, number][] = [
    [1.0, 1.0], [1.2, 1.3], [1.5, 1.1], [1.3, 1.6],
    [4.0, 4.0], [4.3, 4.2], [4.1, 4.5], [2.6, 4.8],
  ];
  const [eps, setEps] = useState(0.6);
  const [minSamples, setMinSamples] = useState(3);
  const labels = useMemo(() => runDbscan2D(pts, eps, minSamples), [eps, minSamples]);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">DBSCAN: Tham số epsilon và min_samples</h3>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          {pts.map(([x, y], i) => {
            const lbl = labels[i];
            const color = lbl === -1 ? '#64748b' : lbl === 0 ? '#2563eb' : '#16a34a';
            return <circle key={i} cx={x * 40} cy={220 - y * 40} r="5.5" fill={color} />;
          })}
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
  const pts: [number, number][] = useMemo(() => [
    [-2, -2 * corrStrength + 0.2], [-1, -1 * corrStrength - 0.1],
    [0, 0.1], [1, 1 * corrStrength + 0.15], [2, 2 * corrStrength - 0.2],
  ], [corrStrength]);
  const pca = useMemo(() => computePca2D(pts), [pts]);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">PCA: Hướng phương sai cực đại (PC1)</h3>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 240" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <line
            x1={120 - pca.pc1[0] * 90}
            y1={120 + pca.pc1[1] * 90}
            x2={120 + pca.pc1[0] * 90}
            y2={120 - pca.pc1[1] * 90}
            stroke="#dc2626"
            strokeWidth="2.5"
          />
          {pts.map(([x, y], i) => <circle key={i} cx={120 + x * 35} cy={120 - y * 35} r="4.5" fill="#2563eb" />)}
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
