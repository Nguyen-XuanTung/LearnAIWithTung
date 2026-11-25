import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  computeIoU,
  computeTfIdf,
  conv2dOutputSize,
  conv2dValid,
  geluApprox,
  leakyRelu,
  mlpTwoLayerForward,
  relu,
  scalarBackpropStep,
  scaledDotProductAttention,
  simpleBpeSteps,
  softmax,
} from './math/dl_cv_nlp';
import { sigmoid } from './math/ml';

export const MlpForwardPassLab: React.FC = () => {
  const [x1, setX1] = useState(1.0);
  const [x2, setX2] = useState(-0.5);
  const res = mlpTwoLayerForward(
    [x1, x2],
    [[1.2, -0.8], [-0.5, 1.4]],
    [0.1, 0.2],
    [1.1, -0.9],
    0.0,
  );

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">MLP Forward Pass (2 -&gt; 2 ReLU -&gt; 1 Sigmoid)</h3>
        <button type="button" onClick={() => { setX1(1.0); setX2(-0.5); }} className="rounded border border-[var(--border-color)] px-2 py-1">Đặt lại</button>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">x1 = {x1.toFixed(2)} <input type="range" min={-2} max={2} step={0.1} value={x1} onChange={(e) => setX1(Number(e.target.value))} className="w-full" /></label>
        <label className="block">x2 = {x2.toFixed(2)} <input type="range" min={-2} max={2} step={0.1} value={x2} onChange={(e) => setX2(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>z1 = [{res.z1[0].toFixed(3)}, {res.z1[1].toFixed(3)}]</div>
        <div>h1 = ReLU(z1) = [{res.h1[0].toFixed(3)}, {res.h1[1].toFixed(3)}]</div>
        <div>z2 = {res.z2.toFixed(4)} -&gt; y_hat = sigmoid(z2) = {res.yHat.toFixed(4)}</div>
      </div>
    </div>
  );
};

export const ActivationExplorerLab: React.FC = () => {
  const [z, setZ] = useState(-0.8);
  const sig = sigmoid(z);
  const th = Math.tanh(z);
  const rl = relu(z);
  const lrl = leakyRelu(z, 0.1);
  const gl = geluApprox(z);
  const sm = softmax([z, 0.5, -0.5]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Khám phá hàm kích hoạt (Activation Functions)</h3>
        <button type="button" onClick={() => setZ(-0.8)} className="rounded border border-[var(--border-color)] px-2 py-1">Đặt lại</button>
      </div>
      <label className="block">Đầu vào z = {z.toFixed(2)} <input type="range" min={-4} max={4} step={0.1} value={z} onChange={(e) => setZ(Number(e.target.value))} className="w-full" /></label>
      <div className="grid gap-2 sm:grid-cols-3 font-mono">
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">Sigmoid(z) = {sig.toFixed(4)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">Tanh(z) = {th.toFixed(4)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">ReLU(z) = {rl.toFixed(4)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">LeakyReLU(z) = {lrl.toFixed(4)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">GELU(z) = {gl.toFixed(4)}</div>
        <div className="rounded bg-[var(--accent-soft)] p-2.5">Softmax([z, 0.5, -0.5])[0] = {sm[0].toFixed(4)}</div>
      </div>
    </div>
  );
};

export const BackpropStepperLab: React.FC = () => {
  const [w, setW] = useState(0.5);
  const [b, setB] = useState(0.0);
  const [lr, setLr] = useState(0.1);
  const x = 2.0;
  const yTrue = 5.0;
  const res = scalarBackpropStep(x, w, b, yTrue);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">Backpropagation từng bước (x = 2, y = 5, L = 0.5*(wx+b-y)^2)</h3>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => {
              setW((cw) => cw - lr * scalarBackpropStep(x, cw, b, yTrue).dL_dw);
              setB((cb) => cb - lr * scalarBackpropStep(x, w, cb, yTrue).dL_db);
            }}
            className="rounded bg-[var(--accent)] px-3 py-1 font-semibold text-white"
          >
            Thực hiện 1 bước Backprop
          </button>
          <button type="button" onClick={() => { setW(0.5); setB(0.0); }} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1">
            <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
          </button>
        </div>
      </div>
      <label className="block">Learning rate eta = {lr.toFixed(2)} <input type="range" min={0.02} max={0.3} step={0.02} value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full" /></label>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>Forward: z = y_hat = {res.yHat.toFixed(4)} | Loss = {res.loss.toFixed(4)}</div>
        <div>Backward: dL/dy_hat = {(res.yHat - yTrue).toFixed(4)}</div>
        <div>Gradients: dL/dw = {res.dL_dw.toFixed(4)}, dL/db = {res.dL_db.toFixed(4)}</div>
        <div>Tham số hiện tại: w = {w.toFixed(4)}, b = {b.toFixed(4)}</div>
      </div>
    </div>
  );
};

export const ConvPoolingLab: React.FC = () => {
  const [inputSize, setInputSize] = useState(5);
  const [kernelSize, setKernelSize] = useState(3);
  const [padding, setPadding] = useState(0);
  const [stride, setStride] = useState(1);

  const img5x5 = [
    [1, 2, 0, 1, 3],
    [0, 1, 2, 2, 1],
    [3, 1, 1, 0, 2],
    [2, 0, 1, 3, 1],
    [1, 2, 2, 1, 0],
  ];
  const kernel = [
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
  ];
  const convOut = useMemo(() => conv2dValid(img5x5, kernel), []);
  const outDim = conv2dOutputSize(inputSize, kernelSize, padding, stride);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">Convolution 2D: Kích thước đầu ra và Kernel biên dọc</h3>
      <div className="grid gap-3 sm:grid-cols-4">
        <label>Input H=W={inputSize} <input type="range" min={4} max={32} step={1} value={inputSize} onChange={(e) => setInputSize(Number(e.target.value))} className="w-full" /></label>
        <label>Kernel K={kernelSize} <input type="range" min={1} max={5} step={2} value={kernelSize} onChange={(e) => setKernelSize(Number(e.target.value))} className="w-full" /></label>
        <label>Padding P={padding} <input type="range" min={0} max={3} step={1} value={padding} onChange={(e) => setPadding(Number(e.target.value))} className="w-full" /></label>
        <label>Stride S={stride} <input type="range" min={1} max={3} step={1} value={stride} onChange={(e) => setStride(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--accent-soft)] p-3 font-mono">
        Output shape = floor(({inputSize} + 2*{padding} - {kernelSize}) / {stride}) + 1 = {outDim} x {outDim}
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
        <div>Kết quả tích chập hợp lệ ảnh 5x5 với kernel Sobel dọc 3x3 (ra ma trận 3x3):</div>
        <pre className="m-0 mt-1">{convOut.map((r) => `[${r.join(', ')}]`).join('\n')}</pre>
      </div>
    </div>
  );
};

export const AttentionHeatmapLab: React.FC = () => {
  const [qScale, setQScale] = useState(1.0);
  const tokens = ['Tôi', 'học', 'AI'];
  const Q = [[qScale, 0.2], [0.1, qScale], [0.6, 0.6]];
  const K = [[1.0, 0.1], [0.1, 1.0], [0.7, 0.7]];
  const V = [[1, 0], [0, 1], [0.5, 0.5]];
  const { weights } = useMemo(() => scaledDotProductAttention(Q, K, V), [qScale]);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">Scaled Dot-Product Attention Heatmap</h3>
      <label className="block">Độ sắc nét Query = {qScale.toFixed(1)} <input type="range" min={0.2} max={3.0} step={0.2} value={qScale} onChange={(e) => setQScale(Number(e.target.value))} className="w-full" /></label>
      <div className="overflow-x-auto">
        <table className="border-collapse text-center font-mono">
          <thead>
            <tr>
              <th className="p-2 border border-[var(--border-color)]">Q \ K</th>
              {tokens.map((t) => <th key={t} className="p-2 border border-[var(--border-color)]">{t}</th>)}
            </tr>
          </thead>
          <tbody>
            {weights.map((row, i) => (
              <tr key={tokens[i]}>
                <td className="p-2 border border-[var(--border-color)] font-bold">{tokens[i]}</td>
                {row.map((w, j) => (
                  <td
                    key={j}
                    className="p-2 border border-[var(--border-color)]"
                    style={{ backgroundColor: `rgba(37, 99, 235, ${w.toFixed(2)})`, color: w > 0.45 ? '#fff' : 'inherit' }}
                  >
                    {w.toFixed(3)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export const ImageFilterEdgeLab: React.FC = () => {
  const [filterType, setFilterType] = useState<'mean' | 'sobel_x' | 'sharpen'>('sobel_x');
  const patch = [
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
  ];
  const kernels = {
    mean: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]],
    sobel_x: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
  };
  const out = useMemo(() => conv2dValid(patch, kernels[filterType]), [filterType]);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">Lọc ảnh và phát hiện biên cạnh trên ma trận 5x5</h3>
      <div className="flex gap-2">
        {(['mean', 'sobel_x', 'sharpen'] as const).map((f) => (
          <button key={f} type="button" onClick={() => setFilterType(f)} className={`rounded border px-3 py-1 ${filterType === f ? 'bg-[var(--accent)] text-white' : ''}`}>
            {f}
          </button>
        ))}
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
        <div>Đầu ra 3x3 sau khi trượt kernel {filterType}:</div>
        <pre className="m-0 mt-1">{out.map((r) => `[${r.map((v) => v.toFixed(1)).join(', ')}]`).join('\n')}</pre>
      </div>
    </div>
  );
};

export const BboxIouNmsLab: React.FC = () => {
  const [bx, setBx] = useState(55);
  const [by, setBy] = useState(55);
  const boxA = { x1: 30, y1: 30, x2: 130, y2: 130 };
  const boxB = { x1: bx, y1: by, x2: bx + 100, y2: by + 100 };
  const iou = computeIoU(boxA, boxB);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">Bounding Box IoU và ngưỡng NMS</h3>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 220" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <rect x={boxA.x1} y={boxA.y1} width={100} height={100} fill="rgba(37,99,235,0.2)" stroke="#2563eb" strokeWidth="2" />
          <rect x={boxB.x1} y={boxB.y1} width={100} height={100} fill="rgba(22,163,74,0.2)" stroke="#16a34a" strokeWidth="2" />
        </svg>
        <div className="space-y-2">
          <label className="block">Vị trí hộp B (x) = {bx} <input type="range" min={10} max={135} step={5} value={bx} onChange={(e) => setBx(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Vị trí hộp B (y) = {by} <input type="range" min={10} max={110} step={5} value={by} onChange={(e) => setBy(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>IoU(A, B) = {iou.toFixed(4)}</div>
            <div>Với ngưỡng NMS 0.50: {iou >= 0.5 ? 'Loại bỏ hộp điểm thấp hơn' : 'Giữ lại cả hai hộp'}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const TfIdfExplorerLab: React.FC = () => {
  const [doc1, setDoc1] = useState('hoc may la nen tang ai');
  const [doc2, setDoc2] = useState('hoc sau va mang neural');
  const { vocab, matrix } = useMemo(() => computeTfIdf([doc1, doc2]), [doc1, doc2]);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">TF-IDF Vectorizer Explorer</h3>
      <div className="grid gap-2 sm:grid-cols-2">
        <input type="text" value={doc1} onChange={(e) => setDoc1(e.target.value)} className="rounded border border-[var(--border-color)] bg-[var(--bg-page)] px-2.5 py-1.5" />
        <input type="text" value={doc2} onChange={(e) => setDoc2(e.target.value)} className="rounded border border-[var(--border-color)] bg-[var(--bg-page)] px-2.5 py-1.5" />
      </div>
      <div className="overflow-x-auto rounded bg-[var(--bg-subtle)] p-3 font-mono">
        <div>Từ vựng ({vocab.length}): {vocab.join(', ')}</div>
        <div className="mt-1">Doc 1: [{matrix[0].map((v) => v.toFixed(3)).join(', ')}]</div>
        <div>Doc 2: [{matrix[1].map((v) => v.toFixed(3)).join(', ')}]</div>
      </div>
    </div>
  );
};

export const BpeTokenizerLab: React.FC = () => {
  const [word, setWord] = useState('unhappiness');
  const [merges, setMerges] = useState(2);
  const tokens = useMemo(() => simpleBpeSteps(word, merges), [word, merges]);

  return (
    <div className="space-y-3 text-xs">
      <h3 className="text-base font-bold m-0">Mô phỏng gộp cặp Subword (BPE)</h3>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">Từ đầu vào: <input type="text" value={word} onChange={(e) => setWord(e.target.value)} className="mt-1 w-full rounded border border-[var(--border-color)] bg-[var(--bg-page)] px-2.5 py-1" /></label>
        <label className="block">Số bước gộp (merges) = {merges} <input type="range" min={0} max={10} step={1} value={merges} onChange={(e) => setMerges(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
        Tokens hiện tại: {tokens.map((t) => `[${t}]`).join(' ')}
      </div>
    </div>
  );
};
