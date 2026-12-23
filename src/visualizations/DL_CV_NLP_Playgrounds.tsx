import { fmt } from '../sims/ui';
import React, { useMemo, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  applyBpeMerges,
  computeIoU,
  computeTfIdf,
  conv2dOutputSize,
  conv2dValid,
  geluApprox,
  leakyRelu,
  mlpTwoLayerForward,
  pool2dValid,
  relu,
  scalarBackpropStep,
  scaledDotProductAttention,
  softmax,
  trainCorpusBpe,
} from './math/dl_cv_nlp';
import { sigmoid } from './math/ml';

const IMG_5X5 = [
  [1, 2, 0, 1, 3],
  [0, 1, 2, 2, 1],
  [3, 1, 1, 0, 2],
  [2, 0, 1, 3, 1],
  [1, 2, 2, 1, 0],
];

const SOBEL_VERTICAL_KERNEL = [
  [1, 0, -1],
  [2, 0, -2],
  [1, 0, -1],
];

const ATTN_K = [
  [1.0, 0.1],
  [0.1, 1.0],
  [0.7, 0.7],
];

const ATTN_V = [
  [1.0, 0.0],
  [0.0, 1.0],
  [0.5, 0.5],
];

const ATTN_TOKENS = ['Tôi', 'học', 'AI'];

const EDGE_PATCH = [
  [10, 10, 10, 200, 200],
  [10, 10, 10, 200, 200],
  [10, 10, 10, 200, 200],
  [10, 10, 10, 200, 200],
  [10, 10, 10, 200, 200],
];

const FILTER_KERNELS: Record<'mean' | 'sobel_x' | 'sharpen', number[][]> = {
  mean: [
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
  ],
  sobel_x: [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
  ],
  sharpen: [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
  ],
};

const BPE_CORPUS: Record<string, number> = {
  low: 5,
  lower: 2,
  newest: 6,
  widest: 3,
  lowest: 4,
};

export const MlpForwardPassLab: React.FC = () => {
  const [x1, setX1] = useState(1.0);
  const [x2, setX2] = useState(-0.5);
  const res = mlpTwoLayerForward(
    [x1, x2],
    [
      [1.2, -0.8],
      [-0.5, 1.4],
    ],
    [0.1, 0.2],
    [1.1, -0.9],
    0.0,
  );

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">MLP Forward Pass (2 -&gt; 2 ReLU -&gt; 1 Sigmoid)</h3>
        <button
          type="button"
          onClick={() => {
            setX1(1.0);
            setX2(-0.5);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] px-3 py-2 font-mono text-[11px]">
        W1 = [[1.2, -0.8], [-0.5, 1.4]], b1 = [0.1, 0.2], w2 = [1.1, -0.9], b2 = 0.0
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">x1 = {fmt(x1, 2)} <input type="range" min={-2} max={2} step={0.1} value={x1} onChange={(e) => setX1(Number(e.target.value))} className="w-full" /></label>
        <label className="block">x2 = {fmt(x2, 2)} <input type="range" min={-2} max={2} step={0.1} value={x2} onChange={(e) => setX2(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>z1 = [{fmt(res.z1[0], 3)}; {fmt(res.z1[1], 3)}]</div>
        <div>h1 = ReLU(z1) = [{fmt(res.h1[0], 3)}; {fmt(res.h1[1], 3)}]</div>
        <div>z2 = {fmt(res.z2, 4)} -&gt; y_hat = sigmoid(z2) = {fmt(res.yHat, 4)}</div>
      </div>
    </div>
  );
};

export const ActivationExplorerLab: React.FC = () => {
  const [z, setZ] = useState(-0.8);
  const sig = sigmoid(z);
  const sigDeriv = sig * (1 - sig);
  const th = Math.tanh(z);
  const thDeriv = 1 - th * th;
  const rl = relu(z);
  const rlDeriv = z > 0 ? 1 : 0;
  const lrl = leakyRelu(z, 0.1);
  const lrlDeriv = z > 0 ? 1 : 0.1;
  const gl = geluApprox(z);
  const sm = softmax([z, 0.5, -0.5]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Khám phá hàm kích hoạt và đạo hàm</h3>
        <button type="button" onClick={() => setZ(-0.8)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <label className="block">Đầu vào z = {fmt(z, 2)} <input type="range" min={-4} max={4} step={0.1} value={z} onChange={(e) => setZ(Number(e.target.value))} className="w-full" /></label>
      <div className="grid gap-2 sm:grid-cols-3 font-mono">
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">Sigmoid(z) = {fmt(sig, 4)}<br />grad = {fmt(sigDeriv, 4)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">Tanh(z) = {fmt(th, 4)}<br />grad = {fmt(thDeriv, 4)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">ReLU(z) = {fmt(rl, 4)}<br />grad = {fmt(rlDeriv, 1)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">LeakyReLU(z) = {fmt(lrl, 4)}<br />grad = {fmt(lrlDeriv, 1)}</div>
        <div className="rounded bg-[var(--bg-subtle)] p-2.5">GELU(z) = {fmt(gl, 4)}</div>
        <div className="rounded bg-[var(--accent-soft)] p-2.5">Softmax([z; 0,5; −0,5])[0] = {fmt(sm[0], 4)}</div>
      </div>
    </div>
  );
};

export const BackpropStepperLab: React.FC = () => {
  const [w, setW] = useState(0.5);
  const [b, setB] = useState(0.0);
  const [lr, setLr] = useState(0.1);
  const [stepCount, setStepCount] = useState(0);
  const x = 2.0;
  const yTrue = 5.0;
  const res = scalarBackpropStep(x, w, b, yTrue);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-base font-bold m-0">Backpropagation từng bước (Step {stepCount}, x = 2, y = 5)</h3>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => {
              const cur = scalarBackpropStep(x, w, b, yTrue);
              setW(w - lr * cur.dL_dw);
              setB(b - lr * cur.dL_db);
              setStepCount((s) => s + 1);
            }}
            className="rounded bg-[var(--accent)] px-3 py-1 font-semibold text-[var(--on-accent)]"
          >
            Thực hiện 1 bước Backprop
          </button>
          <button
            type="button"
            onClick={() => {
              setW(0.5);
              setB(0.0);
              setLr(0.1);
              setStepCount(0);
            }}
            className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2.5 py-1"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
          </button>
        </div>
      </div>
      <label className="block">Learning rate eta = {fmt(lr, 2)} <input type="range" min={0.02} max={0.3} step={0.02} value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full" /></label>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>Forward: z = y_hat = {fmt(res.yHat, 4)} | Loss = {fmt(res.loss, 4)}</div>
        <div>Backward: dL/dy_hat = {fmt((res.yHat - yTrue), 4)}</div>
        <div>Gradients: dL/dw = {fmt(res.dL_dw, 4)}, dL/db = {fmt(res.dL_db, 4)}</div>
        <div>Tham số hiện tại: w = {fmt(w, 4)}, b = {fmt(b, 4)}</div>
      </div>
    </div>
  );
};

export const ConvPoolingLab: React.FC = () => {
  const [inputSize, setInputSize] = useState(5);
  const [kernelSize, setKernelSize] = useState(3);
  const [padding, setPadding] = useState(0);
  const [stride, setStride] = useState(1);
  const [poolMode, setPoolMode] = useState<'max' | 'avg'>('max');

  const convOut = useMemo(() => conv2dValid(IMG_5X5, SOBEL_VERTICAL_KERNEL), []);
  const pooledOut = useMemo(() => pool2dValid(convOut, 2, 2, poolMode), [convOut, poolMode]);
  const outDim = conv2dOutputSize(inputSize, kernelSize, padding, stride);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Convolution 2D, Pooling và Kích thước đầu ra</h3>
        <button
          type="button"
          onClick={() => {
            setInputSize(5);
            setKernelSize(3);
            setPadding(0);
            setStride(1);
            setPoolMode('max');
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-3 sm:grid-cols-4">
        <label>Input H=W={inputSize} <input type="range" min={4} max={32} step={1} value={inputSize} onChange={(e) => setInputSize(Number(e.target.value))} className="w-full" /></label>
        <label>Kernel K={kernelSize} <input type="range" min={1} max={7} step={2} value={kernelSize} onChange={(e) => setKernelSize(Number(e.target.value))} className="w-full" /></label>
        <label>Padding P={padding} <input type="range" min={0} max={3} step={1} value={padding} onChange={(e) => setPadding(Number(e.target.value))} className="w-full" /></label>
        <label>Stride S={stride} <input type="range" min={1} max={3} step={1} value={stride} onChange={(e) => setStride(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className={`rounded p-3 font-mono ${outDim > 0 ? 'bg-[var(--accent-soft)]' : 'bg-[var(--danger-soft)] text-[var(--danger)]'}`}>
        {outDim > 0
          ? `Output shape = floor((${inputSize} + 2*${padding} - ${kernelSize}) / ${stride}) + 1 = ${outDim} x ${outDim}`
          : `Cấu hình không hợp lệ: H + 2P (${inputSize + 2 * padding}) < K (${kernelSize}).`}
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
          <div>Tương quan chéo 2D ảnh 5x5 với kernel Sobel dọc 3x3 (ra 3x3):</div>
          <pre className="m-0 mt-1">{convOut.map((r) => `[${r.join(', ')}]`).join('\n')}</pre>
        </div>
        <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span>Pool 2x2 (stride 2) trên đầu ra 3x3:</span>
            <div className="flex gap-1">
              {(['max', 'avg'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setPoolMode(m)}
                  className={`rounded border px-2 py-0.5 ${poolMode === m ? 'bg-[var(--accent)] text-[var(--on-accent)]' : ''}`}
                >
                  {m.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
          <pre className="m-0">{pooledOut.map((r) => `[${r.map((v) => fmt(v, 2)).join('; ')}]`).join('\n')}</pre>
        </div>
      </div>
    </div>
  );
};

export const AttentionHeatmapLab: React.FC = () => {
  const [qScale, setQScale] = useState(1.0);
  const { weights, output } = useMemo(() => {
    const qMat = [
      [qScale, 0.2],
      [0.1, qScale],
      [0.6, 0.6],
    ];
    return scaledDotProductAttention(qMat, ATTN_K, ATTN_V);
  }, [qScale]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Scaled Dot-Product Attention Heatmap</h3>
        <button type="button" onClick={() => setQScale(1.0)} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <label className="block">Độ sắc nét Query = {fmt(qScale, 1)} <input type="range" min={0.2} max={3.0} step={0.2} value={qScale} onChange={(e) => setQScale(Number(e.target.value))} className="w-full" /></label>
      <div className="grid gap-4 sm:grid-cols-2 items-start">
        <div className="overflow-x-auto">
          <table className="border-collapse text-center font-mono">
            <thead>
              <tr>
                <th className="p-2 border border-[var(--border-color)]">Q \ K</th>
                {ATTN_TOKENS.map((t) => (
                  <th key={t} className="p-2 border border-[var(--border-color)]">{t}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {weights.map((row, i) => (
                <tr key={ATTN_TOKENS[i]}>
                  <td className="p-2 border border-[var(--border-color)] font-bold">{ATTN_TOKENS[i]}</td>
                  {row.map((w, j) => (
                    <td
                      key={j}
                      className="p-2 border border-[var(--border-color)]"
                      style={{ backgroundColor: `rgba(37, 99, 235, ${w.toFixed(2)})`, color: w > 0.45 ? '#fff' : 'inherit' }}
                    >
                      {fmt(w, 3)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
          <div>Vector đầu ra O = Attention(Q, K, V):</div>
          {output.map((row, idx) => (
            <div key={ATTN_TOKENS[idx]}>
              {ATTN_TOKENS[idx]}: [{row.map((v) => fmt(v, 3)).join('; ')}]
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export const ImageFilterEdgeLab: React.FC = () => {
  const [filterType, setFilterType] = useState<'mean' | 'sobel_x' | 'sharpen'>('sobel_x');
  const out = useMemo(() => conv2dValid(EDGE_PATCH, FILTER_KERNELS[filterType]), [filterType]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Lọc ảnh và phát hiện biên cạnh trên ma trận 5x5</h3>
        <button type="button" onClick={() => setFilterType('sobel_x')} className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1">
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="flex gap-2">
        {(['mean', 'sobel_x', 'sharpen'] as const).map((f) => (
          <button
            key={f}
            type="button"
            onClick={() => setFilterType(f)}
            className={`rounded border px-3 py-1 ${filterType === f ? 'bg-[var(--accent)] text-[var(--on-accent)]' : ''}`}
          >
            {f}
          </button>
        ))}
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono">
        <div>Đầu ra 3x3 sau khi trượt tương quan chéo kernel {filterType}:</div>
        <pre className="m-0 mt-1">{out.map((r) => `[${r.map((v) => fmt(v, 1)).join('; ')}]`).join('\n')}</pre>
      </div>
    </div>
  );
};

export const BboxIouNmsLab: React.FC = () => {
  const [bx, setBx] = useState(55);
  const [by, setBy] = useState(55);
  const [nmsThresh, setNmsThresh] = useState(0.5);
  const boxA = { x1: 30, y1: 30, x2: 130, y2: 130 };
  const boxB = { x1: bx, y1: by, x2: bx + 100, y2: by + 100 };
  const iou = computeIoU(boxA, boxB);
  const ix1 = Math.max(boxA.x1, boxB.x1);
  const iy1 = Math.max(boxA.y1, boxB.y1);
  const ix2 = Math.min(boxA.x2, boxB.x2);
  const iy2 = Math.min(boxA.y2, boxB.y2);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Bounding Box IoU và ngưỡng NMS</h3>
        <button
          type="button"
          onClick={() => {
            setBx(55);
            setBy(55);
            setNmsThresh(0.5);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-4 md:grid-cols-2 items-center">
        <svg viewBox="0 0 240 220" className="w-full max-w-[240px] mx-auto rounded border border-[var(--border-color)] bg-[var(--bg-page)]">
          <rect x={boxA.x1} y={boxA.y1} width={100} height={100} fill="rgba(37,99,235,0.2)" stroke="#2563eb" strokeWidth="2" />
          <text x={boxA.x1 + 4} y={boxA.y1 + 12} fontSize="10" fill="#2563eb">A</text>
          <rect x={boxB.x1} y={boxB.y1} width={100} height={100} fill="rgba(22,163,74,0.2)" stroke="#16a34a" strokeWidth="2" />
          <text x={boxB.x1 + 4} y={boxB.y1 + 12} fontSize="10" fill="#16a34a">B</text>
          {ix2 > ix1 && iy2 > iy1 && (
            <rect x={ix1} y={iy1} width={ix2 - ix1} height={iy2 - iy1} fill="rgba(220,38,38,0.28)" stroke="#dc2626" strokeDasharray="3 2" />
          )}
        </svg>
        <div className="space-y-2">
          <label className="block">Vị trí hộp B (x) = {bx} <input type="range" min={10} max={135} step={5} value={bx} onChange={(e) => setBx(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Vị trí hộp B (y) = {by} <input type="range" min={10} max={110} step={5} value={by} onChange={(e) => setBy(Number(e.target.value))} className="w-full" /></label>
          <label className="block">Ngưỡng NMS = {fmt(nmsThresh, 2)} <input type="range" min={0.1} max={0.9} step={0.05} value={nmsThresh} onChange={(e) => setNmsThresh(Number(e.target.value))} className="w-full" /></label>
          <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
            <div>IoU(A, B) = {fmt(iou, 4)}</div>
            <div>Với ngưỡng NMS {fmt(nmsThresh, 2)}: {iou >= nmsThresh ? 'Loại bỏ hộp điểm thấp hơn' : 'Giữ lại cả hai hộp'}</div>
          </div>
        </div>
      </div>
    </div>
  );
};

export const TfIdfExplorerLab: React.FC = () => {
  const [doc1, setDoc1] = useState('hoc may la nen tang ai');
  const [doc2, setDoc2] = useState('hoc sau va mang neural');
  const { vocab, idf, matrix } = useMemo(() => computeTfIdf([doc1, doc2]), [doc1, doc2]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">TF-IDF Vectorizer Explorer</h3>
        <button
          type="button"
          onClick={() => {
            setDoc1('hoc may la nen tang ai');
            setDoc2('hoc sau va mang neural');
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="grid gap-2 sm:grid-cols-2">
        <input type="text" aria-label="Văn bản 1" value={doc1} onChange={(e) => setDoc1(e.target.value)} className="rounded border border-[var(--border-color)] bg-[var(--bg-page)] px-2.5 py-1.5" />
        <input type="text" aria-label="Văn bản 2" value={doc2} onChange={(e) => setDoc2(e.target.value)} className="rounded border border-[var(--border-color)] bg-[var(--bg-page)] px-2.5 py-1.5" />
      </div>
      <div className="overflow-x-auto rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        {vocab.length === 0 ? (
          <div>Hãy nhập ít nhất một từ vào ô văn bản để tính vector TF-IDF.</div>
        ) : (
          <>
            <div>tf = số lần từ xuất hiện, idf = ln((1 + N)/(1 + df)) + 1, rồi chia mỗi hàng cho độ dài của nó, như bài học và TfidfVectorizer mặc định.</div>
            <div>Từ vựng ({vocab.length}): {vocab.join(', ')}</div>
            <div>idf: [{idf.map((v) => fmt(v, 3)).join('; ')}]</div>
            <div>Doc 1: [{matrix[0].map((v) => fmt(v, 3)).join('; ')}]</div>
            <div>Doc 2: [{matrix[1].map((v) => fmt(v, 3)).join('; ')}]</div>
          </>
        )}
      </div>
    </div>
  );
};

export const BpeTokenizerLab: React.FC = () => {
  const [word, setWord] = useState('lowest');
  const [mergesCount, setMergesCount] = useState(3);
  const learnedMerges = useMemo(() => trainCorpusBpe(BPE_CORPUS, mergesCount), [mergesCount]);
  const tokens = useMemo(() => applyBpeMerges(word, learnedMerges), [word, learnedMerges]);

  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center justify-between">
        <h3 className="text-base font-bold m-0">Mô phỏng học luật gộp BPE từ kho ngữ liệu</h3>
        <button
          type="button"
          onClick={() => {
            setWord('lowest');
            setMergesCount(3);
          }}
          className="inline-flex items-center gap-1 rounded border border-[var(--border-color)] px-2 py-1"
        >
          <RotateCcw className="h-3.5 w-3.5" /> Đặt lại
        </button>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] px-3 py-2 font-mono text-[11px]">
        Kho ngữ liệu mẫu: low (5), lower (2), newest (6), widest (3), lowest (4)
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="block">Từ cần tách: <input type="text" value={word} onChange={(e) => setWord(e.target.value)} className="mt-1 w-full rounded border border-[var(--border-color)] bg-[var(--bg-page)] px-2.5 py-1" /></label>
        <label className="block">Số luật gộp học được (merges) = {mergesCount} <input type="range" min={0} max={8} step={1} value={mergesCount} onChange={(e) => setMergesCount(Number(e.target.value))} className="w-full" /></label>
      </div>
      <div className="rounded bg-[var(--bg-subtle)] p-3 font-mono space-y-1">
        <div>
          Luật gộp ({learnedMerges.length}):{' '}
          {learnedMerges.length === 0 ? 'Chưa gộp' : learnedMerges.map(([a, b]) => `(${a} + ${b})`).join(' -> ')}
        </div>
        <div>
          Tokens của &quot;{word.trim() || '(rỗng)'}&quot;:{' '}
          {tokens.length === 0 ? '(trống)' : tokens.map((t) => `[${t}]`).join(' ')}
        </div>
      </div>
    </div>
  );
};
