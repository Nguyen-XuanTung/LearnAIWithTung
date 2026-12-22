import React, { useId, useMemo, useState } from 'react';
import { arithmeticCode, countSymbols, entropyBits, huffmanCodes } from './math/xla';
import { SimFrame, fmtShort } from './ui';
import type { SimProps } from './registry';

const PRESETS = ['aaabbab', 'aaaaaaab', 'xu ly anh so', 'mississippi'];
const MAX = 24;
const ARITH_ROWS = 10;

const show = (s: string) => (s === ' ' ? '␣' : s);

/** One row of Hình 7.3: the current interval split by symbol, the chosen piece filled. */
const IntervalRow: React.FC<{ symbols: { symbol: string; p: number }[]; chosen: string; low: number; high: number }> = ({
  symbols,
  chosen,
  low,
  high,
}) => {
  let x = 0;
  return (
    <div className="grid grid-cols-[1.5rem_1fr] items-center gap-2">
      <span className="sim-num text-center">{show(chosen)}</span>
      <div>
        <svg viewBox="0 0 300 16" preserveAspectRatio="none" className="block h-4 w-full" aria-hidden="true">
          {symbols.map(({ symbol, p }) => {
            const w = p * 300;
            const rect = (
              <rect
                key={symbol}
                x={x + 1}
                y="1"
                width={Math.max(0, w - 2)}
                height="14"
                rx="2"
                fill={symbol === chosen ? 'var(--data-1)' : 'var(--border-strong)'}
              />
            );
            x += w;
            return rect;
          })}
        </svg>
        <div className="flex justify-between text-[0.78rem] text-[var(--text-secondary)]">
          <span className="sim-num">{low.toFixed(6)}</span>
          <span className="sim-num">{high.toFixed(6)}</span>
        </div>
      </div>
    </div>
  );
};

const CodingLab: React.FC<SimProps> = ({ params }) => {
  const inputId = useId();
  const initial = typeof params.text === 'string' ? params.text.replace(/_/g, ' ') : PRESETS[0];
  const [text, setText] = useState(initial.slice(0, MAX));

  const data = useMemo(() => {
    if (!text) return null;
    const items = countSymbols(text);
    const codes = huffmanCodes(items);
    const n = text.length;
    const huffBits = items.reduce((s, it) => s + it.count * (codes.get(it.symbol) as string).length, 0);
    const fixed = items.length === 1 ? 1 : Math.ceil(Math.log2(items.length));
    const arith = arithmeticCode(text, items);
    const sorted = [...items].sort((a, b) => (a.symbol < b.symbol ? -1 : a.symbol > b.symbol ? 1 : 0)).map((it) => ({ symbol: it.symbol, p: it.count / n }));
    const rows = [...items].sort((a, b) => b.count - a.count);
    return {
      rows,
      codes,
      n,
      h: entropyBits(items.map((it) => it.count)),
      lavg: huffBits / n,
      huffBits,
      fixed,
      encoded: [...text].map((ch) => codes.get(ch)).join(' '),
      arith,
      sorted,
    };
  }, [text]);

  return (
    <SimFrame
      caption={
        <>
          Xác suất của mỗi ký hiệu là số lần nó xuất hiện chia cho độ dài chuỗi. Mã Huffman ghép hai nút nhỏ nhất, nút lấy ra trước nhận bit 1. Mã
          số học xếp các ký hiệu theo thứ tự chữ cái trên đoạn [0, 1); mỗi hàng là khoảng mã hiện tại, phần tô màu là ký hiệu được chọn, hai số
          là đầu mút của khoảng mới. Mã nhị phân là số bit ít nhất để mọi số bắt đầu bằng chúng đều nằm trong khoảng cuối.
        </>
      }
    >
      <div className="mb-4">
        <label htmlFor={inputId} className="sim-label">
          Chuỗi cần nén (tối đa {MAX} ký tự)
        </label>
        <input
          id={inputId}
          value={text}
          maxLength={MAX}
          onChange={(e) => setText(e.target.value)}
          className="h-9 w-full rounded-lg border border-[var(--border-strong)] bg-[var(--bg-surface)] px-2.5 font-mono text-sm text-[var(--text-primary)]"
        />
        <div className="mt-2 flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button key={p} type="button" className="sim-btn" onClick={() => setText(p)}>
              {p}
            </button>
          ))}
        </div>
      </div>
      {data && (
        <div className="grid gap-5 md:grid-cols-2">
          <div className="min-w-0">
            <span className="sim-label">Mã Huffman</span>
            <table className="w-full border-collapse text-[0.9rem]">
              <thead>
                <tr className="text-left text-[var(--text-secondary)]">
                  <th className="pb-1 pr-3 font-medium">Ký hiệu</th>
                  <th className="pb-1 pr-3 font-medium">Số lần</th>
                  <th className="pb-1 pr-3 font-medium">P</th>
                  <th className="pb-1 pr-3 font-medium">Mã</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((it) => (
                  <tr key={it.symbol} className="border-t border-[var(--border-color)]">
                    <td className="sim-num py-1.5 pr-3">{show(it.symbol)}</td>
                    <td className="sim-num py-1.5 pr-3">{it.count}</td>
                    <td className="sim-num py-1.5 pr-3">{fmtShort(it.count / data.n, 3)}</td>
                    <td className="sim-num py-1.5 pr-3">{data.codes.get(it.symbol)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="m-0 mt-3 text-[0.9rem]" aria-live="polite">
              Entropy <span className="sim-num">{fmtShort(data.h, 4)}</span> bit/ký hiệu, Huffman <span className="sim-num">{fmtShort(data.lavg, 4)}</span>{' '}
              bit/ký hiệu. Cả chuỗi: Huffman <span className="sim-num">{data.huffBits}</span> bit, mã cố định {data.fixed} bit/ký hiệu{' '}
              <span className="sim-num">{data.fixed * data.n}</span> bit, mã số học <span className="sim-num">{data.arith.bits.length}</span> bit.
            </p>
            <p className="m-0 mt-2 break-all font-mono text-[0.82rem] text-[var(--text-secondary)]">{data.encoded}</p>
          </div>
          <div className="min-w-0">
            <span className="sim-label">
              Mã số học{data.n > ARITH_ROWS ? `, ${ARITH_ROWS} ký hiệu đầu` : ''}
            </span>
            <div className="grid gap-1.5">
              {data.arith.steps.slice(0, ARITH_ROWS).map((st, i) => (
                <IntervalRow key={i} symbols={data.sorted} chosen={st.symbol} low={st.low} high={st.high} />
              ))}
            </div>
            <p className="m-0 mt-3 break-all text-[0.9rem]">
              Mã nhị phân của cả chuỗi: <span className="sim-num">0.{data.arith.bits}</span>
            </p>
          </div>
        </div>
      )}
    </SimFrame>
  );
};

export default CodingLab;
