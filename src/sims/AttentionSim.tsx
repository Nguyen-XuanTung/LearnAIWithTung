import React, { useMemo, useState } from 'react';
import { ATTENTION_KEYS, ATTENTION_LAST, ATTENTION_QUERIES, ATTENTION_TOKENS } from './data/llmData';
import { causalAttention } from './math/llm';
import { Seg, SimFrame, fmt } from './ui';
import type { SimProps } from './registry';

const AttentionSim: React.FC<SimProps> = () => {
  const [ending, setEnding] = useState<'no' | 'uon'>('no');
  const tokens = useMemo(() => [...ATTENTION_TOKENS, ATTENTION_LAST[ending]], [ending]);
  const [sel, setSel] = useState(tokens.length - 1);
  const weights = useMemo(
    () =>
      tokens.map((_, i) =>
        causalAttention(
          tokens.map((t) => ATTENTION_QUERIES[t]),
          tokens.map((t) => ATTENTION_KEYS[t]),
          i,
        ),
      ),
    [tokens],
  );
  const row = weights[sel];
  const best = row.indexOf(Math.max(...row));

  return (
    <SimFrame
      title="Một token nhìn lại các token trước nó"
      caption={
        <>
          Mô phỏng: mỗi chữ có hai vector bốn số đặt tay, một để hỏi (query) và một để được tìm (key). Trọng số là softmax của tích vô hướng
          chia căn bậc hai của 4. Mô hình thật tự học các vector này, có hàng nghìn chiều và nhiều đầu attention chạy song song.
        </>
      }
    >
      <div className="sim-controls">
        <Seg
          label="Câu"
          value={ending}
          options={[
            { value: 'no', label: '... vì nó no' },
            { value: 'uon', label: '... vì nó ươn' },
          ]}
          onChange={(v) => {
            setEnding(v);
            setSel(tokens.length - 1);
          }}
        />
      </div>

      <p className="sim-label mt-4">Chọn một chữ để xem nó chú ý vào đâu</p>
      <div className="flex flex-wrap gap-1.5">
        {tokens.map((t, i) => (
          <button key={`${t}-${i}`} type="button" className="sim-btn" aria-pressed={i === sel} onClick={() => setSel(i)}>
            {t}
          </button>
        ))}
      </div>

      <ul className="m-0 mt-4 list-none space-y-1 p-0">
        {tokens.map((t, j) => (
          <li key={`${t}-${j}`} className="grid grid-cols-[4rem_1fr_3.4rem] items-center gap-2 text-[0.85rem]">
            <span className={j > sel ? 'text-[var(--text-muted)]' : j === best ? 'font-semibold' : ''}>{t}</span>
            <span className="h-3 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
              <span className="block h-full rounded-full bg-[var(--data-1)]" style={{ width: `${row[j] * 100}%` }} />
            </span>
            <span className="sim-num text-right text-[var(--text-secondary)]">{j > sel ? 'chưa có' : `${fmt(row[j] * 100, 0)}%`}</span>
          </li>
        ))}
      </ul>

      <p className="m-0 mt-3 text-[0.85rem] text-[var(--text-secondary)]">
        Chữ "{tokens[sel]}" dồn nhiều chú ý nhất vào "{tokens[best]}". Các chữ phía sau nó chưa xuất hiện nên không được nhìn tới.
      </p>

      <details className="mt-4">
        <summary className="cursor-pointer text-[0.82rem] font-semibold text-[var(--accent)]">Xem cả bảng trọng số</summary>
        <div className="mt-3 overflow-x-auto">
          <table className="border-separate border-spacing-[2px] text-[0.62rem] sm:text-[0.7rem]">
            <thead>
              <tr>
                <th />
                {tokens.map((t, j) => (
                  <th key={j} className="px-0 font-normal text-[var(--text-muted)] sm:px-1">
                    {t}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {weights.map((r, i) => (
                <tr key={i}>
                  <th className={`pr-1 text-right font-normal sm:pr-2 ${i === sel ? 'text-[var(--accent)]' : 'text-[var(--text-muted)]'}`}>{tokens[i]}</th>
                  {r.map((w, j) => (
                    <td
                      key={j}
                      className="h-6 w-7 rounded text-center sm:h-7 sm:w-9"
                      style={{
                        background: j <= i ? `color-mix(in srgb, var(--data-1) ${Math.round(w * 100)}%, var(--bg-subtle))` : 'transparent',
                        color: w > 0.5 ? '#fff' : 'var(--text-secondary)',
                        outline: i === sel ? '1px solid var(--accent)' : undefined,
                      }}
                    >
                      {j <= i ? fmt(w * 100, 0) : ''}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="m-0 mt-2 text-[0.75rem] text-[var(--text-muted)]">Mỗi hàng là một chữ đang hỏi, mỗi cột là một chữ được nhìn tới. Số là phần trăm.</p>
        </div>
      </details>
    </SimFrame>
  );
};

export default AttentionSim;
