import React, { useState } from 'react';
import { fitContext, type ContextTurn, type OverflowStrategy } from './math/agent';
import { Seg, SimFrame } from './ui';
import type { SimProps } from './registry';

const START: ContextTurn[] = [
  { id: 1, label: 'Lượt 1: hỏi về đề bài', tokens: 600, kind: 'turn' },
  { id: 2, label: 'Lượt 2: hỏi về dữ liệu', tokens: 600, kind: 'turn' },
];

const nf = (n: number) => n.toLocaleString('vi-VN');

const ContextWindow: React.FC<SimProps> = () => {
  const [windowSize, setWindowSize] = useState('8000');
  const [strategy, setStrategy] = useState<OverflowStrategy>('compact');
  const [turns, setTurns] = useState<ContextTurn[]>(START);
  const [nextId, setNextId] = useState(3);

  const b = fitContext(Number(windowSize), turns, strategy);
  const scale = (n: number) => `${(n / Math.max(b.window, b.used)) * 100}%`;

  const add = (label: string, tokens: number, kind: ContextTurn['kind']) => {
    setTurns((t) => [...t, { id: nextId, label: `${kind === 'tool' ? 'Công cụ' : `Lượt ${nextId}`}: ${label}`, tokens, kind }]);
    setNextId((n) => n + 1);
  };

  const segs = [
    ...b.fixed.map((f) => ({ key: f.label, tokens: f.tokens, color: 'var(--border-strong)', label: f.label })),
    ...b.turns.map((t) => ({
      key: `t${t.id}`,
      tokens: t.tokens,
      color: t.kind === 'summary' ? 'var(--data-2)' : t.kind === 'tool' ? 'var(--data-3)' : 'var(--data-1)',
      label: t.label,
    })),
    { key: 'out', tokens: b.reserveOutput, color: 'repeating-linear-gradient(45deg, var(--bg-subtle) 0 4px, var(--border-strong) 4px 6px)', label: 'Chừa cho câu trả lời' },
  ];

  return (
    <SimFrame
      title="Cửa sổ ngữ cảnh đầy dần"
      caption={
        <>
          Mô phỏng: số token là giả định cho dễ thấy. Cửa sổ của các mô hình hiện nay lớn hơn nhiều, nhưng mọi thứ gửi cho mô hình trong một
          lần gọi vẫn phải nằm gọn trong một giới hạn, kể cả phần chừa cho câu trả lời.
        </>
      }
    >
      <div className="sim-controls">
        <Seg
          label="Kích thước cửa sổ"
          value={windowSize}
          options={[
            { value: '6000', label: '6.000' },
            { value: '8000', label: '8.000' },
            { value: '16000', label: '16.000' },
          ]}
          onChange={setWindowSize}
        />
        <Seg
          label="Khi bị tràn"
          value={strategy}
          options={[
            { value: 'none', label: 'Không xử lý' },
            { value: 'drop_oldest', label: 'Bỏ mục cũ nhất' },
            { value: 'compact', label: 'Tóm tắt mục cũ' },
          ]}
          onChange={setStrategy}
        />
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        <button type="button" className="sim-btn" onClick={() => add('hỏi đáp thêm', 600, 'turn')}>
          Thêm một lượt hỏi đáp (600)
        </button>
        <button type="button" className="sim-btn" onClick={() => add('đọc nguyên file CSV', 2500, 'tool')}>
          Thêm kết quả công cụ lớn (2.500)
        </button>
        <button
          type="button"
          className="sim-btn"
          onClick={() => {
            setTurns(START);
            setNextId(3);
          }}
        >
          Làm lại
        </button>
      </div>

      <p className="sim-label mt-4">
        Đang dùng {nf(b.used)} / {nf(b.window)} token
        {b.overflow && <span className="ml-1 font-semibold text-[var(--danger)]">· vượt {nf(b.used - b.window)}</span>}
      </p>
      <div className="relative h-8 overflow-hidden rounded-lg border border-[var(--border-color)] bg-[var(--bg-surface)]" role="img" aria-label="Phân bổ token trong cửa sổ">
        <div className="flex h-full">
          {segs.map((s) => (
            <span key={s.key} title={`${s.label}: ${nf(s.tokens)}`} className="h-full border-r border-[var(--chart-surface)]" style={{ width: scale(s.tokens), background: s.color }} />
          ))}
        </div>
        {b.used > b.window && (
          <span className="absolute inset-y-0 border-l-2 border-dashed border-[var(--danger)]" style={{ left: scale(b.window) }} aria-hidden="true" />
        )}
      </div>
      <p className="m-0 mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[0.75rem] text-[var(--text-secondary)]">
        {[
          ['var(--border-strong)', 'Hướng dẫn và công cụ'],
          ['var(--data-1)', 'Hội thoại'],
          ['var(--data-3)', 'Kết quả công cụ'],
          ['var(--data-2)', 'Bản tóm tắt'],
        ].map(([c, l]) => (
          <span key={l} className="inline-flex items-center gap-1">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: c }} aria-hidden="true" />
            {l}
          </span>
        ))}
      </p>

      {b.note && (
        <p className={`m-0 mt-3 rounded-lg px-3 py-2 text-[0.85rem] ${b.overflow ? 'bg-[var(--danger-soft)] text-[var(--danger)]' : 'bg-[var(--warning-soft)] text-[var(--text-primary)]'}`}>
          {b.note}
        </p>
      )}

      <ul className="m-0 mt-3 list-none space-y-1 p-0 text-[0.83rem]">
        {b.removed.map((t) => (
          <li key={`r${t.id}`} className="flex justify-between gap-3 text-[var(--text-muted)] line-through">
            <span>{t.label}</span>
            <span className="sim-num">{nf(t.tokens)}</span>
          </li>
        ))}
        {b.turns.map((t) => (
          <li key={`k${t.id}`} className="flex justify-between gap-3">
            <span>{t.label}</span>
            <span className="sim-num text-[var(--text-secondary)]">{nf(t.tokens)}</span>
          </li>
        ))}
      </ul>
    </SimFrame>
  );
};

export default ContextWindow;
