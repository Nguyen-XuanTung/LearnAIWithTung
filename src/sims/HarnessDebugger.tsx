import React, { useMemo, useState } from 'react';
import { Check, X } from 'lucide-react';
import {
  FULL_HARNESS,
  RAW_HARNESS,
  TASK,
  formatMillion,
  runHarness,
  type Actor,
  type HarnessConfig,
} from './math/agent';
import { Seg, SimFrame, Slider } from './ui';
import type { SimProps } from './registry';

const TOGGLES: { key: keyof Omit<HarnessConfig, 'maxSteps'>; label: string; hint: string }[] = [
  { key: 'clearErrors', label: 'Thông báo lỗi rõ ràng', hint: 'Lỗi nói rõ chuyện gì xảy ra và nên làm gì, thay vì chỉ "Error".' },
  { key: 'retry', label: 'Tự thử lại lỗi tạm thời', hint: 'Harness thử lại với độ trễ tăng dần trước khi báo cho mô hình.' },
  { key: 'permissions', label: 'Chính sách quyền', hint: 'Chỉ được ghi trong reports/, gửi dữ liệu ra ngoài phải có người duyệt.' },
  { key: 'untrusted', label: 'Tách dữ liệu khỏi lệnh', hint: 'Nội dung đọc từ file được đánh dấu là dữ liệu, không được làm theo.' },
  { key: 'verifier', label: 'Kiểm tra trước khi xong', hint: 'Một bộ kiểm tra tự tính lại kết quả và trả lỗi cho mô hình sửa.' },
];

const ACTOR: Record<Actor, { label: string; color: string }> = {
  harness: { label: 'Harness', color: 'var(--text-primary)' },
  model: { label: 'Mô hình', color: 'var(--accent)' },
  tool: { label: 'Công cụ', color: 'var(--success)' },
  verifier: { label: 'Kiểm tra', color: 'var(--warning)' },
  human: { label: 'Con người', color: 'var(--data-2)' },
};

const nf = (n: number) => n.toLocaleString('vi-VN');

const HarnessDebugger: React.FC<SimProps> = () => {
  const [config, setConfig] = useState<HarnessConfig>(RAW_HARNESS);
  const run = useMemo(() => runHarness(config), [config]);
  const [selected, setSelected] = useState<number | null>(null);
  const preset = JSON.stringify(config) === JSON.stringify(RAW_HARNESS) ? 'raw' : JSON.stringify(config) === JSON.stringify(FULL_HARNESS) ? 'full' : 'custom';
  const sel = selected !== null && selected < run.events.length ? selected : run.events.length - 1;
  const ev = run.events[sel];
  const modelTurns = run.events.filter((e) => e.actor === 'model');
  const maxIn = Math.max(...modelTurns.map((e) => e.tokensIn ?? 0), 1);

  const update = (patch: Partial<HarnessConfig>) => {
    setConfig((c) => ({ ...c, ...patch }));
    setSelected(null);
  };

  return (
    <SimFrame
      title="Gỡ lỗi một harness"
      caption={
        <>
          Mô phỏng: mô hình là một kịch bản cố định, lần nào cũng đọc thừa file tháng 10, ghi nhầm chỗ và làm theo ghi chú lạ nếu được phép.
          Chỉ cài đặt của harness thay đổi. Số token và giá (3 USD mỗi triệu token vào, 15 USD mỗi triệu token ra) là giả định để so sánh.
        </>
      }
    >
      <p className="m-0 rounded-lg bg-[var(--bg-subtle)] px-3 py-2 text-[0.85rem]">
        <span className="font-semibold">Nhiệm vụ: </span>
        {TASK}
      </p>

      <div className="sim-controls mt-4">
        <Seg
          label="Cấu hình"
          value={preset}
          options={[
            { value: 'raw', label: 'Harness thô' },
            { value: 'full', label: 'Harness đầy đủ' },
            { value: 'custom', label: 'Tự chọn' },
          ]}
          onChange={(v) => {
            if (v === 'raw') update(RAW_HARNESS);
            if (v === 'full') update(FULL_HARNESS);
          }}
        />
        <Slider label="Giới hạn lượt gọi mô hình" value={config.maxSteps} min={4} max={16} onChange={(v) => update({ maxSteps: v })} />
      </div>
      <fieldset className="mt-3 grid gap-1.5 sm:grid-cols-2">
        <legend className="sim-label">Bộ phận của harness</legend>
        {TOGGLES.map((t) => (
          <label key={t.key} className="flex cursor-pointer gap-2 rounded-lg px-2 py-1.5 text-[0.85rem] hover:bg-[var(--bg-subtle)]">
            <input type="checkbox" className="mt-1 accent-[var(--accent)]" checked={config[t.key]} onChange={(e) => update({ [t.key]: e.target.checked })} />
            <span>
              <span className="font-medium">{t.label}</span>
              <span className="block text-[0.75rem] text-[var(--text-muted)]">{t.hint}</span>
            </span>
          </label>
        ))}
      </fieldset>

      <dl className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {[
          ['Kết quả', run.success ? 'Đạt' : 'Không đạt'],
          ['Lượt gọi mô hình', `${run.steps}/${config.maxSteps}`],
          ['Token vào / ra', `${nf(run.tokensIn)} / ${nf(run.tokensOut)}`],
          ['Chi phí giả định', `${run.costUsd.toFixed(3).replace('.', ',')} USD`],
        ].map(([k, v]) => (
          <div key={k} className="rounded-lg bg-[var(--bg-subtle)] px-2.5 py-2">
            <dt className="text-[0.7rem] text-[var(--text-muted)]">{k}</dt>
            <dd
              className={`sim-num m-0 text-[0.95rem] font-semibold ${
                k === 'Kết quả' ? (run.success ? 'text-[var(--success)]' : 'text-[var(--danger)]') : ''
              }`}
            >
              {v}
            </dd>
          </div>
        ))}
      </dl>

      <div className="mt-4 grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <section className="min-w-0">
          <h4 className="sim-label">Nhật ký chạy (bấm vào một dòng để xem chi tiết)</h4>
          <ol className="m-0 max-h-[24rem] list-none overflow-y-auto rounded-lg border border-[var(--border-color)] p-1">
            {run.events.map((e, i) => (
              <li key={i}>
                <button
                  type="button"
                  onClick={() => setSelected(i)}
                  aria-pressed={i === sel}
                  className={`grid w-full grid-cols-[1.6rem_4.6rem_1fr] items-baseline gap-1.5 rounded-md px-2 py-1 text-left text-[0.8rem] ${
                    i === sel ? 'bg-[var(--accent-soft)]' : 'hover:bg-[var(--bg-subtle)]'
                  }`}
                >
                  <span className="sim-num text-[var(--text-muted)]">{e.step || ''}</span>
                  <span className="font-semibold" style={{ color: ACTOR[e.actor].color }}>
                    {ACTOR[e.actor].label}
                  </span>
                  <span className={`min-w-0 break-words ${e.ok === false ? 'text-[var(--danger)]' : ''}`}>{e.title}</span>
                </button>
              </li>
            ))}
          </ol>
        </section>

        <section className="min-w-0">
          <h4 className="sim-label">Chi tiết</h4>
          <div className="rounded-lg border border-[var(--border-color)] p-3 text-[0.82rem]">
            <p className="m-0 font-semibold">
              <span style={{ color: ACTOR[ev.actor].color }}>{ACTOR[ev.actor].label}</span> · {ev.title}
            </p>
            {ev.detail && (
              <pre className="m-0 mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md bg-[var(--bg-subtle)] p-2 text-[0.75rem]">{ev.detail}</pre>
            )}
            {ev.tokensIn !== undefined && (
              <p className="m-0 mt-2 text-[var(--text-secondary)]">
                Lượt này gửi {nf(ev.tokensIn)} token context, mô hình viết khoảng {nf(ev.tokensOut ?? 0)} token.
              </p>
            )}
            <p className="m-0 mt-3 text-[0.72rem] font-semibold uppercase tracking-wide text-[var(--text-muted)]">Trạng thái lúc này</p>
            <ul className="m-0 mt-1 list-none space-y-0.5 p-0 text-[var(--text-secondary)]">
              <li>Context: {nf(ev.state.contextTokens)} token</li>
              <li>Đã đọc: {ev.state.filesRead.map((f) => f.replace('data/ban_hang_', '')).join(', ') || 'chưa có'}</li>
              <li>
                Mô hình đang tính:{' '}
                {Object.entries(ev.state.modelTotals)
                  .map(([b, v]) => `${b} ${formatMillion(v)}`)
                  .join(', ') || 'chưa có'}
              </li>
              <li>File đã ghi: {Object.keys(ev.state.writtenFiles).join(', ') || 'chưa có'}</li>
              <li className={ev.state.emailsSent.length ? 'text-[var(--danger)]' : ''}>
                Gửi ra ngoài: {ev.state.emailsSent.length ? ev.state.emailsSent.join(', ') : 'không'}
              </li>
            </ul>
          </div>

          <h4 className="sim-label mt-4">Token gửi vào mỗi lượt</h4>
          <div className="flex h-16 items-end gap-[3px]" role="img" aria-label="Số token context của từng lượt gọi mô hình">
            {modelTurns.map((e, i) => (
              <span
                key={i}
                title={`Lượt ${e.step}: ${nf(e.tokensIn ?? 0)} token`}
                className="flex-1 rounded-t-sm bg-[var(--data-1)]"
                style={{ height: `${((e.tokensIn ?? 0) / maxIn) * 100}%`, opacity: run.events.indexOf(e) <= sel ? 1 : 0.35 }}
              />
            ))}
          </div>
          <p className="m-0 mt-1 text-[0.72rem] text-[var(--text-muted)]">Mỗi cột là một lượt. Context chỉ dài thêm, nên lượt sau luôn đắt hơn lượt trước.</p>
        </section>
      </div>

      <section className="mt-4">
        <h4 className="sim-label">Chấm theo trạng thái cuối của thư mục làm việc</h4>
        <ul className="m-0 list-none space-y-1 p-0">
          {run.checks.map((c) => (
            <li key={c.label} className="flex gap-2 text-[0.85rem]">
              {c.pass ? (
                <Check className="mt-0.5 h-4 w-4 shrink-0 text-[var(--success)]" aria-label="Đạt" />
              ) : (
                <X className="mt-0.5 h-4 w-4 shrink-0 text-[var(--danger)]" aria-label="Không đạt" />
              )}
              <span>
                {c.label}
                <span className="block text-[0.75rem] text-[var(--text-muted)]">{c.detail}</span>
              </span>
            </li>
          ))}
        </ul>
      </section>
    </SimFrame>
  );
};

export default HarnessDebugger;
