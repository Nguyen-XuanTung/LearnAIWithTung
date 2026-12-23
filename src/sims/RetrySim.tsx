import React, { useMemo, useState } from 'react';
import { RETRY_DEFAULTS, simulateRetry, type RetryStrategy } from './math/agent';
import { Seg, SimFrame } from './ui';
import type { SimProps } from './registry';

const LABEL: Record<RetryStrategy, string> = {
  none: 'Không thử lại',
  immediate: 'Thử lại ngay',
  backoff: 'Chờ tăng dần',
  jitter: 'Chờ tăng dần, lệch ngẫu nhiên',
};

const STRATEGIES: RetryStrategy[] = ['none', 'immediate', 'backoff', 'jitter'];

const RetrySim: React.FC<SimProps> = () => {
  const [strategy, setStrategy] = useState<RetryStrategy>('immediate');
  const all = useMemo(() => STRATEGIES.map((s) => simulateRetry(s)), []);
  const r = all[STRATEGIES.indexOf(strategy)];
  const p = RETRY_DEFAULTS;
  const H = 120;
  const TOP = 12;
  const maxLoad = p.clients;
  const n = r.load.length;

  return (
    <SimFrame
      title="Thử lại khi dịch vụ sập"
      caption={
        <>
          Mô phỏng: {p.clients} agent cùng gọi một dịch vụ lúc 0 giây. Dịch vụ sập {p.outage} giây đầu, sau đó mỗi nửa giây chỉ trả lời được{' '}
          {p.capacity} yêu cầu. Mỗi agent thử tối đa {p.maxAttempts} lần. Thời gian tính theo từng nửa giây cho dễ nhìn.
        </>
      }
    >
      <div className="sim-controls">
        <Seg label="Cách thử lại" value={strategy} options={STRATEGIES.map((s) => ({ value: s, label: LABEL[s] }))} onChange={setStrategy} />
      </div>

      <p className="sim-label mt-4">Số yêu cầu gửi tới dịch vụ mỗi nửa giây</p>
      {/* Labels sit in a strip above the bars (TOP), so a full bar of 40 cannot hide them. */}
      <svg viewBox={`0 0 ${n * 10} ${TOP + H + 18}`} className="block w-full" role="img" aria-label={`Tải lên dịch vụ theo thời gian, cách ${LABEL[strategy]}`}>
        <text x={3} y={9} fontSize="8" fill="var(--danger)">
          dịch vụ sập
        </text>
        <g transform={`translate(0 ${TOP})`}>
          <rect x={0} y={0} width={(p.outage / 0.5) * 10} height={H} fill="var(--danger-soft)" />
          <line x1={0} x2={n * 10} y1={H - (p.capacity / maxLoad) * H} y2={H - (p.capacity / maxLoad) * H} stroke="var(--text-muted)" strokeDasharray="3 2" strokeWidth="0.8" />
          <text x={n * 10 - 2} y={H - (p.capacity / maxLoad) * H - 3} fontSize="7" textAnchor="end" fill="var(--text-muted)">
            sức chứa
          </text>
          {r.load.map((v, i) => (
            <rect key={i} x={i * 10 + 1.5} y={H - (v / maxLoad) * H} width={7} height={(v / maxLoad) * H} rx="1" fill="var(--data-1)" />
          ))}
          <line x1={0} x2={n * 10} y1={H} y2={H} stroke="var(--border-strong)" strokeWidth="0.8" />
          {[0, 5, 10, 15].map((t) => (
            <text key={t} x={t * 20} y={H + 12} fontSize="8" textAnchor={t === 0 ? 'start' : t === 15 ? 'end' : 'middle'} fill="var(--text-muted)">
              {t}s
            </text>
          ))}
        </g>
      </svg>

      {/* A list, not a table: five columns do not fit a 390px phone without sideways scrolling. */}
      <ul className="m-0 mt-4 list-none p-0 text-[0.82rem]" aria-label="Kết quả của bốn cách thử lại">
        {all.map((x) => (
          <li key={x.strategy} className={`border-t border-[var(--border-color)] py-1.5 ${x.strategy === strategy ? 'font-semibold' : ''}`}>
            <span>{LABEL[x.strategy]}</span>
            <span className="sim-num block text-[var(--text-muted)]">
              thành công {x.succeeded}/{p.clients}, {x.totalRequests} yêu cầu, đợt dồn lớn nhất {x.peak},{' '}
              {x.doneAt === null ? 'chưa xong' : `xong lúc ${String(x.doneAt).replace('.', ',')} s`}
            </span>
          </li>
        ))}
      </ul>
      <p className="m-0 mt-2 text-[0.75rem] text-[var(--text-muted)]">"Đợt dồn lớn nhất" không tính đợt đầu tiên, vì đợt đầu giống nhau ở mọi cách.</p>
    </SimFrame>
  );
};

export default RetrySim;
