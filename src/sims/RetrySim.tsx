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
      <svg viewBox={`0 0 ${n * 10} ${H + 18}`} className="block w-full" role="img" aria-label={`Tải lên dịch vụ theo thời gian, cách ${LABEL[strategy]}`}>
        <rect x={0} y={0} width={(p.outage / 0.5) * 10} height={H} fill="var(--danger-soft)" />
        <text x={3} y={11} fontSize="8" fill="var(--danger)">
          dịch vụ sập
        </text>
        <line x1={0} x2={n * 10} y1={H - (p.capacity / maxLoad) * H} y2={H - (p.capacity / maxLoad) * H} stroke="var(--text-muted)" strokeDasharray="3 2" strokeWidth="0.8" />
        <text x={n * 10 - 2} y={H - (p.capacity / maxLoad) * H - 3} fontSize="7" textAnchor="end" fill="var(--text-muted)">
          sức chứa
        </text>
        {r.load.map((v, i) => (
          <rect key={i} x={i * 10 + 1.5} y={H - (v / maxLoad) * H} width={7} height={(v / maxLoad) * H} rx="1" fill="var(--data-1)" />
        ))}
        <line x1={0} x2={n * 10} y1={H} y2={H} stroke="var(--border-strong)" strokeWidth="0.8" />
        {[0, 5, 10, 15].map((t) => (
          <text key={t} x={Math.min(t * 20, n * 10 - 8)} y={H + 12} fontSize="8" fill="var(--text-muted)">
            {t}s
          </text>
        ))}
      </svg>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[28rem] text-left text-[0.82rem]">
          <thead>
            <tr className="text-[var(--text-muted)]">
              <th className="py-1 pr-2 font-medium">Cách thử lại</th>
              <th className="py-1 pr-2 text-right font-medium">Thành công</th>
              <th className="py-1 pr-2 text-right font-medium">Tổng yêu cầu</th>
              <th className="py-1 pr-2 text-right font-medium">Đợt dồn lớn nhất</th>
              <th className="py-1 text-right font-medium">Xong lúc</th>
            </tr>
          </thead>
          <tbody>
            {all.map((x) => (
              <tr key={x.strategy} className={`border-t border-[var(--border-color)] ${x.strategy === strategy ? 'font-semibold' : ''}`}>
                <td className="py-1 pr-2">{LABEL[x.strategy]}</td>
                <td className="sim-num py-1 pr-2 text-right">
                  {x.succeeded}/{p.clients}
                </td>
                <td className="sim-num py-1 pr-2 text-right">{x.totalRequests}</td>
                <td className="sim-num py-1 pr-2 text-right">{x.peak}</td>
                <td className="sim-num py-1 text-right">{x.doneAt === null ? 'chưa xong' : `${String(x.doneAt).replace('.', ',')} s`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="m-0 mt-2 text-[0.75rem] text-[var(--text-muted)]">"Đợt dồn lớn nhất" không tính đợt đầu tiên, vì đợt đầu giống nhau ở mọi cách.</p>
    </SimFrame>
  );
};

export default RetrySim;
