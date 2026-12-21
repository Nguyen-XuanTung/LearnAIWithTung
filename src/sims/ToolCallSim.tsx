import React, { useState } from 'react';
import { Seg, SimFrame } from './ui';
import type { SimProps } from './registry';

type Who = 'user' | 'app' | 'model' | 'tool';

interface Msg {
  who: Who;
  title: string;
  body: string;
  note?: string;
}

const WHO: Record<Who, string> = {
  user: 'Người dùng',
  app: 'Ứng dụng',
  model: 'Mô hình',
  tool: 'Hàm get_schedule',
};

const TOOL_SPEC = `{
  "name": "get_schedule",
  "description": "Lấy lịch học của sinh viên trong một ngày",
  "input_schema": {
    "type": "object",
    "properties": { "date": { "type": "string", "description": "Ngày dạng YYYY-MM-DD" } },
    "required": ["date"]
  }
}`;

const SCHEDULE = `{
  "date": "2026-12-21",
  "classes": [
    { "time": "07:00", "subject": "Xử lý ảnh", "room": "P.301" },
    { "time": "13:00", "subject": "Học máy", "room": "P.208" }
  ]
}`;

const start: Msg[] = [
  { who: 'user', title: 'Câu hỏi', body: 'Thứ hai tuần này mình có lịch học gì?' },
  {
    who: 'app',
    title: 'Gửi cho mô hình: câu hỏi, ngày hôm nay và mô tả công cụ',
    body: `Hôm nay: 2026-12-21 (thứ hai)\nCông cụ có thể dùng:\n${TOOL_SPEC}`,
    note: 'Mô hình không biết hôm nay là ngày nào nếu ứng dụng không nói.',
  },
];

const callOk: Msg = {
  who: 'model',
  title: 'Trả về yêu cầu gọi công cụ (chưa có câu trả lời)',
  body: '{ "type": "tool_use", "name": "get_schedule", "input": { "date": "2026-12-21" } }',
  note: 'Mô hình chỉ viết ra yêu cầu. Nó không tự chạy được hàm.',
};
const run: Msg = { who: 'app', title: 'Kiểm tra tham số, chạy hàm thật', body: 'get_schedule(date="2026-12-21")' };
const final: Msg = {
  who: 'model',
  title: 'Câu trả lời cuối',
  body: 'Thứ hai 21/12 bạn có hai buổi: 7:00 Xử lý ảnh ở P.301 và 13:00 Học máy ở P.208.',
};
const resultBack = (body: string): Msg => ({
  who: 'app',
  title: 'Gửi kết quả lại cho mô hình (tool_result)',
  body,
  note: 'Lần gọi thứ hai mang theo toàn bộ hội thoại cộng kết quả công cụ.',
});

const SCENARIOS: Record<string, Msg[]> = {
  ok: [...start, callOk, run, { who: 'tool', title: 'Kết quả', body: SCHEDULE }, resultBack(SCHEDULE), final],
  badArg: [
    ...start,
    { ...callOk, body: '{ "type": "tool_use", "name": "get_schedule", "input": { "date": "thứ hai" } }' },
    {
      who: 'app',
      title: 'Kiểm tra tham số: sai định dạng, không chạy hàm',
      body: '{ "is_error": true, "content": "date phải có dạng YYYY-MM-DD, ví dụ 2026-12-21" }',
      note: 'Lỗi được gửi lại cho mô hình như một kết quả công cụ, kèm gợi ý sửa.',
    },
    { ...callOk, title: 'Gọi lại với tham số đã sửa' },
    run,
    { who: 'tool', title: 'Kết quả', body: SCHEDULE },
    resultBack(SCHEDULE),
    final,
  ],
  toolDown: [
    ...start,
    callOk,
    run,
    { who: 'tool', title: 'Lỗi', body: '{ "error": "Không kết nối được hệ thống lịch" }' },
    resultBack('{ "is_error": true, "content": "Không kết nối được hệ thống lịch, thử lại sau" }'),
    {
      who: 'model',
      title: 'Câu trả lời cuối',
      body: 'Mình chưa lấy được lịch vì hệ thống lịch đang lỗi kết nối. Bạn thử lại sau ít phút nhé.',
      note: 'Có lỗi thật trong kết quả nên mô hình báo lỗi, thay vì bịa ra một lịch học.',
    },
  ],
};

const COLORS: Record<Who, string> = {
  user: 'var(--text-secondary)',
  app: 'var(--text-primary)',
  model: 'var(--accent)',
  tool: 'var(--success)',
};

const ToolCallSim: React.FC<SimProps> = () => {
  const [scenario, setScenario] = useState('ok');
  const [shown, setShown] = useState(1);
  const msgs = SCENARIOS[scenario];
  const visible = msgs.slice(0, shown);
  const modelCalls = visible.filter((m) => m.who === 'app' && (m.title.startsWith('Gửi'))).length;

  return (
    <SimFrame
      title="Một lần gọi công cụ, từng bước"
      caption="Mô phỏng: kịch bản viết sẵn, không gọi mô hình thật. Tên trường JSON rút gọn theo kiểu chung; mỗi nhà cung cấp API đặt tên hơi khác nhưng cùng cấu trúc."
    >
      <div className="sim-controls">
        <Seg
          label="Kịch bản"
          value={scenario}
          options={[
            { value: 'ok', label: 'Bình thường' },
            { value: 'badArg', label: 'Tham số sai' },
            { value: 'toolDown', label: 'Công cụ lỗi' },
          ]}
          onChange={(v) => {
            setScenario(v);
            setShown(1);
          }}
        />
      </div>

      <ol className="m-0 mt-4 list-none space-y-2 p-0">
        {visible.map((m, i) => (
          <li key={i} className="rounded-lg border border-[var(--border-color)] px-3 py-2">
            <p className="m-0 flex flex-wrap items-baseline gap-x-2 text-[0.8rem]">
              <span className="font-semibold" style={{ color: COLORS[m.who] }}>
                {WHO[m.who]}
              </span>
              <span className="text-[var(--text-secondary)]">{m.title}</span>
            </p>
            <pre className="m-0 mt-1.5 overflow-x-auto whitespace-pre-wrap break-words rounded-md bg-[var(--bg-subtle)] px-2.5 py-1.5 text-[0.76rem] leading-relaxed">
              {m.body}
            </pre>
            {m.note && <p className="m-0 mt-1.5 text-[0.78rem] text-[var(--text-muted)]">{m.note}</p>}
          </li>
        ))}
      </ol>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button type="button" className="sim-btn primary" onClick={() => setShown((s) => s + 1)} disabled={shown >= msgs.length}>
          Bước tiếp
        </button>
        <button type="button" className="sim-btn" onClick={() => setShown(msgs.length)} disabled={shown >= msgs.length}>
          Hiện hết
        </button>
        <button type="button" className="sim-btn" onClick={() => setShown(1)} disabled={shown === 1}>
          Làm lại
        </button>
        <span className="text-[0.8rem] text-[var(--text-muted)]">
          Bước {shown}/{msgs.length} · đã gọi mô hình {modelCalls} lần
        </span>
      </div>
    </SimFrame>
  );
};

export default ToolCallSim;
