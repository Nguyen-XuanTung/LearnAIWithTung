import React from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ChevronDown } from 'lucide-react';
import { curriculum } from '../../lib/contentLoader';
import { SimBlock } from '../../sims/SimBlock';

interface PlaygroundItem {
  key: string;
  spec: string;
  title: string;
  what: string;
  lessonId: string;
}

const GROUPS: { title: string; items: PlaygroundItem[] }[] = [
  {
    title: 'Bên trong một LLM',
    items: [
      { key: 'tokenizer', spec: 'tokenizer', title: 'Tách token', what: 'Văn bản bị cắt thành token ra sao, và vì sao cùng một câu tiếng Việt có thể tốn nhiều token hơn.', lessonId: 'llm-03' },
      { key: 'next-token', spec: 'next-token', title: 'Đoán token tiếp theo', what: 'Tự tay chọn từng token và xem câu trả lời được ghép dần như thế nào.', lessonId: 'llm-02' },
      { key: 'sampling', spec: 'next-token controls', title: 'Temperature và top-p', what: 'Xoay temperature, cắt top-p, cho mô hình viết 20 lần và đếm số câu khác nhau.', lessonId: 'llm-10' },
      { key: 'vector-sim', spec: 'vector-sim', title: 'Embedding và độ tương đồng', what: 'Đặt một câu hỏi lên mặt phẳng và xem cụm từ nào gần nó nhất theo cosine.', lessonId: 'llm-04' },
      { key: 'attention', spec: 'attention', title: 'Attention', what: 'Một chữ nhìn lại các chữ trước nó với trọng số bao nhiêu, và đổi một chữ cuối thì thay đổi thế nào.', lessonId: 'llm-05' },
      { key: 'context-window', spec: 'context-window', title: 'Cửa sổ ngữ cảnh', what: 'Đổ thêm hội thoại và kết quả công cụ cho tới khi tràn, rồi thử bỏ bớt hoặc tóm tắt.', lessonId: 'llm-09' },
    ],
  },
  {
    title: 'Ứng dụng LLM',
    items: [
      { key: 'tool-call', spec: 'tool-call', title: 'Tool calling', what: 'Đi từng bước một lần gọi công cụ, kể cả khi tham số sai và khi công cụ lỗi.', lessonId: 'app-05' },
      { key: 'rag-pipeline', spec: 'rag-pipeline', title: 'Đường đi của RAG', what: 'Từ câu hỏi tới các đoạn tài liệu tìm được và prompt cuối cùng gửi cho mô hình.', lessonId: 'app-08' },
    ],
  },
  {
    title: 'Agent và harness',
    items: [
      { key: 'agent-loop', spec: 'agent-loop', title: 'Vòng lặp agent', what: 'Xem agent quan sát, quyết định và hành động qua từng vòng trên nhiệm vụ báo cáo doanh số.', lessonId: 'agt-02' },
      { key: 'harness-debugger', spec: 'harness-debugger', title: 'Gỡ lỗi harness', what: 'Cùng một mô hình, bật tắt từng bộ phận của harness và xem kết quả cuối đổi ra sao.', lessonId: 'hns-17' },
      { key: 'retry-strategies', spec: 'retry-strategies', title: 'Chiến lược thử lại', what: 'So sánh thử lại ngay, chờ tăng dần và chờ có lệch ngẫu nhiên khi một dịch vụ sập.', lessonId: 'hns-14' },
    ],
  },
];

const lessonTitle = (id: string) => curriculum.lessons.find((l) => l.id === id)?.title;

export const PlaygroundPage: React.FC = () => {
  const [params, setParams] = useSearchParams();
  const open = params.get('sim');

  return (
    <div className="mx-auto w-full max-w-[52rem]">
      <header className="mb-8">
        <h1 className="m-0 text-[2rem] font-semibold leading-tight tracking-[-0.02em]">Phòng mô phỏng</h1>
        <p className="m-0 mt-3 max-w-[38rem] font-[family-name:var(--font-reading)] text-[1.05rem] leading-relaxed text-[var(--text-secondary)]">
          Mỗi mô phỏng minh họa một ý trong bài học, với dữ liệu nhỏ để bạn kiểm tra được bằng tay. Tất cả chạy trên trình duyệt, không gọi
          mô hình thật và không cần khóa API. Phần tính toán của từng mô phỏng có kiểm thử tự động.
        </p>
      </header>

      {GROUPS.map((g) => (
        <section key={g.title} className="mb-10" aria-labelledby={`pg-${g.title}`}>
          <h2 id={`pg-${g.title}`} className="m-0 mb-2 text-[0.78rem] font-semibold uppercase tracking-[0.06em] text-[var(--text-muted)]">
            {g.title}
          </h2>
          <ul className="m-0 list-none divide-y divide-[var(--border-color)] p-0">
            {g.items.map((it) => {
              const isOpen = open === it.key;
              const title = lessonTitle(it.lessonId);
              return (
                <li key={it.key} className="py-1">
                  <button
                    type="button"
                    aria-expanded={isOpen}
                    onClick={() => setParams(isOpen ? {} : { sim: it.key }, { replace: true })}
                    className="group flex w-full items-start gap-3 rounded-lg px-2 py-3 text-left hover:bg-[var(--bg-surface)]"
                  >
                    <span className="min-w-0 flex-1">
                      <span className="block font-semibold text-[var(--text-primary)] group-hover:text-[var(--accent)]">{it.title}</span>
                      <span className="mt-0.5 block text-[0.9rem] leading-relaxed text-[var(--text-secondary)]">{it.what}</span>
                    </span>
                    <ChevronDown
                      className={`mt-1 h-4 w-4 shrink-0 text-[var(--text-muted)] transition-transform ${isOpen ? 'rotate-180' : ''}`}
                      aria-hidden="true"
                    />
                  </button>
                  {isOpen && (
                    <div className="px-1 pb-4">
                      <SimBlock spec={it.spec} />
                      {title && (
                        <p className="m-0 text-[0.85rem] text-[var(--text-secondary)]">
                          Giải thích đầy đủ trong bài{' '}
                          <Link to={`/lesson/${it.lessonId}`} className="font-medium text-[var(--accent)] underline underline-offset-2">
                            {title}
                          </Link>
                          .
                        </p>
                      )}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      ))}

      <p className="m-0 text-[0.85rem] text-[var(--text-muted)]">Các mô phỏng xử lý ảnh nằm ngay trong từng bài của môn Xử lý ảnh.</p>
    </div>
  );
};
