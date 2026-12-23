import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, BookOpen, Compass, GitBranch, ShieldCheck } from 'lucide-react';
import { curriculum, loadModelSelection } from '../../lib/contentLoader';
import type { ModelSelectionGuide } from '../../types/curriculum';

export const ModelSelectorPage: React.FC = () => {
  const [guide, setGuide] = useState<ModelSelectionGuide | null>(null);
  const [selectedDomainId, setSelectedDomainId] = useState<string>('');
  const [selectedConstraintId, setSelectedConstraintId] = useState<string>('');

  useEffect(() => {
    loadModelSelection().then((data) => {
      setGuide(data);
      if (data && data.domains.length > 0) {
        setSelectedDomainId(data.domains[0].id);
        if (data.domains[0].constraints.length > 0) {
          setSelectedConstraintId(data.domains[0].constraints[0].id);
        }
      }
    });
  }, []);

  if (!guide) {
    return (
      <div className="py-12 text-center text-sm text-[var(--text-muted)]">
        Đang tải ma trận chọn mô hình...
      </div>
    );
  }

  const activeDomain =
    guide.domains.find((d) => d.id === selectedDomainId) ?? guide.domains[0];
  const activeRule =
    activeDomain?.constraints.find((c) => c.id === selectedConstraintId) ??
    activeDomain?.constraints[0];

  const handleDomainSelect = (domainId: string) => {
    setSelectedDomainId(domainId);
    const domain = guide.domains.find((d) => d.id === domainId);
    if (domain && domain.constraints.length > 0) {
      setSelectedConstraintId(domain.constraints[0].id);
    }
  };

  return (
    <div className="space-y-6">
      <header className="rounded-2xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--accent)] mb-2">
          <Compass className="h-4 w-4" />
          Applied AI Hub 2
        </div>
        <h1 className="text-2xl sm:text-3xl font-extrabold m-0">
          Hướng dẫn chọn thuật toán, metric và validation theo bài toán
        </h1>
        <p className="mt-2 text-sm text-[var(--text-secondary)] max-w-3xl">
          <strong>Nguyên tắc thực chiến:</strong> {guide.principle}
        </p>
      </header>

      <section className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 space-y-5">
        <div>
          <p className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2 m-0">
            Bước 1: Chọn nhóm bài toán và loại dữ liệu
          </p>
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {guide.domains.map((domain) => {
              const selected = domain.id === activeDomain?.id;
              return (
                <button
                  key={domain.id}
                  type="button"
                  onClick={() => handleDomainSelect(domain.id)}
                  className={`rounded-xl border p-3 text-left transition ${
                    selected
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-color)] bg-[var(--bg-subtle)]/50 hover:border-[var(--accent)]'
                  }`}
                >
                  <p className="font-semibold text-sm text-[var(--text-primary)] m-0">{domain.name}</p>
                  <p className="text-xs text-[var(--text-secondary)] m-0 mt-1 line-clamp-2">
                    {domain.description}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {activeDomain && (
          <div>
            <p className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)] mb-2 m-0">
              Bước 2: Chọn ràng buộc dữ liệu / sản phẩm thực tế ({activeDomain.name})
            </p>
            <div className="flex flex-wrap gap-2">
              {activeDomain.constraints.map((rule) => {
                const selected = rule.id === activeRule?.id;
                return (
                  <button
                    key={rule.id}
                    type="button"
                    onClick={() => setSelectedConstraintId(rule.id)}
                    className={`rounded-lg px-3 py-2 text-xs font-medium transition ${
                      selected
                        ? 'bg-[var(--accent)] text-[var(--on-accent)]'
                        : 'border border-[var(--border-color)] bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-[var(--accent)]'
                    }`}
                  >
                    {rule.label}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {activeRule && (
        <section
          aria-live="polite"
          className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-5 sm:p-6 space-y-5"
        >
          <div className="border-b border-[var(--border-color)] pb-3">
            <p className="text-xs text-[var(--accent)] font-semibold m-0">Khuyến nghị áp dụng</p>
            <h2 className="text-xl font-bold m-0 mt-1">
              {activeDomain.name}: {activeRule.label}
            </h2>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-[var(--accent)]/40 bg-[var(--accent-soft)]/50 p-4 space-y-2">
              <p className="text-xs font-bold uppercase tracking-wide text-[var(--accent)] m-0">
                Baseline ưu tiên chạy trước
              </p>
              <ul className="m-0 pl-4 space-y-1 text-sm font-medium text-[var(--text-primary)]">
                {activeRule.baseline.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>

            <div className="rounded-xl border border-[var(--border-color)] bg-[var(--bg-subtle)] p-4 space-y-2">
              <p className="text-xs font-bold uppercase tracking-wide text-[var(--text-secondary)] m-0">
                Ứng cử viên nâng cấp tiếp theo
              </p>
              <ul className="m-0 pl-4 space-y-1 text-sm text-[var(--text-primary)]">
                {activeRule.contenders.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2 text-sm">
            <div className="rounded-lg border border-[var(--border-color)] p-3.5 space-y-1">
              <p className="text-xs font-semibold text-[var(--success)] m-0">Ưu điểm chính</p>
              <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeRule.pros}</p>
            </div>
            <div className="rounded-lg border border-[var(--border-color)] p-3.5 space-y-1">
              <p className="text-xs font-semibold text-[var(--warning)] m-0">Nhược điểm và rủi ro cần lưu ý</p>
              <p className="text-[var(--text-secondary)] m-0 leading-relaxed">{activeRule.cons}</p>
            </div>
          </div>

          <div className="grid gap-4 md:grid-cols-2 text-sm">
            <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/50 p-3.5 space-y-1.5">
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)] m-0">
                <ShieldCheck className="h-4 w-4 text-[var(--accent)]" />
                Metric đánh giá nên chọn
              </p>
              <div className="flex flex-wrap gap-1.5">
                {activeRule.metrics.map((m) => (
                  <span
                    key={m}
                    className="rounded-md bg-[var(--bg-surface)] border border-[var(--border-color)] px-2.5 py-1 text-xs font-mono"
                  >
                    {m}
                  </span>
                ))}
              </div>
            </div>

            <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/50 p-3.5 space-y-1.5">
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)] m-0">
                <GitBranch className="h-4 w-4 text-[var(--accent)]" />
                Chiến lược chia dữ liệu và Validation
              </p>
              <p className="text-xs text-[var(--text-secondary)] m-0 leading-relaxed">
                {activeRule.validation}
              </p>
            </div>
          </div>

          <div className="rounded-lg border border-[var(--border-color)] bg-[var(--bg-subtle)]/70 p-3.5 text-xs space-y-1">
            <p className="inline-flex items-center gap-1 font-semibold text-[var(--text-primary)] m-0">
              <ArrowRight className="h-3.5 w-3.5 text-[var(--accent)]" />
              Thử nghiệm tiếp theo sau Baseline
            </p>
            <p className="text-[var(--text-secondary)] m-0 leading-relaxed">
              {activeRule.experimentNext}
            </p>
          </div>

          {activeRule.lessonIds.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs pt-1">
              <span className="inline-flex items-center gap-1 font-medium text-[var(--text-secondary)]">
                <BookOpen className="h-3.5 w-3.5" />
                Bài học chi tiết liên quan:
              </span>
              {activeRule.lessonIds.map((lid) => {
                const lessonMeta = curriculum.lessons.find((l) => l.id === lid);
                return (
                  <Link
                    key={lid}
                    to={`/lesson/${lid}`}
                    className="rounded border border-[var(--border-color)] bg-[var(--bg-subtle)] px-2.5 py-1 hover:border-[var(--accent)] hover:text-[var(--accent)]"
                  >
                    {lessonMeta ? `${lid.toUpperCase()}: ${lessonMeta.title}` : lid}
                  </Link>
                );
              })}
            </div>
          )}
        </section>
      )}
    </div>
  );
};
