import { describe, expect, it, vi } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { LessonReaderPage } from '../../src/features/lesson-reader/LessonReaderPage';
import { LessonNotesPanel } from '../../src/features/notes/LessonNotesPanel';
import { QuizPanel } from '../../src/features/quizzes/QuizPanel';
import { ExercisePanel } from '../../src/features/quizzes/ExercisePanel';
import { progressRepo } from '../../src/storage/progressRepository';
import type { CodingExercise, QuizQuestion } from '../../src/types/curriculum';

describe('QuizPanel, ExercisePanel, and LessonReader integration', () => {
  it('submits quiz, shows explanation, and suggests completion', () => {
    const onSubmitted = vi.fn();
    const onMark = vi.fn();
    const qs: QuizQuestion[] = [
      {
        id: 'q1',
        type: 'single_choice',
        question: 'Công thức chuẩn hóa Z-score chia cho đại lượng nào?',
        options: ['Độ lệch chuẩn', 'Tổng mẫu'],
        correctAnswer: 0,
        explanation: 'Z-score chia hiệu (x - mu) cho độ lệch chuẩn sigma.',
      },
    ];

    render(
      <QuizPanel
        lessonId="fnd-02"
        questions={qs}
        onSubmitted={onSubmitted}
        onMarkCompletedSuggested={onMark}
      />,
    );

    fireEvent.click(screen.getByLabelText('Độ lệch chuẩn'));
    fireEvent.click(screen.getByRole('button', { name: 'Nộp bài kiểm tra' }));

    expect(onSubmitted).toHaveBeenCalledWith(1, 1, []);
    expect(screen.getByText(/Z-score chia hiệu/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Đánh dấu đã hoàn thành bài học' }));
    expect(onMark).toHaveBeenCalled();
  });

  it('reveals hints step-by-step and toggles reference solution in ExercisePanel', () => {
    const onToggle = vi.fn();
    const exercises: CodingExercise[] = [
      {
        id: 'ex1',
        title: 'Chuẩn hóa vector',
        prompt: 'Tính vector đơn vị',
        starterCode: 'def unit(v): pass',
        sampleInput: '[3, 4]',
        sampleOutput: '[0.6, 0.8]',
        hints: ['Tính norm L2 trước', 'Chia vector cho norm'],
        solution: 'return v / np.linalg.norm(v)',
      },
    ];

    render(<ExercisePanel exercises={exercises} completedIds={[]} onToggleDone={onToggle} />);
    expect(screen.queryByText(/return v \/ np\.linalg\.norm/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Xem gợi ý/ }));
    expect(screen.getByText(/Tính norm L2 trước/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Xem lời giải mẫu/ }));
    expect(screen.getByText(/return v \/ np\.linalg\.norm/)).toBeInTheDocument();
  });

  it('renders LessonReaderPage for fnd-01 with title, KaTeX, TOC buttons, and navigation links', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    const { container } = render(
      <MemoryRouter initialEntries={['/lesson/fnd-01']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
          <Route path="/" element={<div>Dashboard Fallback</div>} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('heading', { name: /Python dành cho Machine Learning/i })).toBeInTheDocument();
    expect(screen.getByText(/Bài sau/i)).toBeInTheDocument();

    // Clicking TOC button scrolls without navigating away to '/'
    const tocBtn = container.querySelector('aside button');
    expect(tocBtn).not.toBeNull();
    fireEvent.click(tocBtn!);
    expect(screen.queryByText('Dashboard Fallback')).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Python dành cho Machine Learning/i })).toBeInTheDocument();
  });

  it('renders KaTeX in QuizPanel & ExercisePanel and resets QuizPanel on lessonId change', () => {
    const onSubmitted = vi.fn();
    const qsA: QuizQuestion[] = [
      {
        id: 'qa',
        type: 'single_choice',
        question: 'Tính giá trị $x^2 + 1$ tại $x=2$',
        options: ['$5$', '$3$'],
        correctAnswer: 0,
        explanation: 'Vì $2^2 + 1 = 5$.',
      },
    ];
    const qsB: QuizQuestion[] = [
      {
        id: 'qb',
        type: 'single_choice',
        question: 'Ma trận đơn vị $I_2$ có định thức bằng mấy?',
        options: ['$0$', '$1$'],
        correctAnswer: 1,
        explanation: 'Với $I_2$, $\\det(I_2) = 1$.',
      },
    ];

    const { container, rerender } = render(
      <QuizPanel lessonId="fnd-01" questions={qsA} onSubmitted={onSubmitted} />,
    );
    expect(container.querySelectorAll('.katex').length).toBeGreaterThanOrEqual(3);

    fireEvent.click(screen.getAllByRole('radio')[0]);
    fireEvent.click(screen.getByRole('button', { name: 'Nộp bài kiểm tra' }));
    expect(screen.getByText(/Kết quả:/)).toBeInTheDocument();

    rerender(<QuizPanel lessonId="fnd-02" questions={qsB} onSubmitted={onSubmitted} />);
    expect(screen.queryByText(/Kết quả:/)).not.toBeInTheDocument();

    const exRender = render(
      <ExercisePanel
        exercises={[
          {
            id: 'ex-math',
            title: 'Norm L2',
            prompt: 'Tính $\\|v\\|_2 = \\sqrt{x^2 + y^2}$',
            starterCode: 'pass',
            sampleInput: '[3, 4]',
            sampleOutput: '5.0',
            hints: ['Dùng công thức $\\sqrt{3^2 + 4^2}$'],
            solution: 'return 5.0',
          },
        ]}
        completedIds={[]}
        onToggleDone={vi.fn()}
      />,
    );
    expect(exRender.container.querySelector('.katex')).not.toBeNull();
  });

  it('does not overwrite saved notes on slow initial IndexedDB load', async () => {
    await progressRepo.saveNote('fnd-09', 'general', 'Ghi chú đã lưu từ trước');
    render(<LessonNotesPanel lessonId="fnd-09" />);

    await waitFor(() => {
      expect(screen.getByLabelText(/Ghi chú cá nhân/i)).toHaveValue('Ghi chú đã lưu từ trước');
    });

    const saved = await progressRepo.getNotesForLesson('fnd-09');
    expect(saved[0]?.content).toBe('Ghi chú đã lưu từ trước');
  });

  it('switches 3 learning tiers, lazily mounts Đào sâu DOM, updates TOC, and defaults code panel to core snippet', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    const { container } = render(
      <MemoryRouter initialEntries={['/lesson/fnd-01']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
          <Route path="/" element={<div>Dashboard Fallback</div>} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('heading', { name: /Python dành cho Machine Learning/i })).toBeInTheDocument();

    // Defaults to "Hiểu nhanh" tab, displays "Kiến thức cần nhớ", and keeps core/deep headings unmounted
    const quickTab = screen.getByRole('tab', { name: /Hiểu nhanh/i });
    const coreTab = screen.getByRole('tab', { name: /Nắm vững/i });
    const deepTab = screen.getByRole('tab', { name: /Đào sâu/i });
    expect(quickTab).toHaveAttribute('aria-selected', 'true');
    expect(coreTab).toHaveAttribute('aria-selected', 'false');
    expect(await screen.findByRole('heading', { name: /Kiến thức cần nhớ/i })).toBeInTheDocument();
    const tocAside = container.querySelector('aside');
    expect(tocAside?.textContent).toContain('Kiến thức cần nhớ');
    expect(screen.queryByRole('heading', { name: /Cấu trúc dữ liệu cốt lõi/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /Tài liệu tham khảo/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Mở tầng Đào sâu/i })).toBeInTheDocument();

    // CodeExamplePanel defaults to the first core snippet rather than full file
    const firstSnippetTab = await screen.findByRole('tab', { name: /Tiền xử lý bằng comprehension/i });
    expect(firstSnippetTab).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('tab', { name: /Toàn bộ \(fnd-01\.py\)/i })).toHaveAttribute('aria-selected', 'false');

    // Switching to "Nắm vững" renders core headings + single "Kiến thức cần nhớ" and collapsed Đào sâu
    fireEvent.click(screen.getByRole('button', { name: /Mở tầng Nắm vững/i }));
    expect(coreTab).toHaveAttribute('aria-selected', 'true');
    expect(await screen.findByRole('heading', { name: /Cấu trúc dữ liệu cốt lõi/i })).toBeInTheDocument();
    expect(screen.getAllByRole('heading', { name: /Kiến thức cần nhớ/i })).toHaveLength(1);
    const deepToggle = container.querySelector('#deep-dive-section button[aria-expanded]') as HTMLButtonElement | null;
    expect(deepToggle).not.toBeNull();
    expect(deepToggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('heading', { name: /Tài liệu tham khảo/i })).not.toBeInTheDocument();

    // Expanding Tầng 3 mounts Đào sâu and updates TOC
    fireEvent.click(deepToggle!);
    expect(deepToggle).toHaveAttribute('aria-expanded', 'true');
    expect(await screen.findByRole('heading', { name: /Tài liệu tham khảo/i })).toBeInTheDocument();
    expect(tocAside?.textContent).toContain('Tài liệu tham khảo');

    // Switching to Đào sâu tab keeps all 3 tiers visible; returning to Hiểu nhanh keeps Kiến thức cần nhớ
    fireEvent.click(deepTab);
    expect(deepTab).toHaveAttribute('aria-selected', 'true');
    expect(tocAside?.textContent).toContain('Tài liệu tham khảo');
    fireEvent.click(quickTab);
    expect(quickTab).toHaveAttribute('aria-selected', 'true');
    expect(tocAside?.textContent).toContain('Kiến thức cần nhớ');
    expect(tocAside?.textContent).not.toContain('Tài liệu tham khảo');
  });
});
