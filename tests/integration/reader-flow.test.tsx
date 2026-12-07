import { describe, expect, it, vi } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { LessonReaderPage } from '../../src/features/lesson-reader/LessonReaderPage';
import { LessonNotesPanel } from '../../src/features/notes/LessonNotesPanel';
import { QuizPanel } from '../../src/features/quizzes/QuizPanel';
import { ExercisePanel } from '../../src/features/quizzes/ExercisePanel';
import { LibrariesPage } from '../../src/features/hubs/LibrariesPage';
import { ModelSelectorPage } from '../../src/features/hubs/ModelSelectorPage';
import { CodeReadingLabPage } from '../../src/features/hubs/CodeReadingLabPage';
import { DebuggingLabPage } from '../../src/features/hubs/DebuggingLabPage';
import { ProjectsPage } from '../../src/features/hubs/ProjectsPage';
import { progressRepo } from '../../src/storage/progressRepository';
import type { CodingExercise, QuizQuestion } from '../../src/types/curriculum';

describe('QuizPanel, ExercisePanel, LessonReader v2, and Applied AI Hubs integration', () => {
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

  it('reveals hints step-by-step, exerciseType badge, and toggles highlighted reference solution in ExercisePanel', () => {
    const onToggle = vi.fn();
    const exercises: CodingExercise[] = [
      {
        id: 'ex1',
        exerciseType: 'modify_code',
        dataset: 'NumPy array',
        title: 'Chuẩn hóa vector',
        prompt: 'Tính vector đơn vị',
        starterCode: 'def unit(v): pass',
        sampleInput: '[3, 4]',
        sampleOutput: '[0.6, 0.8]',
        hints: ['Tính norm L2 trước', 'Chia vector cho norm'],
        solution: 'return v / np.linalg.norm(v)',
        explanation: 'Chia từng phần tử cho chuẩn Euclid.',
        rubric: ['Kiểm tra norm > 0'],
      },
    ];

    const { container } = render(
      <ExercisePanel exercises={exercises} completedIds={[]} onToggleDone={onToggle} />,
    );
    expect(screen.getByText(/Dạng B: Chỉnh sửa code/i)).toBeInTheDocument();
    expect(screen.getByText(/NumPy array/i)).toBeInTheDocument();
    expect(container.textContent).not.toContain('return v / np.linalg.norm(v)');

    fireEvent.click(screen.getByRole('button', { name: /Xem gợi ý/ }));
    expect(screen.getByText(/Tính norm L2 trước/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Xem lời giải mẫu/ }));
    expect(container.textContent).toContain('return v / np.linalg.norm(v)');
    expect(screen.getByText(/Chia từng phần tử cho chuẩn Euclid/)).toBeInTheDocument();
  });

  it('renders LessonReaderPage for ml-03 with library pills, Colab link, and verified stdout', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    render(
      <MemoryRouter initialEntries={['/lesson/ml-03']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(
      await screen.findByRole('heading', { name: /Hồi quy tuyến tính/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'pandas' })).toHaveAttribute(
      'href',
      '/libraries?q=pandas',
    );
    expect(screen.getByRole('link', { name: 'scikit-learn' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Mở trên Colab/i })).toBeInTheDocument();
    expect(screen.getByText(/Dạng A: Đọc code/i)).toBeInTheDocument();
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

  it('switches 3 v2 learning modes, lazily mounts Chuyên sâu DOM, updates TOC, and defaults code panel to first snippet', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    const { container } = render(
      <MemoryRouter initialEntries={['/lesson/fnd-01']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
          <Route path="/" element={<div>Dashboard Fallback</div>} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('heading', { name: /Python thực dụng cho AI/i })).toBeInTheDocument();

    const quickTab = screen.getByRole('tab', { name: /Học nhanh/i });
    const practiceTab = screen.getByRole('tab', { name: /Thực hành/i });
    const deepTab = screen.getByRole('tab', { name: /Chuyên sâu/i });
    expect(quickTab).toHaveAttribute('aria-selected', 'true');
    expect(practiceTab).toHaveAttribute('aria-selected', 'false');
    expect(await screen.findByRole('heading', { name: /Tổng kết nhanh/i })).toBeInTheDocument();

    const tocAside = container.querySelector('aside');
    expect(tocAside?.textContent).toContain('Tổng kết nhanh');
    expect(screen.queryByRole('heading', { name: /Giải thích code mẫu theo khối/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /Tài liệu chính thức/i })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Mở chế độ Chuyên sâu/i })).toBeInTheDocument();

    const firstSnippetTab = await screen.findByRole('tab', {
      name: /Tiền xử lý dữ liệu bằng function và comprehension/i,
    });
    expect(firstSnippetTab).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('tab', { name: /Toàn bộ \(fnd-01\.py\)/i })).toHaveAttribute(
      'aria-selected',
      'false',
    );

    fireEvent.click(screen.getByRole('button', { name: /Mở chế độ Thực hành/i }));
    expect(practiceTab).toHaveAttribute('aria-selected', 'true');
    expect(
      await screen.findByRole('heading', { name: /Giải thích code mẫu theo khối/i }),
    ).toBeInTheDocument();
    expect(screen.getAllByRole('heading', { name: /Tổng kết nhanh/i })).toHaveLength(1);
    const deepToggle = container.querySelector(
      '#deep-dive-section button[aria-expanded]',
    ) as HTMLButtonElement | null;
    expect(deepToggle).not.toBeNull();
    expect(deepToggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('heading', { name: /Tài liệu chính thức/i })).not.toBeInTheDocument();

    fireEvent.click(deepToggle!);
    expect(deepToggle).toHaveAttribute('aria-expanded', 'true');
    expect(
      await screen.findByRole('heading', { name: /Tài liệu chính thức/i }),
    ).toBeInTheDocument();
    expect(tocAside?.textContent).toContain('Tài liệu chính thức');

    fireEvent.click(deepTab);
    expect(deepTab).toHaveAttribute('aria-selected', 'true');
    expect(tocAside?.textContent).toContain('Tài liệu chính thức');
    fireEvent.click(quickTab);
    expect(quickTab).toHaveAttribute('aria-selected', 'true');
    expect(tocAside?.textContent).toContain('Tổng kết nhanh');
    expect(tocAside?.textContent).not.toContain('Tài liệu chính thức');
  });

  it('smoke renders all 5 Applied AI Hub pages cleanly', async () => {
    render(
      <MemoryRouter>
        <LibrariesPage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole('heading', { name: /Từ điển Thư viện Python cho Applied AI/i }),
    ).toBeInTheDocument();

    render(
      <MemoryRouter>
        <ModelSelectorPage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole('heading', { name: /Hướng dẫn chọn thuật toán/i }),
    ).toBeInTheDocument();

    render(
      <MemoryRouter>
        <CodeReadingLabPage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole('heading', { name: /Phòng Luyện Đọc và Kiểm Chứng Code AI/i }),
    ).toBeInTheDocument();

    render(
      <MemoryRouter>
        <DebuggingLabPage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole('heading', { name: /Debugging Lab Thực Chiến/i }),
    ).toBeInTheDocument();

    render(
      <MemoryRouter>
        <ProjectsPage />
      </MemoryRouter>,
    );
    expect(
      await screen.findByRole('heading', { name: /Dự án Thực hành End-to-End/i }),
    ).toBeInTheDocument();
  });
});
