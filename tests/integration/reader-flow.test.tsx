import { describe, expect, it, onTestFinished, vi } from 'vitest';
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

// Every published lesson is now a lecture. The classic reader path (body plus a folded "Đọc thêm" part) is kept
// for old content, so one test serves pap-03 as it was before its V3 rewrite, saved under tests/fixtures.
const fixture = vi.hoisted(() => ({ classic: false }));
vi.mock('../../src/lib/contentLoader', async (importOriginal) => {
  const orig = await importOriginal<typeof import('../../src/lib/contentLoader')>();
  return {
    ...orig,
    loadLessonPayload: async (id: string) =>
      fixture.classic && id === 'pap-03'
        ? (await import('../fixtures/classic-lesson-pap-03.json')).default
        : orig.loadLessonPayload(id),
    loadExamplePayload: async (id: string) =>
      fixture.classic && id === 'pap-03'
        ? (await import('../fixtures/classic-example-pap-03.json')).default
        : orig.loadExamplePayload(id),
  };
});

describe('QuizPanel, ExercisePanel, single-flow LessonReader, and Applied AI Hubs integration', () => {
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

    expect(screen.getByRole('heading', { level: 1, name: /Hồi quy tuyến tính/i })).toBeInTheDocument();
    expect(await screen.findByRole('link', { name: 'pandas' })).toHaveAttribute(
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

  it('renders a classic lesson as one flow with further reading folded and code defaulting to the first snippet', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    fixture.classic = true;
    onTestFinished(() => {
      fixture.classic = false;
    });
    const { container } = render(
      <MemoryRouter initialEntries={['/lesson/pap-03']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(screen.getByRole('heading', { level: 1, name: /Tìm implementation chính thức/i })).toBeInTheDocument();
    // Main body and practice now live in the same flow, with no mode tabs.
    expect(await screen.findByRole('heading', { level: 2, name: /Tổng kết nhanh/i })).toBeInTheDocument();
    expect(screen.queryByRole('tablist', { name: /Chế độ học bài/i })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 2, name: /Giải thích code mẫu theo khối/i })).toBeInTheDocument();

    // The old deep tier is folded into "Đọc thêm" and kept out of the table of contents.
    const more = Array.from(container.querySelectorAll('details')).find((d) =>
      d.querySelector('summary')?.textContent?.includes('Đọc thêm'),
    );
    expect(more).toBeDefined();
    expect(more?.open).toBe(false);
    expect(more?.textContent).toContain('Tài liệu chính thức');
    const toc = container.querySelector('aside[aria-label="Mục lục bài"]');
    expect(toc?.textContent).toContain('Tổng kết nhanh');
    expect(toc?.textContent).not.toContain('Tài liệu chính thức');

    const firstSnippetTab = await screen.findByRole('tab', {
      name: /Thẩm định độ tin cậy của GitHub implementation chính thức/i,
    });
    expect(firstSnippetTab).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('tab', { name: /Toàn bộ \(pap-03\.py\)/i })).toHaveAttribute('aria-selected', 'false');
  });

  it('renders a V3 lecture: figures with reserved sizes, verified output, folded solutions and quiz, progress footer', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    const { container } = render(
      <MemoryRouter initialEntries={['/lesson/ml-07']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(screen.getByRole('heading', { level: 1, name: /K-Nearest Neighbors/i })).toBeInTheDocument();
    expect(await screen.findByRole('heading', { level: 2, name: /Gần nghĩa là khoảng cách nhỏ/i })).toBeInTheDocument();
    expect(container.querySelectorAll('.output-block').length).toBeGreaterThan(0);
    expect(container.querySelectorAll('details.solution').length).toBeGreaterThanOrEqual(3);
    // Computed figures carry their pixel size, so the page does not jump while images load.
    const figImages = [...container.querySelectorAll<HTMLImageElement>('.fig-block img')];
    expect(figImages.length).toBeGreaterThanOrEqual(6);
    for (const img of figImages) {
      expect(Number(img.getAttribute('width'))).toBeGreaterThan(0);
      expect(Number(img.getAttribute('height'))).toBeGreaterThan(0);
      expect(img.getAttribute('alt')).toBeTruthy();
    }
    // The old quiz keeps its questions but folds under one line in a lecture outside XLA.
    const quiz = container.querySelector<HTMLDetailsElement>('details#quiz-section');
    expect(quiz).not.toBeNull();
    expect(quiz!.open).toBe(false);
    // Long snippets open on their first lines.
    expect(screen.getAllByRole('button', { name: /Xem toàn bộ \d+ dòng/ }).length).toBeGreaterThan(0);
    expect(screen.getByRole('button', { name: /Đánh dấu đã học/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Bài sau/i })).toBeInTheDocument();
  });

  it('keeps the accepted XLA layout: quiz open in the page, snippets in full', async () => {
    Element.prototype.scrollIntoView = vi.fn();
    const { container } = render(
      <MemoryRouter initialEntries={['/lesson/xla-07']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
        </Routes>
      </MemoryRouter>,
    );
    await screen.findByRole('heading', { level: 1 });
    await waitFor(() => expect(container.querySelector('#quiz-section')).not.toBeNull());
    expect(container.querySelector('#quiz-section')!.tagName).toBe('SECTION');
    expect(screen.queryAllByRole('button', { name: /Xem toàn bộ \d+ dòng/ })).toHaveLength(0);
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
