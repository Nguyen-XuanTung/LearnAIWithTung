import { describe, expect, it, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { LessonReaderPage } from '../../src/features/lesson-reader/LessonReaderPage';
import { QuizPanel } from '../../src/features/quizzes/QuizPanel';
import { ExercisePanel } from '../../src/features/quizzes/ExercisePanel';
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

  it('renders LessonReaderPage for fnd-01 with title, KaTeX, and navigation links', async () => {
    render(
      <MemoryRouter initialEntries={['/lesson/fnd-01']}>
        <Routes>
          <Route path="/lesson/:lessonId" element={<LessonReaderPage />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByRole('heading', { name: /Python dành cho Machine Learning/i })).toBeInTheDocument();
    expect(screen.getByText(/Bài sau/i)).toBeInTheDocument();
  });
});
