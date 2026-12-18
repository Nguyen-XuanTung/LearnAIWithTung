import type { QuizQuestion } from '../types/curriculum';

export type UserQuizAnswer = number | number[] | boolean | string | undefined;

export function isQuestionCorrect(q: QuizQuestion, userAnswer: UserQuizAnswer): boolean {
  if (userAnswer === undefined || userAnswer === null || userAnswer === '') return false;

  if (q.type === 'single_choice' || q.type === 'code_output') {
    return Number(userAnswer) === Number(q.correctAnswer);
  }

  if (q.type === 'true_false') {
    return Boolean(userAnswer) === Boolean(q.correctAnswer);
  }

  if (q.type === 'multiple_choice') {
    if (!Array.isArray(userAnswer) || !Array.isArray(q.correctAnswer)) return false;
    const a = [...new Set(userAnswer)].sort((x, y) => x - y);
    const b = [...new Set(q.correctAnswer)].sort((x, y) => x - y);
    return a.length === b.length && a.every((v, idx) => v === b[idx]);
  }

  if (q.type === 'numeric') {
    const parsed = Number(String(userAnswer).replace(/\s+/g, '').replace(',', '.'));
    const target = Number(q.correctAnswer);
    if (Number.isNaN(parsed) || Number.isNaN(target)) return false;
    const tol = q.numericTolerance ?? 0.01;
    return Math.abs(parsed - target) <= tol;
  }

  return false;
}

export function gradeQuiz(
  questions: QuizQuestion[],
  answers: Record<string, UserQuizAnswer>,
): { score: number; total: number; missedIds: string[] } {
  let score = 0;
  const missedIds: string[] = [];
  for (const q of questions) {
    if (isQuestionCorrect(q, answers[q.id])) {
      score += 1;
    } else {
      missedIds.push(q.id);
    }
  }
  return { score, total: questions.length, missedIds };
}
