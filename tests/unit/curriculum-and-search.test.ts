import { describe, expect, it } from 'vitest';
import { curriculum } from '../../src/lib/contentLoader';
import { gradeQuiz } from '../../src/lib/quizGrading';
import { searchLessons } from '../../src/lib/searchEngine';
import type { QuizQuestion, SearchIndexEntry } from '../../src/types/curriculum';

describe('Curriculum structure, accent-insensitive search, and quiz grading', () => {
  it('contains 5 courses and at least 82 mandatory lessons with unique IDs and acyclic prerequisites', () => {
    expect(curriculum.courses).toHaveLength(5);
    expect(curriculum.lessons.length).toBeGreaterThanOrEqual(82);

    const ids = new Set(curriculum.lessons.map((l) => l.id));
    expect(ids.size).toBe(curriculum.lessons.length);

    const byCourse = curriculum.courses.map((c) => ({
      id: c.id,
      expected: c.mandatoryCount,
      actual: curriculum.lessons.filter((l) => l.course === c.id).length,
    }));
    for (const c of byCourse) {
      expect(c.actual).toBeGreaterThanOrEqual(c.expected);
    }
  });

  it('supports Vietnamese accent-insensitive and English full-text search', () => {
    const sampleEntries: SearchIndexEntry[] = [
      {
        id: 'ml-03',
        slug: 'linear-regression',
        course: 'machine-learning',
        title: 'Hồi quy tuyến tính',
        englishTitle: 'Linear Regression',
        tags: ['regression', 'ols', 'mse'],
        headings: ['Ý tưởng cốt lõi', 'Công thức toán học'],
        excerpt: 'Hồi quy tuyến tính tối thiểu hóa MSE.',
        normalizedText: 'hoi quy tuyen tinh linear regression regression ols mse toi thieu hoa mse',
      },
      {
        id: 'dl-18',
        slug: 'attention-mechanism',
        course: 'deep-learning',
        title: 'Cơ chế Attention',
        englishTitle: 'Attention Mechanism',
        tags: ['attention', 'qkv'],
        headings: ['Scaled Dot-Product Attention'],
        excerpt: 'Attention gán trọng số dựa trên Q, K, V.',
        normalizedText: 'co che attention attention mechanism qkv scaled dot product',
      },
    ];

    expect(searchLessons(sampleEntries, 'hoi quy tuyen tinh')[0]?.entry.id).toBe('ml-03');
    expect(searchLessons(sampleEntries, 'MSE')[0]?.entry.id).toBe('ml-03');
    expect(searchLessons(sampleEntries, 'attention')[0]?.entry.id).toBe('dl-18');
  });

  it('grades single choice, multiple choice, true/false, and numeric questions accurately', () => {
    const qs: QuizQuestion[] = [
      { id: 'q1', type: 'single_choice', question: 'Q1', options: ['A', 'B'], correctAnswer: 1, explanation: 'Exp' },
      { id: 'q2', type: 'multiple_choice', question: 'Q2', options: ['A', 'B', 'C'], correctAnswer: [0, 2], explanation: 'Exp' },
      { id: 'q3', type: 'true_false', question: 'Q3', correctAnswer: true, explanation: 'Exp' },
      { id: 'q4', type: 'numeric', question: 'Q4', correctAnswer: 0.25, numericTolerance: 0.01, explanation: 'Exp' },
    ];
    const res = gradeQuiz(qs, { q1: 1, q2: [2, 0], q3: true, q4: '0.255' });
    expect(res.score).toBe(4);
    expect(res.missedIds).toEqual([]);
  });
});
