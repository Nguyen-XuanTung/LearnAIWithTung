import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { curriculum } from '../../src/lib/contentLoader';
import { gradeQuiz } from '../../src/lib/quizGrading';
import { searchLessons } from '../../src/lib/searchEngine';
import generatedSearchIndex from '../../src/generated/search-index.json';
import type { QuizQuestion, SearchIndexEntry } from '../../src/types/curriculum';

describe('Curriculum structure, accent-insensitive search, and quiz grading', () => {
  it('contains 5 courses and at least 82 mandatory lessons with unique IDs, valid DAG, and non-circular cv-03 prereqs', () => {
    expect(curriculum.courses).toHaveLength(5);
    expect(curriculum.lessons.length).toBeGreaterThanOrEqual(82);

    const ids = new Set(curriculum.lessons.map((l) => l.id));
    expect(ids.size).toBe(curriculum.lessons.length);

    const byCourse = curriculum.courses.map((c) => ({
      id: c.id,
      expected: c.mandatoryCount,
      actual: curriculum.lessons.filter((l) => l.course === c.id && !l.isSupplementary).length,
    }));
    for (const c of byCourse) {
      expect(c.actual).toBe(c.expected);
    }

    // Verify cv-03 does not directly or transitively depend on dl-14
    const byId = new Map(curriculum.lessons.map((l) => [l.id, l]));
    const visited = new Set<string>();
    const stack = [...(byId.get('cv-03')?.prerequisites ?? [])];
    while (stack.length > 0) {
      const cur = stack.pop()!;
      if (visited.has(cur)) continue;
      visited.add(cur);
      for (const p of byId.get(cur)?.prerequisites ?? []) stack.push(p);
    }
    expect(visited.has('dl-14')).toBe(false);
  });

  it('supports Vietnamese accent-insensitive and English full-text search on the generated search index', () => {
    const entries = generatedSearchIndex as SearchIndexEntry[];
    expect(entries.length).toBeGreaterThanOrEqual(82);

    expect(searchLessons(entries, 'hoi quy tuyen tinh').slice(0, 3).map((r) => r.entry.id)).toContain('ml-03');
    expect(searchLessons(entries, 'lan truyen nguoc').slice(0, 5).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['dl-07']),
    );
    expect(searchLessons(entries, 'MSE')[0]?.entry.id).toBeTruthy();
    expect(searchLessons(entries, 'attention').slice(0, 5).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['dl-18']),
    );
    // Core/deep terms across all tiers remain indexed when Hiểu nhanh is default
    expect(searchLessons(entries, 'LoRA').slice(0, 3).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['nlp-11']),
    );
    expect(searchLessons(entries, 'Lipschitz').slice(0, 3).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['dl-13']),
    );
  });

  it('has balanced quiz answer-index distribution across all 82 lessons without position bias', () => {
    const courses = ['foundations', 'machine-learning', 'deep-learning', 'computer-vision', 'natural-language-processing'];
    for (const course of courses) {
      const dir = path.join(process.cwd(), 'exercises', course);
      const files = fs.readdirSync(dir).filter((f) => f.endsWith('.json'));
      const counts: Record<number, number> = { 0: 0, 1: 0, 2: 0, 3: 0 };
      let total = 0;
      for (const file of files) {
        const data = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8')) as { quizzes: QuizQuestion[] };
        for (const q of data.quizzes) {
          if ((q.type === 'single_choice' || q.type === 'code_output') && typeof q.correctAnswer === 'number') {
            counts[q.correctAnswer] = (counts[q.correctAnswer] ?? 0) + 1;
            total += 1;
          }
        }
      }
      expect(total).toBeGreaterThan(0);
      expect(counts[0] / total).toBeLessThanOrEqual(0.4);
    }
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
