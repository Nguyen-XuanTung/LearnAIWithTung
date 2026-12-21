import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { curriculum, loadLibraries } from '../../src/lib/contentLoader';
import { gradeQuiz } from '../../src/lib/quizGrading';
import { searchLessons, searchLibraries } from '../../src/lib/searchEngine';
import generatedSearchIndex from '../../src/generated/search-index.json';
import type { QuizQuestion, SearchIndexEntry } from '../../src/types/curriculum';

describe('Curriculum structure, accent-insensitive search, library search, and quiz grading', () => {
  it('keeps the 15 original courses and their 123 lessons, adds the five learning-path courses, with unique IDs and a valid DAG', () => {
    // Learner data in IndexedDB is keyed by lesson ID: the original lessons must never disappear.
    // The image-processing overhaul adds lessons xla-15 and up in book order; they are counted apart.
    const overhaul = (id: string) => /^xla-(\d+)$/.test(id) && Number(id.slice(4)) >= 15;
    const original = curriculum.lessons.filter(
      (l) => !curriculum.courses.find((c) => c.id === l.course)?.pathStep && !overhaul(l.id),
    );
    expect(curriculum.courses.filter((c) => !c.pathStep)).toHaveLength(15);
    expect(original).toHaveLength(123);
    expect(original.filter((l) => !l.isSupplementary)).toHaveLength(103);
    expect(curriculum.lessons.filter((l) => overhaul(l.id)).every((l) => l.course === 'image-processing')).toBe(true);

    const pathCourses = curriculum.courses.filter((c) => c.pathStep).sort((a, b) => a.pathStep! - b.pathStep!);
    expect(pathCourses.map((c) => c.id)).toEqual(['ai-basics', 'llm', 'llm-apps', 'agents', 'harness']);

    const ids = new Set(curriculum.lessons.map((l) => l.id));
    expect(ids.size).toBe(curriculum.lessons.length);

    for (const c of curriculum.courses) {
      const actualMandatory = curriculum.lessons.filter(
        (l) => l.course === c.id && !l.isSupplementary,
      ).length;
      expect(actualMandatory).toBe(c.mandatoryCount);
    }

    const byId = new Map(curriculum.lessons.map((l) => [l.id, l]));
    for (const lesson of curriculum.lessons) {
      const visited = new Set<string>();
      const stack = [...lesson.prerequisites];
      while (stack.length > 0) {
        const cur = stack.pop()!;
        expect(byId.has(cur)).toBe(true);
        if (visited.has(cur)) continue;
        visited.add(cur);
        expect(visited.has(lesson.id)).toBe(false);
        for (const p of byId.get(cur)?.prerequisites ?? []) stack.push(p);
      }
    }
  });

  it('supports Vietnamese accent-insensitive lesson search and library search', async () => {
    const entries = generatedSearchIndex as SearchIndexEntry[];
    expect(entries.length).toBeGreaterThanOrEqual(109);

    expect(searchLessons(entries, 'hoi quy tuyen tinh').slice(0, 3).map((r) => r.entry.id)).toContain('ml-03');
    expect(searchLessons(entries, 'backpropagation').slice(0, 5).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['dl-07']),
    );
    expect(searchLessons(entries, 'autograd').slice(0, 3).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['dl-07']),
    );
    expect(searchLessons(entries, 'MSE')[0]?.entry.id).toBeTruthy();
    expect(searchLessons(entries, 'attention').slice(0, 5).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['dl-18']),
    );
    expect(searchLessons(entries, 'LoRA').slice(0, 5).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['gen-06']),
    );
    expect(searchLessons(entries, 'Sentence Transformers').slice(0, 3).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['nlp-11']),
    );
    expect(searchLessons(entries, 'FastAPI').slice(0, 5).map((r) => r.entry.id)).toEqual(
      expect.arrayContaining(['ops-02']),
    );

    const libs = await loadLibraries();
    expect(libs.length).toBe(24);
    expect(searchLibraries(libs, 'scikit-learn').map((r) => r.entry.id)).toContain('scikit-learn');
    expect(searchLibraries(libs, 'du lieu bang').length).toBeGreaterThan(0);
  });

  it('has balanced quiz answer-index distribution across all courses without position bias', () => {
    for (const course of curriculum.courses) {
      const dir = path.join(process.cwd(), 'exercises', course.id);
      // Learning-path courses use short self-check questions inside the lesson instead of quizzes.
      if (course.pathStep && !fs.existsSync(dir)) continue;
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
      expect(counts[0] / total, `Unbalanced index-0 ratio in course ${course.id}`).toBeLessThanOrEqual(0.4);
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
