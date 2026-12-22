import { useSyncExternalStore } from 'react';
import type { LessonMeta } from '../types/curriculum';

/**
 * Courses whose lessons carry `core` (Xử lý ảnh) can be read two ways over the same lessons: the core
 * path, what a first pass needs to understand each chapter, or the full path in book order with the
 * exercises, appendices and narrower sections. The choice is kept in this browser only.
 */
export type StudyPath = 'core' | 'full';

const KEY = 'learnaiwithtung:study-path';
const listeners = new Set<() => void>();

export function getStudyPath(): StudyPath {
  try {
    return localStorage.getItem(KEY) === 'full' ? 'full' : 'core';
  } catch {
    return 'core';
  }
}

export function setStudyPath(path: StudyPath): void {
  try {
    localStorage.setItem(KEY, path);
  } catch {
    // Private mode: the choice lasts for this page only.
  }
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useStudyPath(): StudyPath {
  return useSyncExternalStore(subscribe, getStudyPath, () => 'core');
}

export function courseHasPaths(lessons: LessonMeta[]): boolean {
  return lessons.some((l) => l.core !== undefined);
}

/** Lessons of the chosen path in course order. A lesson without the flag belongs to both. */
export function lessonsOnPath(lessons: LessonMeta[], path: StudyPath): LessonMeta[] {
  return path === 'full' ? lessons : lessons.filter((l) => l.core !== false);
}

/** "5 giờ 18 phút", "45 phút". */
export function formatStudyTime(minutes: number): string {
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  if (h === 0) return `${m} phút`;
  return m === 0 ? `${h} giờ` : `${h} giờ ${m} phút`;
}
