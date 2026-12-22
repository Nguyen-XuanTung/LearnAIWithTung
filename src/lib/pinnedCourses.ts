import { useSyncExternalStore } from 'react';

/**
 * Courses the learner pinned to the top of the home page. Kept in this browser only, like the study
 * path choice; nothing is sent anywhere. Order is the order of pinning.
 */
const KEY = 'learnaiwithtung:pinned-courses';
const listeners = new Set<() => void>();
let cachedRaw: string | null = null;
let cachedList: string[] = [];

function read(): string[] {
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(KEY);
  } catch {
    raw = null;
  }
  if (raw === cachedRaw) return cachedList;
  cachedRaw = raw;
  try {
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    cachedList = Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    cachedList = [];
  }
  return cachedList;
}

export function getPinnedCourses(): string[] {
  return read();
}

export function togglePinnedCourse(courseId: string): void {
  const now = read();
  const next = now.includes(courseId) ? now.filter((c) => c !== courseId) : [...now, courseId];
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Private mode: the pin lasts for this page only.
    cachedRaw = JSON.stringify(next);
    cachedList = next;
  }
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

const EMPTY: string[] = [];

export function usePinnedCourses(): string[] {
  return useSyncExternalStore(subscribe, read, () => EMPTY);
}
