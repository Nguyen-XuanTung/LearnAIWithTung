import type { LibraryEntry, SearchIndexEntry } from '../types/curriculum';
import { stripVietnameseAccents } from './text';

export interface SearchMatch {
  entry: SearchIndexEntry;
  score: number;
  matchedSection: string | null;
}

export interface LibrarySearchMatch {
  entry: LibraryEntry;
  score: number;
}

export function searchLessons(entries: SearchIndexEntry[], rawQuery: string): SearchMatch[] {
  const q = stripVietnameseAccents(rawQuery.trim());
  if (!q) return [];
  const tokens = q.split(/\s+/).filter(Boolean);

  const results: SearchMatch[] = [];
  for (const entry of entries) {
    const titleNorm = stripVietnameseAccents(`${entry.title} ${entry.englishTitle}`);
    const tagsNorm = stripVietnameseAccents(
      `${entry.tags.join(' ')} ${(entry.libraries ?? []).join(' ')}`,
    );

    let score = 0;
    let allTokensPresent = true;
    for (const tok of tokens) {
      const inTitle = titleNorm.includes(tok);
      const inTags = tagsNorm.includes(tok);
      const inBody = entry.normalizedText.includes(tok);
      if (!inTitle && !inTags && !inBody) {
        allTokensPresent = false;
        break;
      }
      if (inTitle) score += 10;
      if (inTags) score += 5;
      if (inBody) score += 1;
    }
    if (!allTokensPresent) continue;
    if (titleNorm.includes(q)) score += 15;

    const matchedSection =
      entry.headings.find((h) => tokens.some((tok) => stripVietnameseAccents(h).includes(tok))) ??
      null;

    results.push({ entry, score, matchedSection });
  }

  return results.sort((a, b) => b.score - a.score);
}

export function searchLibraries(entries: LibraryEntry[], rawQuery: string): LibrarySearchMatch[] {
  const q = stripVietnameseAccents(rawQuery.trim());
  if (!q) {
    return entries.map((entry) => ({ entry, score: 1 }));
  }
  const tokens = q.split(/\s+/).filter(Boolean);

  const results: LibrarySearchMatch[] = [];
  for (const entry of entries) {
    const nameNorm = stripVietnameseAccents(`${entry.id} ${entry.name}`);
    const apiTaskNorm = stripVietnameseAccents(
      `${entry.commonApis.join(' ')} ${entry.tasks.join(' ')} ${entry.keyParameters.join(' ')}`,
    );
    const bodyNorm = stripVietnameseAccents(
      `${entry.purpose} ${entry.whenToUse} ${entry.whenNotToUse} ${entry.pitfalls.join(' ')} ${entry.alternatives.join(' ')} ${entry.snippet}`,
    );

    let score = 0;
    let allPresent = true;
    for (const tok of tokens) {
      const inName = nameNorm.includes(tok);
      const inApi = apiTaskNorm.includes(tok);
      const inBody = bodyNorm.includes(tok);
      if (!inName && !inApi && !inBody) {
        allPresent = false;
        break;
      }
      if (inName) score += 12;
      if (inApi) score += 8;
      if (inBody) score += 2;
    }
    if (!allPresent) continue;
    if (nameNorm.includes(q) || apiTaskNorm.includes(q)) score += 15;
    results.push({ entry, score });
  }

  return results.sort((a, b) => b.score - a.score);
}
