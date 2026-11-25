import type { SearchIndexEntry } from '../types/curriculum';
import { stripVietnameseAccents } from './text';

export interface SearchMatch {
  entry: SearchIndexEntry;
  score: number;
  matchedSection: string | null;
}

export function searchLessons(entries: SearchIndexEntry[], rawQuery: string): SearchMatch[] {
  const q = stripVietnameseAccents(rawQuery.trim());
  if (!q) return [];
  const tokens = q.split(/\s+/).filter(Boolean);

  const results: SearchMatch[] = [];
  for (const entry of entries) {
    const titleNorm = stripVietnameseAccents(`${entry.title} ${entry.englishTitle}`);
    const tagsNorm = stripVietnameseAccents(entry.tags.join(' '));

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
