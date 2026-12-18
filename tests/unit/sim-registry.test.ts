import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseSimSpec, SIM_REGISTRY } from '../../src/sims/registry';

const LESSON_DIR = path.join(process.cwd(), 'src', 'generated', 'lessons');

function simSpecsIn(markdown: string): string[] {
  // Written as a fenced block whose only line is the spec: ```sim / window-grid kernel=mean / ```
  return [...markdown.matchAll(/^```sim[ \t]*\r?\n([^\n`]+)\r?\n```/gm)].map((m) => m[1].trim());
}

describe('Simulation registry', () => {
  const lessons = fs
    .readdirSync(LESSON_DIR)
    .filter((f) => f.endsWith('.json'))
    .map((f) => JSON.parse(fs.readFileSync(path.join(LESSON_DIR, f), 'utf8')) as { id: string; body: string; extra: string });

  it('knows every ```sim``` block written in a lesson', () => {
    const used: string[] = [];
    for (const l of lessons) {
      for (const spec of simSpecsIn(`${l.body}\n${l.extra}`)) {
        const { id } = parseSimSpec(spec);
        used.push(id);
        expect(SIM_REGISTRY[id], `${l.id} uses unknown sim "${id}"`).toBeDefined();
      }
    }
    // The pilot lessons must actually embed their simulations.
    expect(new Set(used)).toEqual(new Set(Object.keys(SIM_REGISTRY)));
  });

  it('parses ids, key=value options and bare flags', () => {
    expect(parseSimSpec('window-grid kernel=mean border=replicate')).toEqual({
      id: 'window-grid',
      params: { kernel: 'mean', border: 'replicate' },
    });
    expect(parseSimSpec('histogram-eq explore')).toEqual({ id: 'histogram-eq', params: { explore: true } });
  });
});
