import fs from 'node:fs';
import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

// axe-core checks WCAG 2.1 A and AA rules, colour contrast included, on the rendered page.
const AXE_SOURCE = fs.readFileSync(path.join(process.cwd(), 'node_modules', 'axe-core', 'axe.min.js'), 'utf8');

const PHONE_ROUTES = [
  '/',
  '/course/ml-fundamentals',
  '/course/image-processing',
  '/lesson/ml-03',
  '/lesson/hns-02',
  '/lesson/xla-04',
  '/lesson/nlp-03',
  '/playground',
  '/lab',
  '/search?q=knn',
  '/glossary',
];
const DESKTOP_ROUTES = ['/', '/lesson/ml-03', '/lesson/ops-04', '/algorithms', '/formulas'];

async function violations(page: Page, route: string) {
  await page.goto(`/#${route}`);
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(400);
  await page.addScriptTag({ content: AXE_SOURCE });
  return page.evaluate(async () => {
    const axe = (window as unknown as { axe: { run: (ctx: Document, opts: object) => Promise<{ violations: Array<{ id: string; nodes: Array<{ target: string[]; failureSummary?: string }> }> }> } }).axe;
    const res = await axe.run(document, {
      runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] },
      resultTypes: ['violations'],
    });
    return res.violations.flatMap((v) =>
      v.nodes.slice(0, 3).map((n) => `${v.id}: ${n.target.join(' ')} ${(n.failureSummary ?? '').split('\n').slice(1, 2).join('')}`),
    );
  });
}

for (const scheme of ['light', 'dark'] as const) {
  test(`axe finds no WCAG A/AA violations, ${scheme} theme, phone and desktop`, async ({ browser }) => {
    test.setTimeout(150_000);
    const found: string[] = [];
    for (const [width, routes] of [
      [390, PHONE_ROUTES],
      [1440, DESKTOP_ROUTES],
    ] as const) {
      const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: scheme });
      const page = await context.newPage();
      for (const route of routes) {
        for (const v of await violations(page, route)) found.push(`${width}px ${route} ${v}`);
      }
      await context.close();
    }
    expect(found, found.join('\n')).toEqual([]);
  });
}
