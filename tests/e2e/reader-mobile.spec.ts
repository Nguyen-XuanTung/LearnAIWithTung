import { expect, test } from '@playwright/test';

test('on a phone the lesson contents open from the header and nothing floats over the reading column', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/#/lesson/ml-03');
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();

  const toc = page.locator('header').getByRole('button', { name: 'Mục lục' });
  await expect(toc).toBeVisible();
  await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight / 2));
  await expect(toc).toBeInViewport();

  // Apart from the header (and the 2 px reading bar under it), no fixed element sits over the page.
  const floating = await page.evaluate(() =>
    [...document.querySelectorAll<HTMLElement>('body *')]
      .filter((el) => getComputedStyle(el).position === 'fixed' && el.offsetHeight > 4 && !el.closest('header'))
      .map((el) => el.outerHTML.slice(0, 80)),
  );
  expect(floating).toEqual([]);

  await toc.click();
  const sheet = page.getByRole('dialog', { name: 'Mục lục bài' });
  await expect(sheet).toBeVisible();
  await sheet.getByRole('button', { name: 'Đóng', exact: true }).click();
  await expect(sheet).toHaveCount(0);
});

test('on a phone the home page jumps straight to a course group', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/#/');
  const jumps = page.getByRole('navigation', { name: 'Nhảy tới nhóm môn' });
  await expect(jumps.getByRole('button')).toHaveCount(5);
  await jumps.getByRole('button', { name: 'AI hiện đại' }).click();
  await expect(page.getByRole('heading', { level: 2, name: 'AI hiện đại' })).toBeInViewport();
  await expect(page.getByRole('link', { name: /Agent Harness/ })).toBeInViewport();

  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(jumps).toBeHidden();
});
