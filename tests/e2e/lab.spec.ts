import path from 'node:path';
import { expect, test } from '@playwright/test';

test.describe('image lab', () => {
  test('runs tools on a sample and on a local file without sending anything', async ({ page }) => {
    const sent: string[] = [];
    page.on('request', (r) => {
      if (r.method() !== 'GET') sent.push(`${r.method()} ${r.url()}`);
    });
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/#/lab?tool=jpeg');
    await expect(page.getByRole('heading', { level: 1, name: 'Phòng thí nghiệm ảnh' })).toBeVisible();
    await expect(page.getByTestId('lab-notes')).toContainText('PSNR');

    // A local picture: decoded in the page, shrunk to 256 on the long side, cropped to multiples of 8.
    await page.getByTestId('lab-file').setInputFiles(path.join(process.cwd(), 'public/images/xla/samples/coffee.png'));
    await expect(page.getByText('Ảnh vào, 256 × 168')).toBeVisible();
    await expect(page.getByRole('combobox', { name: 'Ảnh mẫu' })).toContainText('coffee.png');

    await page.getByRole('button', { name: 'Tích chập', exact: true }).first().click();
    await expect(page.getByTestId('lab-notes')).toContainText('khác nhau');

    await page.getByRole('button', { name: 'Kênh màu' }).click();
    await expect(page.getByTestId('lab-notes')).toContainText('ảnh màu');

    await page.setViewportSize({ width: 390, height: 844 });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);

    expect(sent).toEqual([]);
    expect(errors).toEqual([]);
  });

  test('a lesson links to its tool, and reset brings the defaults back', async ({ page }) => {
    await page.goto('/#/lesson/xla-22');
    const link = page.getByTestId('lesson-lab-link').filter({ hasText: 'Gamma' });
    await expect(link).toBeVisible();
    await link.click();
    await expect(page).toHaveURL(/#\/lab\?tool=gamma/);
    await expect(page.getByTestId('lab-try')).toBeVisible();

    const notes = page.getByTestId('lab-notes');
    await expect(notes).toContainText('Mức 64 thành');
    const before = (await notes.textContent()) ?? '';
    const slider = page.getByRole('slider').first();
    await slider.focus();
    await page.keyboard.press('End');
    await expect(notes).not.toHaveText(before);
    await page.getByTestId('lab-reset').click();
    await expect(notes).toHaveText(before);
  });
});
