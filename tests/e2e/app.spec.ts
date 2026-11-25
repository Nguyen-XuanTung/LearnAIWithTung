import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const curriculum = JSON.parse(
  fs.readFileSync(path.join(process.cwd(), 'content', 'curriculum.json'), 'utf8'),
);
const ALL_LESSON_IDS: string[] = curriculum.lessons.map((l: { id: string }) => l.id);

test.describe('LearnAIWithTung End-to-End Platform Verification', () => {
  test('core learning flow: navigation, KaTeX, code, playground, quiz, progress, notes, bookmark, search, backup, theme, mobile', async ({
    page,
  }) => {
    // 1. Open homepage first time -> zero state
    await page.goto('/#/');
    await expect(page.getByRole('heading', { name: 'Học AI cùng Tùng' })).toBeVisible();
    await expect(page.getByText('0/82 bài')).toBeVisible();

    // 2. Navigate to a lesson with math + playground + code (fnd-04)
    await page.goto('/#/lesson/fnd-04');
    await expect(page.locator('h1')).toBeVisible();
    // 4. Math rendered via KaTeX
    await expect(page.locator('.katex').first()).toBeVisible();

    // 5. Copy & download links present
    await expect(page.getByRole('button', { name: /Sao chép/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /Tải \.ipynb/i })).toBeVisible();

    // 7. Interactive playground interaction
    const slider = page.locator('input[type="range"]').first();
    await expect(slider).toBeVisible();
    await slider.fill('4');
    await slider.dispatchEvent('change');

    // 8 & 9. Quiz submit and explanation display
    const firstOption = page.locator('#quiz-section input[type="radio"]').first();
    await firstOption.check();
    await page.getByRole('button', { name: 'Nộp bài kiểm tra' }).click();
    await expect(page.getByText(/Kết quả:/i)).toBeVisible();

    // 10. Mark completed
    await page.getByRole('button', { name: /Đánh dấu đã học/i }).click();
    await expect(page.getByRole('button', { name: /Đã hoàn thành bài học/i })).toBeVisible();

    // 12 & 13. Bookmark and Notes
    await page.getByRole('button', { name: /Lưu bài học/i }).click();
    await expect(page.getByRole('button', { name: /Đã lưu bài/i })).toBeVisible();

    const noteArea = page.locator('#lesson-note-textarea');
    await noteArea.fill('Ghi chú tự động kiểm thử E2E');
    await page.waitForTimeout(700);

    // 14 & 15 & 16. Reload and check persistence & resume
    await page.reload();
    await expect(page.getByRole('button', { name: /Đã hoàn thành bài học/i })).toBeVisible();
    await expect(page.locator('#lesson-note-textarea')).toHaveValue('Ghi chú tự động kiểm thử E2E');

    await page.goto('/#/');
    await expect(page.getByText('1/82 bài')).toBeVisible();
    await expect(page.getByRole('link', { name: /Tiếp tục học:/i })).toBeVisible();

    // 17. Accent-insensitive Vietnamese search
    await page.goto('/#/search');
    const searchInput = page.getByLabel('Tìm kiếm bài học');
    await searchInput.fill('hoi quy tuyen tinh');
    await expect(page.getByText('Hồi quy tuyến tính')).toBeVisible();

    // 18 & 19 & 20. Backup export & reject invalid import
    await page.goto('/#/backup');
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: /Tải tệp JSON sao lưu/i }).click(),
    ]);
    expect(download.suggestedFilename()).toContain('learnaiwithtung-backup');

    const fileInput = page.locator('input[type="file"]');
    await fileInput.setInputFiles({
      name: 'invalid.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{bad json'),
    });
    await expect(page.getByRole('alert')).toBeVisible();

    // 21. Theme switch
    await page.getByRole('button', { name: /Đổi giao diện/i }).click();

    // 22. Mobile viewport check
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/#/lesson/ml-03');
    await expect(page.locator('h1')).toBeVisible();
    const hasOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 4,
    );
    expect(hasOverflow).toBe(false);
  });

  test('all 82 lesson routes render cleanly without errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(err.message));

    await page.goto('/#/');
    // Fetch curriculum via search/manifest check by visiting key routes and checking sidebar links
    const res = await page.request.get('/');
    expect(res.ok()).toBe(true);

    for (const id of ALL_LESSON_IDS) {
      await page.goto(`/#/lesson/${id}`);
      await expect(page.locator('h1')).toBeVisible();
    }
    expect(errors).toEqual([]);
  });
});
