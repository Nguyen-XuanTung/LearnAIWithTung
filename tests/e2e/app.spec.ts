import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const curriculum = JSON.parse(
  fs.readFileSync(path.join(process.cwd(), 'content', 'curriculum.json'), 'utf8'),
);
const ALL_LESSON_IDS: string[] = curriculum.lessons.map((l: { id: string }) => l.id);
const SCREENSHOT_DIR = path.join(process.cwd(), 'docs', 'screenshots');

test.describe('LearnAIWithTung End-to-End Platform Verification', () => {
  test('core learning flow, references, multi-viewport checks, and screenshots', async ({
    page,
  }) => {
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

    // 1. Open homepage first time -> zero state
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/#/');
    await expect(page.getByRole('heading', { name: 'Học AI cùng Tùng' })).toBeVisible();
    await expect(page.getByText('0/82 bài')).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'dashboard-desktop.png'), fullPage: false });

    // 2. Navigate to a lesson with math + playground + code (fnd-04)
    await page.goto('/#/lesson/fnd-04');
    await expect(page.locator('h1')).toBeVisible();
    await expect(page.locator('.katex').first()).toBeVisible();

    // 5 & 6. Copy & download links present
    await expect(page.getByRole('button', { name: /Sao chép/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /Tải \.ipynb/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /Tải \.py/i })).toBeVisible();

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

    // 10 & 11. Mark completed
    await page.getByRole('button', { name: /Đánh dấu đã học/i }).click();
    await expect(page.getByRole('button', { name: /Đã hoàn thành bài học/i })).toBeVisible();

    // 12 & 13. Bookmark and Notes
    await page.getByRole('button', { name: /Lưu bài học/i }).click();
    await expect(page.getByRole('button', { name: /Đã lưu bài/i })).toBeVisible();

    const noteArea = page.locator('#lesson-note-textarea');
    await noteArea.fill('Ghi chú tự động kiểm thử E2E');
    await page.waitForTimeout(700);

    // 14, 15, 16. Reload and check persistence & resume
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

    // Reference libraries & assessments
    await page.goto('/#/algorithms');
    await expect(page.getByRole('heading', { name: /Thư viện tra cứu thuật toán/i })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'algorithms-ref.png'), fullPage: false });

    await page.goto('/#/formulas');
    await expect(page.getByRole('heading', { name: /Tổng hợp công thức trọng tâm/i })).toBeVisible();

    await page.goto('/#/glossary');
    await expect(page.getByRole('heading', { name: /Từ điển thuật ngữ AI/i })).toBeVisible();

    await page.goto('/#/assessments');
    await expect(page.getByRole('heading', { name: /Bài kiểm tra tổng hợp theo môn/i })).toBeVisible();

    await page.goto('/#/review');
    await expect(page.getByRole('heading', { name: /Ôn tập, Bookmark và Ghi chú/i })).toBeVisible();

    // 18, 19, 20. Backup export & reject invalid import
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

    // 21 & 24. Lesson ML-03 screenshot in light and dark mode + 1920x1080, 1366x768, 768x1024
    await page.setViewportSize({ width: 1920, height: 1080 });
    await page.goto('/#/lesson/ml-03');
    await expect(page.locator('h1')).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'lesson-ml03.png'), fullPage: false });

    await page.getByRole('button', { name: /Đổi giao diện/i }).click();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'lesson-dark.png'), fullPage: false });

    for (const vp of [
      { width: 1366, height: 768 },
      { width: 768, height: 1024 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(vp);
      const hasOverflow = await page.evaluate(
        () => document.documentElement.scrollWidth > window.innerWidth + 4,
      );
      expect(hasOverflow).toBe(false);
    }
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'mobile-reader.png'), fullPage: false });
  });

  test('all 82 lesson routes render cleanly without page errors', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(err.message));

    expect(ALL_LESSON_IDS.length).toBeGreaterThanOrEqual(82);
    for (const id of ALL_LESSON_IDS) {
      await page.goto(`/#/lesson/${id}`);
      await expect(page.locator('h1')).toBeVisible();
    }
    expect(errors).toEqual([]);
  });
});
