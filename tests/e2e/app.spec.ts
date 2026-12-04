import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';

const curriculum = JSON.parse(
  fs.readFileSync(path.join(process.cwd(), 'content', 'curriculum.json'), 'utf8'),
);
const ALL_LESSONS: Array<{ id: string; title: string }> = curriculum.lessons.map(
  (l: { id: string; title: string }) => ({ id: l.id, title: l.title }),
);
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

    // 5 & 6. Copy & download links present and return HTTP 200
    await expect(page.getByRole('button', { name: /Sao chép/i })).toBeVisible();
    const ipynbLink = page.getByRole('link', { name: /Tải \.ipynb/i });
    const pyLink = page.getByRole('link', { name: /Tải \.py/i });
    await expect(ipynbLink).toBeVisible();
    await expect(pyLink).toBeVisible();
    const pyHref = await pyLink.getAttribute('href');
    const ipynbHref = await ipynbLink.getAttribute('href');
    expect(pyHref).toBeTruthy();
    expect(ipynbHref).toBeTruthy();
    const pyResp = await page.request.get(pyHref!);
    const ipynbResp = await page.request.get(ipynbHref!);
    expect(pyResp.status()).toBe(200);
    expect(ipynbResp.status()).toBe(200);
    expect((await pyResp.text()).length).toBeGreaterThan(50);
    expect((await ipynbResp.text()).length).toBeGreaterThan(50);

    // TOC button stays on current lesson route
    const tocBtn = page.locator('aside button').first();
    if ((await tocBtn.count()) > 0) {
      await tocBtn.click();
      expect(page.url()).toContain('/#/lesson/fnd-04');
    }

    // 3-tier reading mode tabs: default Hiểu nhanh + Kiến thức cần nhớ, progressive reveal, lazy Đào sâu mount, dynamic TOC
    const modeTablist = page.getByRole('tablist', { name: 'Chế độ đọc bài học' });
    await expect(modeTablist).toBeVisible();
    const quickTab = modeTablist.getByRole('tab', { name: /Hiểu nhanh/i });
    const coreTab = modeTablist.getByRole('tab', { name: /Nắm vững/i });
    const deepTab = modeTablist.getByRole('tab', { name: /Đào sâu/i });
    const tocAside = page.locator('aside').filter({ hasText: 'Trong bài này' });
    await expect(quickTab).toHaveAttribute('aria-selected', 'true');
    await expect(tocAside).toContainText('Kiến thức cần nhớ');
    await expect(tocAside).not.toContainText('Tài liệu tham khảo');

    await page.getByRole('button', { name: /Mở tầng Nắm vững/i }).click();
    await expect(coreTab).toHaveAttribute('aria-selected', 'true');
    const deepToggle = page.locator('#deep-dive-section button[aria-expanded]');
    await expect(deepToggle).toHaveAttribute('aria-expanded', 'false');
    await deepToggle.click();
    await expect(deepToggle).toHaveAttribute('aria-expanded', 'true');
    await expect(tocAside).toContainText('Tài liệu tham khảo');

    await deepTab.click();
    await expect(deepTab).toHaveAttribute('aria-selected', 'true');
    await quickTab.click();
    await expect(quickTab).toHaveAttribute('aria-selected', 'true');
    await expect(tocAside).toContainText('Kiến thức cần nhớ');
    await expect(tocAside).not.toContainText('Tài liệu tham khảo');

    // 7. Playground observation guide + interaction + Reset
    await expect(page.getByText(/Cần quan sát gì\?/i).first()).toBeVisible();
    const slider = page.locator('input[type="range"]').first();
    await expect(slider).toBeVisible();
    await slider.fill('4');
    await slider.dispatchEvent('change');
    const resetBtn = page.getByRole('button', { name: /Đặt lại|Reset/i }).first();
    if ((await resetBtn.count()) > 0) {
      await resetBtn.click();
    }

    // 8 & 9. Quiz submit and explanation display (flag review if any missed)
    const radios = page.locator('#quiz-section input[type="radio"]');
    const radioCount = await radios.count();
    if (radioCount > 0) {
      await radios.first().check();
    }
    await page.getByRole('button', { name: 'Nộp bài kiểm tra' }).click();
    await expect(page.getByText(/Kết quả:/i)).toBeVisible();

    // Flag lesson for review explicitly so review queue workflow can be verified
    const reviewFlagBtn = page.getByRole('button', { name: /Cần ôn lại/i });
    if ((await reviewFlagBtn.count()) > 0) {
      await reviewFlagBtn.click();
    }

    // 10 & 11. Mark completed
    await page.getByRole('button', { name: /Đánh dấu đã học/i }).click();
    await expect(page.getByRole('button', { name: 'Đã hoàn thành bài học', exact: true })).toBeVisible();

    // 12 & 13. Bookmark and Notes
    await page.getByRole('button', { name: /Lưu bài học/i }).click();
    await expect(page.getByRole('button', { name: /Đã lưu bài/i })).toBeVisible();

    const noteArea = page.locator('#lesson-note-textarea');
    await noteArea.fill('Ghi chú tự động kiểm thử E2E');
    await page.waitForTimeout(700);

    // 14, 15, 16. Reload and check persistence & resume
    await page.reload();
    await expect(page.getByRole('button', { name: 'Đã hoàn thành bài học', exact: true })).toBeVisible();
    await expect(page.locator('#lesson-note-textarea')).toHaveValue('Ghi chú tự động kiểm thử E2E');

    await page.goto('/#/');
    await expect(page.getByText('1/82 bài')).toBeVisible();
    await expect(page.getByRole('link', { name: /Tiếp tục học:/i })).toBeVisible();

    // 17. Accent-insensitive Vietnamese search
    await page.goto('/#/search');
    const searchInput = page.getByLabel('Tìm kiếm bài học');
    await searchInput.fill('hoi quy tuyen tinh');
    await expect(page.getByRole('heading', { name: 'Hồi quy tuyến tính', exact: true })).toBeVisible();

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
    await expect(page.getByText('Đã đánh dấu (1)')).toBeVisible();
    const markReviewedBtn = page.getByRole('button', { name: 'Đã ôn xong' }).first();
    if ((await markReviewedBtn.count()) > 0) {
      await markReviewedBtn.click();
      await expect(page.getByText('Danh sách cần ôn tập (0)')).toBeVisible();
    }

    // 18, 19, 20. Backup export, reject invalid import, reset, and full restore round-trip
    await page.goto('/#/backup');
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: /Tải tệp JSON sao lưu/i }).click(),
    ]);
    expect(download.suggestedFilename()).toContain('learnaiwithtung-backup');
    const backupJsonPath = await download.path();
    expect(backupJsonPath).toBeTruthy();

    const fileInput = page.locator('input[type="file"]');
    await fileInput.setInputFiles({
      name: 'invalid.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{bad json'),
    });
    await expect(page.getByRole('alert')).toBeVisible();

    await page.getByRole('button', { name: /Yêu cầu đặt lại dữ liệu/i }).click();
    await page.getByRole('button', { name: /Xác nhận xóa toàn bộ/i }).click();
    await page.goto('/#/');
    await expect(page.getByText('0/82 bài')).toBeVisible();

    await page.goto('/#/backup');
    await page.locator('input[type="file"]').setInputFiles(backupJsonPath!);
    await page.getByRole('button', { name: /Thay thế toàn bộ dữ liệu cũ/i }).click();
    await page.goto('/#/');
    await expect(page.getByText('1/82 bài')).toBeVisible();
    await page.goto('/#/lesson/fnd-04');
    await expect(page.locator('#lesson-note-textarea')).toHaveValue('Ghi chú tự động kiểm thử E2E');

    // 21 & 24. Lesson ML-03 screenshot in light and dark mode + rendered KaTeX inside quiz + viewports
    await page.setViewportSize({ width: 1920, height: 1080 });
    await page.goto('/#/lesson/ml-03');
    await expect(page.locator('h1')).toBeVisible();
    expect(await page.locator('#quiz-section .katex').count()).toBeGreaterThan(0);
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

  test('all 82 lesson routes render cleanly without page errors or broken images', async ({ page }) => {
    test.setTimeout(90_000);
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(err.message));

    expect(ALL_LESSONS.length).toBeGreaterThanOrEqual(82);
    for (const { id, title } of ALL_LESSONS) {
      await page.goto(`/#/lesson/${id}`);
      await expect(page.locator('h1')).toHaveText(title);
      const brokenImgs = await page.evaluate(async () => {
        const imgs = Array.from(document.querySelectorAll('main img')) as HTMLImageElement[];
        await Promise.all(
          imgs.map((img) => {
            if (img.complete && img.naturalWidth > 0) return Promise.resolve();
            img.loading = 'eager';
            img.scrollIntoView({ block: 'center' });
            return Promise.race([
              new Promise<void>((res) => {
                img.addEventListener('load', () => res(), { once: true });
                img.addEventListener('error', () => res(), { once: true });
              }),
              new Promise<void>((res) => setTimeout(res, 5000)),
            ]);
          }),
        );
        return imgs.filter((img) => !img.complete || img.naturalWidth === 0).map((i) => i.src);
      });
      expect(brokenImgs, `Broken images on lesson ${id}`).toEqual([]);
    }
    expect(errors).toEqual([]);
  });
});
