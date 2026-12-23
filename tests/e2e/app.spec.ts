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
  test('core learning flow, 5 Applied AI hubs, references, multi-viewport checks, and screenshots', async ({
    page,
  }) => {
    test.setTimeout(60_000);
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

    // 1. Home page zero state: pick a subject, nothing to continue yet
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/#/');
    await expect(page.getByRole('heading', { level: 1, name: /Học AI cùng Tùng/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /Xử lý ảnh/ }).first()).toBeVisible();
    await expect(page.getByRole('link', { name: /Tiếp tục học:/i })).toHaveCount(0);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'home-desktop.png'), fullPage: false });

    // Course page follows the textbook outline
    await page.getByRole('link', { name: /Xử lý ảnh/ }).first().click();
    await expect(page.getByRole('heading', { level: 1, name: 'Xử lý ảnh' })).toBeVisible();
    // Lessons are grouped by textbook chapter; chapters are folded except the one with the next lesson.
    await expect(page.getByText(/Đang soạn/)).toHaveCount(0);
    const chapters = page.locator('details.chapter');
    expect(await chapters.count()).toBeGreaterThanOrEqual(7);
    // All 52 lessons are reachable from the course page; the original xla-01..14 keep their IDs.
    for (let i = 1; i <= 52; i++) {
      const n = String(i).padStart(2, '0');
      await expect(page.locator(`a[href$="/lesson/xla-${n}"]`)).not.toHaveCount(0);
    }
    // Opening a folded chapter shows its lessons in book order.
    const ch6 = chapters.filter({ hasText: 'Trích rút đặc trưng' });
    await ch6.locator('summary').click();
    await expect(ch6.locator('a[href$="/lesson/xla-39"]')).toBeVisible();
    await expect(ch6.locator('a[href$="/lesson/xla-11"]')).toBeVisible();

    // 2. Lecture lesson ml-03: verified code, downloads and Colab inside the folded full-source card
    await page.goto('/#/lesson/ml-03');
    await expect(page.locator('h1')).toContainText('Hồi quy tuyến tính');
    await expect(page.locator('.katex').first()).toBeVisible();
    await expect(page.getByRole('link', { name: 'pandas', exact: true })).toBeVisible();
    await page.locator('summary').filter({ hasText: 'Mã nguồn đầy đủ' }).click();
    await expect(page.getByRole('link', { name: /Mở trên Colab/i })).toBeVisible();

    const ml03PyHref = await page.getByRole('link', { name: /Tải \.py/i }).getAttribute('href');
    const ml03NbHref = await page.getByRole('link', { name: /Tải \.ipynb/i }).getAttribute('href');
    expect(ml03PyHref).toBeTruthy();
    expect(ml03NbHref).toBeTruthy();
    expect((await page.request.get(ml03PyHref!)).status()).toBe(200);
    expect((await page.request.get(ml03NbHref!)).status()).toBe(200);

    // 3. One reading flow: no mode tabs, table of contents on the right
    await expect(page.getByRole('tablist', { name: 'Chế độ học bài' })).toHaveCount(0);
    const tocAside = page.locator('aside[aria-label="Mục lục bài"]');
    await expect(tocAside).toContainText('Tự kiểm tra');

    // Interactive playground check
    await expect(page.getByText(/Cần quan sát gì\?/i).first()).toBeVisible();
    const slider = page.locator('input[type="range"]').first();
    await expect(slider).toBeVisible();

    // Quiz submit & persistence (lecture lessons fold the quiz under one line)
    await page.locator('#quiz-section > summary').click();
    const radios = page.locator('#quiz-section input[type="radio"]');
    if ((await radios.count()) > 0) {
      await radios.first().check();
    }
    await page.getByRole('button', { name: 'Nộp bài kiểm tra' }).click();
    await expect(page.getByText(/Kết quả:/i)).toBeVisible();

    const alreadyReviewing = page.getByRole('button', { name: 'Đã thêm vào danh sách ôn' });
    const markReviewBtn = page.getByRole('button', { name: 'Cần ôn lại' });
    await expect(alreadyReviewing.or(markReviewBtn)).toBeVisible();
    // A wrong answer adds the lesson to the review list asynchronously, so the label can
    // flip between the check and the click. Retry until it settles on "added".
    await expect(async () => {
      if (await markReviewBtn.isVisible()) await markReviewBtn.click({ timeout: 1_000 });
      await expect(alreadyReviewing).toBeVisible({ timeout: 1_000 });
    }).toPass({ timeout: 10_000 });

    await page.getByRole('button', { name: /Đánh dấu đã học/i }).click();
    await expect(page.getByRole('button', { name: 'Đã học xong bài này', exact: true })).toBeVisible();

    await page.getByRole('button', { name: /Lưu bài/i }).click();
    await expect(page.getByRole('button', { name: /Đã lưu/i })).toBeVisible();

    const noteArea = page.locator('#lesson-note-textarea');
    await noteArea.fill('Ghi chú tự động kiểm thử E2E');
    await page.waitForTimeout(700);

    await page.reload();
    await expect(page.getByRole('button', { name: 'Đã học xong bài này', exact: true })).toBeVisible();
    await expect(page.locator('#lesson-note-textarea')).toHaveValue('Ghi chú tự động kiểm thử E2E');

    await page.goto('/#/');
    await expect(page.getByRole('link', { name: /Tiếp tục học: Hồi quy tuyến tính/i })).toBeVisible();
    // The ML course card counts the lesson marked as learned above.
    const mlCard = page
      .locator('li')
      .filter({ has: page.getByRole('link', { name: 'ML cơ bản', exact: true }) })
      .filter({ hasText: '14 bài · đã học 1' });
    await expect(mlCard.first()).toBeVisible();

    // Every published lesson is now a lecture; the classic reader path is covered by a saved fixture in
    // tests/integration/reader-flow.test.tsx. pap-03, the last lesson rewritten, shows its figures and no "Đọc thêm".
    await page.goto('/#/lesson/pap-03');
    await expect(page.locator('aside[aria-label="Mục lục bài"]')).toContainText('Tính tay: đếm tham số');
    await expect(page.locator('figure img').first()).toBeVisible();
    await expect(page.locator('summary').filter({ hasText: 'Đọc thêm' })).toHaveCount(0);

    // Lecture lessons with inline simulations
    for (const id of ['xla-04', 'xla-03', 'xla-07', 'ml-07', 'dl-07']) {
      await page.goto(`/#/lesson/${id}`);
      await expect(page.locator('figure.sim').first()).toBeVisible();
      await expect(page.getByText(/Đang tải mô phỏng/)).toHaveCount(0);
      await expect(page.getByText(/Mô phỏng này gặp lỗi/)).toHaveCount(0);
    }

    // 4. Verify all 5 Applied AI Hubs
    await page.goto('/#/libraries');
    await expect(page.getByRole('heading', { name: /Từ điển Thư viện Python cho Applied AI/i })).toBeVisible();
    await expect(page.getByText('Hiển thị 24/24 thư viện')).toBeVisible();

    await page.goto('/#/model-selector');
    await expect(page.getByRole('heading', { name: /Hướng dẫn chọn thuật toán/i })).toBeVisible();

    await page.goto('/#/code-reading');
    await expect(page.getByRole('heading', { name: /Phòng Luyện Đọc và Kiểm Chứng Code AI/i })).toBeVisible();

    await page.goto('/#/debugging');
    await expect(page.getByRole('heading', { name: /Debugging Lab Thực Chiến/i })).toBeVisible();

    await page.goto('/#/projects');
    await expect(page.getByRole('heading', { name: /Dự án Thực hành End-to-End/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /Mở Starter trên Colab/i })).toBeVisible();
    const projDownloadHref = await page.getByRole('link', { name: /Tải Starter \(\.ipynb\)/i }).getAttribute('href');
    expect(projDownloadHref).toBeTruthy();
    expect((await page.request.get(projDownloadHref!)).status()).toBe(200);

    // 5. Unified search
    await page.goto('/#/search');
    const searchInput = page.getByLabel('Tìm kiếm toàn nền tảng');
    await searchInput.fill('hoi quy tuyen tinh');
    await expect(page.getByRole('heading', { name: 'Hồi quy tuyến tính (Linear Regression)', exact: true })).toBeVisible();
    await searchInput.fill('scikit-learn');
    await expect(page.getByRole('heading', { name: 'scikit-learn', exact: true })).toBeVisible();

    // 6. References, Assessments & Review
    await page.goto('/#/algorithms');
    await expect(page.getByRole('heading', { name: /Thư viện tra cứu thuật toán/i })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'algorithms-ref.png'), fullPage: false });

    await page.goto('/#/formulas');
    await expect(page.getByRole('heading', { name: /Tổng hợp công thức trọng tâm/i })).toBeVisible();

    await page.goto('/#/glossary');
    await expect(page.getByRole('heading', { name: /Từ điển thuật ngữ AI/i })).toBeVisible();

    await page.goto('/#/assessments');
    await expect(page.getByRole('heading', { name: /Bài kiểm tra tổng hợp/i })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Nộp bài kiểm tra' })).toBeVisible();

    await page.goto('/#/review');
    await expect(page.getByRole('heading', { name: /Ôn tập, Bookmark và Ghi chú/i })).toBeVisible();
    await expect(page.getByText('Đã đánh dấu (1)')).toBeVisible();

    // 7. Backup export / invalid reject / reset / restore round-trip
    // The continue card points at the last lesson opened above (the lecture loop ends on dl-07).
    await page.goto('/#/');
    const continueLink = page.getByRole('link', { name: /Tiếp tục học:/i });
    await expect(continueLink).toHaveCount(1);
    const continueBeforeBackup = (await continueLink.getAttribute('aria-label')) ?? (await continueLink.innerText());
    expect(continueBeforeBackup).toMatch(/Backpropagation/);
    await page.goto('/#/backup');
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: /Tải tệp JSON sao lưu/i }).click(),
    ]);
    expect(download.suggestedFilename()).toContain('learnaiwithtung-backup');
    const backupJsonPath = await download.path();
    expect(backupJsonPath).toBeTruthy();

    await page.locator('input[type="file"]').setInputFiles({
      name: 'invalid.json',
      mimeType: 'application/json',
      buffer: Buffer.from('{bad json'),
    });
    await expect(page.getByRole('alert')).toBeVisible();

    await page.getByRole('button', { name: /Yêu cầu đặt lại dữ liệu/i }).click();
    await page.getByRole('button', { name: /Xác nhận xóa toàn bộ/i }).click();
    await page.goto('/#/');
    await expect(page.getByRole('heading', { level: 1, name: /Học AI cùng Tùng/i })).toBeVisible();
    await expect(page.getByRole('link', { name: /Tiếp tục học:/i })).toHaveCount(0);

    await page.goto('/#/backup');
    await page.locator('input[type="file"]').setInputFiles(backupJsonPath!);
    await page.getByRole('button', { name: /Thay thế toàn bộ dữ liệu cũ/i }).click();
    await page.goto('/#/');
    const continueAfterRestore = page.getByRole('link', { name: /Tiếp tục học:/i });
    await expect(continueAfterRestore).toHaveCount(1);
    expect((await continueAfterRestore.getAttribute('aria-label')) ?? (await continueAfterRestore.innerText())).toBe(
      continueBeforeBackup,
    );
    await expect(mlCard.first()).toBeVisible();
    await page.goto('/#/lesson/ml-03');
    await expect(page.getByRole('button', { name: 'Đã học xong bài này', exact: true })).toBeVisible();
    await expect(page.locator('#lesson-note-textarea')).toHaveValue('Ghi chú tự động kiểm thử E2E');

    // 8. Responsive viewport checks (1440, 1366, 768, 390) + dark mode screenshots
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/#/lesson/ml-03');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'lesson-ml03.png'), fullPage: false });
    await page.getByRole('button', { name: /Giao diện:/i }).click();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'lesson-dark.png'), fullPage: false });

    for (const vp of [
      { width: 1440, height: 900 },
      { width: 1366, height: 768 },
      { width: 768, height: 1024 },
      { width: 390, height: 844 },
    ]) {
      await page.setViewportSize(vp);
      for (const route of [
        '/#/',
        '/#/course/image-processing',
        '/#/lesson/ml-03',
        '/#/lesson/xla-07',
        '/#/lesson/ml-07',
        '/#/libraries',
        '/#/code-reading',
        '/#/debugging',
        '/#/projects',
      ]) {
        await page.goto(route);
        await expect(page.locator('main h1')).toBeVisible();
        await expect(page.getByText(/Đang tải/i)).toHaveCount(0);
        const hasOverflow = await page.evaluate(
          () => document.documentElement.scrollWidth > window.innerWidth + 4,
        );
        expect(hasOverflow, `Horizontal overflow at ${vp.width}x${vp.height} on ${route}`).toBe(false);
      }
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/#/lesson/ml-03');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'mobile-reader.png'), fullPage: false });
  });

  test('home lists every course in groups, filters by aliases and pins a course', async ({ page }) => {
    test.setTimeout(90_000);
    const courses: Array<{ id: string; shortTitle: string }> = curriculum.courses;
    for (const width of [1440, 320]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto('/#/');
      // Every course is one click away, on a fresh profile, without scrolling past decoration first.
      const links = page.getByTestId('home-course');
      await expect(links).toHaveCount(courses.length);
      for (const c of courses) {
        await expect(page.locator(`[data-testid="home-course"][href$="/course/${c.id}"]`)).toHaveCount(1);
      }
      const firstTop = await links.first().evaluate((el) => el.getBoundingClientRect().top);
      expect(firstTop, `first course should start within the first screen at ${width}`).toBeLessThan(560);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
      expect(overflow, `horizontal overflow on home at ${width}`).toBe(false);
    }

    // Abbreviations and English names find the course; lesson titles show up too.
    const filter = page.getByTestId('home-filter');
    for (const [q, id] of [
      ['XLA', 'image-processing'],
      ['computer vision', 'computer-vision'],
      ['harness', 'harness'],
      ['học máy', 'ml-fundamentals'],
    ]) {
      await filter.fill(q);
      await expect(page.locator(`[data-testid="home-course"][href$="/course/${id}"]`)).toHaveCount(1);
    }
    await filter.fill('knn');
    await expect(page.getByRole('link', { name: /K-Nearest Neighbors/ })).toBeVisible();
    await page.getByRole('link', { name: /trong nội dung các bài/ }).click();
    await expect(page).toHaveURL(/#\/search\?q=knn/);
    // The search page loads lazily: wait until it shows, with the query carried over.
    await expect(page.getByRole('heading', { level: 1, name: 'Tìm kiếm toàn nền tảng' })).toBeVisible();
    await expect(page.locator('main input').first()).toHaveValue('knn');

    // Pinning puts the course under "Môn của bạn" and survives a reload.
    await page.goto('/#/');
    await expect(page.locator('#mon-cua-ban')).toHaveCount(0);
    await page.getByRole('button', { name: 'Ghim Agent Harness lên đầu' }).click();
    await expect(page.locator('#mon-cua-ban')).toBeVisible();
    await page.reload();
    await expect(page.getByRole('button', { name: 'Bỏ ghim Agent Harness' }).first()).toBeVisible();
    await page.getByRole('button', { name: 'Bỏ ghim Agent Harness' }).first().click();
    await expect(page.locator('#mon-cua-ban')).toHaveCount(0);
  });

  test('learning path: home, path courses, playground and lesson sims', async ({ page }) => {
    test.setTimeout(180_000);
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(err.message));

    // Home answers "where do I start": the first path lesson.
    await page.goto('/#/');
    await page.getByRole('link', { name: /Đọc bài đầu tiên/ }).click();
    await expect(page.locator('main h1')).toHaveText('AI, Machine Learning và Deep Learning');

    // Every path course is complete: no unwritten sections.
    for (const id of ['ai-basics', 'llm', 'llm-apps', 'agents', 'harness']) {
      await page.goto(`/#/course/${id}`);
      await expect(page.locator('main h1')).toBeVisible();
      await expect(page.getByText(/Đang soạn/)).toHaveCount(0);
    }

    // Playground: each sim opens, loads and links back to its lesson.
    await page.goto('/#/playground');
    await expect(page.getByRole('heading', { level: 1, name: 'Phòng mô phỏng' })).toBeVisible();
    for (const key of ['tokenizer', 'rag-pipeline', 'agent-loop', 'harness-debugger', 'retry-strategies']) {
      await page.goto(`/#/playground?sim=${key}`);
      await expect(page.locator('figure.sim').first()).toBeVisible();
      await expect(page.getByText(/Đang tải mô phỏng/)).toHaveCount(0);
      await expect(page.getByText(/Mô phỏng này gặp lỗi/)).toHaveCount(0);
    }

    // Inline sims in the new lessons.
    for (const id of ['ai-05', 'llm-03', 'llm-05', 'llm-10', 'app-05', 'app-08', 'agt-02', 'hns-02', 'hns-14']) {
      await page.goto(`/#/lesson/${id}`);
      await expect(page.locator('figure.sim').first()).toBeVisible();
      await expect(page.getByText(/Đang tải mô phỏng/)).toHaveCount(0);
      await expect(page.getByText(/Mô phỏng này gặp lỗi/)).toHaveCount(0);
    }

    // Phones: no sideways scroll on the new pages.
    await page.setViewportSize({ width: 390, height: 844 });
    for (const route of [
      '/#/',
      '/#/playground?sim=harness-debugger',
      '/#/course/harness',
      '/#/lesson/hns-02',
      '/#/lesson/hns-20',
      '/#/lesson/llm-15',
      '/#/lesson/app-08',
      '/#/lesson/ai-06',
    ]) {
      await page.goto(route);
      await expect(page.locator('main h1')).toBeVisible();
      await expect(page.getByText(/Đang tải/i)).toHaveCount(0);
      const hasOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 4);
      expect(hasOverflow, `Horizontal overflow at 390 on ${route}`).toBe(false);
    }

    // A sim inside a lesson keeps its own table style: the prose table rules (padding, collapse,
    // min-width) must not reach it, or the attention grid no longer fits a phone.
    for (const id of ['llm-05', 'xla-45']) {
      await page.goto(`/#/lesson/${id}`);
      const sim = page.locator('figure.sim').first();
      await expect(sim).toBeVisible();
      await sim.evaluate((f) => f.querySelectorAll('details').forEach((d) => (d.open = true)));
      const fit = await sim.locator('table').first().evaluate((t) => ({
        width: t.scrollWidth,
        box: t.parentElement!.clientWidth,
        prosePadding: ((cs) => cs.paddingTop === '8px' && cs.paddingRight === '12px')(getComputedStyle(t.querySelector('td')!)),
      }));
      expect(fit.width, `sim table wider than its box on ${id}`).toBeLessThanOrEqual(fit.box);
      expect(fit.prosePadding, `prose table padding reached the sim on ${id}`).toBe(false);
    }
    expect(errors).toEqual([]);
  });

  test('code is shown as typed, without font ligatures', async ({ page }) => {
    await page.goto('/#/lesson/py-04');
    await expect(page.locator('main h1')).toBeVisible();
    const inline = page.locator('main p code', { hasText: '!= sys.base_prefix' });
    await expect(inline).toBeVisible();
    const block = page.locator('main pre code').first();
    for (const el of [inline, block]) {
      expect(await el.evaluate((n) => getComputedStyle(n).fontVariantLigatures)).toBe('none');
    }
  });

  test('every lesson route renders cleanly without page errors or broken images', async ({ page }) => {
    test.setTimeout(300_000);
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(err.message));

    expect(ALL_LESSONS.length).toBeGreaterThanOrEqual(112);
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
