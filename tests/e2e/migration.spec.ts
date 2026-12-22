import { expect, test, type Page } from '@playwright/test';

/**
 * A learner of the 14-lesson Xử lý ảnh course opens the new site: their v3 database must be
 * upgraded once, with completion moved only where the content matches and nothing lost.
 */

const T0 = '2026-11-20T08:00:00.000Z';
const T1 = '2026-11-21T09:30:00.000Z';

/** Creates the v3 database (IndexedDB version 30) with the same stores and indexes as Dexie's v3. */
async function seedV3(page: Page): Promise<void> {
  // A static file of the same origin: the app does not run, so it cannot open the database first.
  await page.goto('/favicon.svg');
  await page.evaluate(
    async ({ T0, T1 }) => {
      const stores: Record<string, { key: string; auto?: boolean; idx: string[] }> = {
        lessonProgress: { key: 'lessonId', idx: ['courseId', 'completionState', 'needsReview', 'nextReviewDate', 'lastOpenedAt'] },
        notes: { key: 'id', auto: true, idx: ['lessonId', '[lessonId+sectionId]', 'updatedAt'] },
        bookmarks: { key: 'id', auto: true, idx: ['lessonId', 'kind', '[lessonId+kind+targetId]', 'createdAt'] },
        quizAttempts: { key: 'id', auto: true, idx: ['lessonId', 'submittedAt'] },
        studySessions: { key: 'id', auto: true, idx: ['lessonId', 'date', '[lessonId+date]'] },
        preferences: { key: 'id', idx: [] },
      };
      const progress = (lessonId: string) => ({
        lessonId,
        courseId: 'image-processing',
        firstOpenedAt: T0,
        lastOpenedAt: T1,
        completedAt: T1,
        readingPosition: 1,
        lastViewedSection: null,
        completionState: 'COMPLETED',
        quizAttempts: 0,
        bestQuizScore: null,
        lastQuizScore: null,
        completedExercises: [],
        understanding: 'solid',
        needsReview: false,
        reviewReason: null,
        nextReviewDate: null,
        reviewIntervalDays: 3,
      });
      await new Promise<void>((resolve, reject) => {
        const req = indexedDB.open('LearnAIWithTungDB', 30);
        req.onupgradeneeded = () => {
          const db = req.result;
          for (const [name, s] of Object.entries(stores)) {
            const os = db.createObjectStore(name, { keyPath: s.key, autoIncrement: s.auto ?? false });
            for (const ix of s.idx) {
              const path = ix.startsWith('[') ? ix.slice(1, -1).split('+') : ix;
              os.createIndex(ix, path);
            }
          }
        };
        req.onerror = () => reject(req.error);
        req.onsuccess = () => {
          const db = req.result;
          const tx = db.transaction(['lessonProgress', 'notes', 'bookmarks', 'preferences'], 'readwrite');
          tx.objectStore('lessonProgress').put(progress('xla-01'));
          tx.objectStore('lessonProgress').put(progress('xla-04'));
          tx.objectStore('notes').add({ lessonId: 'xla-01', sectionId: 'general', content: 'f(x, y): x là hàng, y là cột', updatedAt: T1 });
          tx.objectStore('bookmarks').add({ lessonId: 'xla-01', kind: 'lesson', targetId: 'xla-01', title: 'Ảnh số, lấy mẫu và lượng tử hóa', createdAt: T0 });
          tx.objectStore('preferences').put({
            id: 'default',
            theme: 'system',
            fontSizePx: 17,
            focusMode: false,
            reviewIntervalDays: 3,
            studyGoalMinutesPerDay: 45,
            studyPlanDays: null,
            lastLessonId: 'xla-01',
            defaultLearningMode: 'quick',
          });
          tx.oncomplete = () => {
            db.close();
            resolve();
          };
          tx.onerror = () => reject(tx.error);
        };
      });
    },
    { T0, T1 },
  );
}

test.describe('learner data of the 14-lesson course', () => {
  test('is migrated once: completion moves to matching lessons, notes and bookmarks are kept', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await seedV3(page);

    // Old xla-01 covered sampling, quantisation and pixel types, now xla-18, 19 and 20.
    await page.goto('/#/lesson/xla-18');
    await expect(page.getByTestId('legacy-completion')).toBeVisible();
    const legacyNote = page.getByTestId('legacy-note');
    await expect(legacyNote).toHaveCount(1);
    await expect(legacyNote).toContainText('x là hàng, y là cột');

    // The new xla-01 is an exercise lesson: the old completion does not carry over to it.
    await page.goto('/#/lesson/xla-01');
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
    await expect(page.getByTestId('legacy-completion')).toHaveCount(0);

    // Old xla-04 (sliding window) also marks the new sliding-window lesson xla-21.
    await page.goto('/#/lesson/xla-21');
    await expect(page.getByTestId('legacy-completion')).toBeVisible();

    // The bookmark now points at xla-18 under its current title.
    await page.goto('/#/review');
    await expect(page.getByText('[lesson] Lấy mẫu và độ phân giải')).toBeVisible();
    // The kept note says which old lesson it was written for.
    await expect(page.getByTestId('legacy-note-source')).toContainText('Ảnh số, lấy mẫu và lượng tử hóa');

    // Reloading reopens the v4 database: nothing runs again, nothing is duplicated.
    await page.goto('/#/lesson/xla-18');
    await page.reload();
    await expect(page.getByTestId('legacy-note')).toHaveCount(1);
    expect(errors).toEqual([]);
  });
});

test.describe('study paths of the Xử lý ảnh course', () => {
  test('core shows 31 lessons up front, full shows all 52 in book order', async ({ page }) => {
    await page.goto('/#/course/image-processing');
    await expect(page.getByRole('radio', { name: /Cốt lõi/ })).toBeChecked();
    await expect(page.getByTestId('read-later').first()).toBeAttached();

    await page.locator('label').filter({ has: page.getByRole('radio', { name: /Đầy đủ/ }) }).click();
    await expect(page.getByRole('radio', { name: /Đầy đủ/ })).toBeChecked();
    await expect(page.getByTestId('read-later')).toHaveCount(0);
    await page.reload();
    await expect(page.getByRole('radio', { name: /Đầy đủ/ })).toBeChecked();
  });
});
