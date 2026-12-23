# CLAUDE.md

Working notes for agents on LearnAIWithTung (Học AI cùng Tùng). AGENTS.md holds the hard rules
(ports, prose rules, verification gates); this file explains how the project is put together now.

## Product direction (agreed with the owner)

- Each lesson is one complete lecture: why the idea is needed, a hand calculation on small numbers,
  the formula, an interactive figure where it helps, then exercises with verified solutions.
- No reading modes, flashcards, streaks, badges, dashboards, chatbots or in-browser Python.
- Keep: progress, notes, bookmarks, search, continue reading.
- Priority course: Xử lý ảnh, following the textbook by Lê Thanh Hà with page references. 52 lessons
  (branch `xla/overhaul`): seven chapters, one exercise lesson per chapter from 2 to 7 (xla-01, 25, 32,
  38, 42, 48), then appendix reading (xla-49 to 51) and MATLAB to Python (xla-52). Shown in book order;
  old IDs xla-01 to xla-14 keep their quizzes, so ID numbers are not in order.
- Two study paths over the same XLA lessons: core (31 lessons, `core: true`, set by `CORE` in
  `scripts/xla_curriculum/apply_xla.py`) and full (52). The choice lives in localStorage
  (`src/lib/studyPath.ts`). The site never calls anything exam scope; core is our suggestion only.
- Image lab at `/lab`: sample pictures or a local file, processed in the browser, never uploaded.
- Never change a lesson ID or a quiz ID. Learner data in IndexedDB is keyed by them.
- The 14 old XLA IDs now hold different or wider lessons. Dexie v4 migrates old learner data once
  (`src/storage/legacyXla.ts`, `LEGACY_XLA`: which new lessons truly cover each old one). Completion
  is copied only there, notes become read-only `legacy-*` notes, every changed record is kept in
  `legacyArchive` (also in backups). Never delete learner data silently. Old quizzes whose content
  moved carry `reviewOf: "<lessonId>"` and show "ôn lại bài ..." with a link.
- V2 learning path (branch `v2/llm-agent-harness`): five courses with `pathStep` 1 to 5, `ai-basics`,
  `llm`, `llm-apps`, `agents`, `harness`, 70 lecture lessons, one idea each, 3 to 7 minutes, ending in
  a few self-check questions with folded solutions. Voice and structure: `docs/content/LESSON_STYLE_V2.md`.
  The older modules are the "Thực hành có code" track; `docs/audit/V2_AUDIT.md` classifies them.
- V3 (branch `feature/visual-learning-v3`): every published course except XLA is reworked to the
  visual-first lecture in `docs/content/LESSON_STYLE_V3.md` (situation, computed figure, short text,
  hand example, formula, self-check, deep parts folded). Progress per lesson lives in
  `docs/audit/v3_status.json`; `scripts/v3_review.py` writes `docs/audit/V3_CURRICULUM_REVIEW.md`
  with before and after measured against the released commit (`v3_baseline.json`, a3cfabf).
  All 231 lessons are assessed (179 reworked, 52 XLA kept); `docs/audit/V3_HANDOVER.md` is the handover for acceptance.
- Home page: every course in five groups from `homeGroups` in `curriculum.json` (each course once,
  checked by validate_content), with a filter over names, `aliases` and lesson titles, and pins
  in localStorage (`src/lib/pinnedCourses.ts`).
- Owner rules: commit at milestones with no Co-authored-by trailer. Never merge to `main` or touch
  production (GitHub Pages deploys from `main`) before the owner accepts the work.

## Textbook rules

- The PDF `XuLyAnh-In20.4.pdf` and `sources/` are gitignored. Never commit, upload or quote them at length.
- Write lessons in our own words with new examples; cite pages as `tr.61`.
- `docs/sources/xla-index.md` maps sections to pages, lists known misprints and contradictions
  (cautions 1 to 84, each tagged In, Tính, Quy ước, Thư viện or Chưa đủ căn cứ, with a summary table)
  and holds the lesson to page table. Read it before writing an XLA lesson.
  Printed page p of the PDF is `doc[p-1]` in PyMuPDF. Check the book's matrices in a scratch folder only. When the book is unclear, say so in a
  `> [!book]` callout and tell the learner to ask the lecturer; never silently "fix" the book. Word
  these notes neutrally ("in ngược dấu", "không khớp", "cần giảng viên xác nhận"). We have no MATLAB:
  MATLAB behaviour comes from MathWorks documentation, never claim it was run.

## Content pipeline

- `content/curriculum.json`: courses and lessons. `image-processing` is course order 0, with
  `textbook` and `outline` (chapter, title, pages, optional lessonId) shown on the course page.
- `content/<course>/<id>.md`: lesson prose. `format: lecture` in front matter means one body;
  older lessons are `classic` and are merged into body plus an optional "Đọc thêm" part.
- `exercises/<course>/<id>.json`: quizzes (single_choice, multiple_choice, true_false, numeric,
  code_output). Append new quizzes; do not renumber old ones.
- `examples/<course>/<id>.py` with `# === SNIPPET: key | label ===` markers, executed by
  `scripts/verify_examples.py --lesson <id>`, which writes `src/generated/examples/<id>.json`.
  A snippet runs to the next marker (there is no end marker), so a `main_run` marker before
  `def main()` keeps the last snippet to its own functions.
- `datasets/*.csv` are synthetic, written by `scripts/gen_datasets.py` (one seed per file; `datasets/README.md`
  gives method and history). Never edit them by hand; `tests/python/test_datasets.py` checks byte-identical
  regeneration. After changing a generator, rerun every example that reads the file and update its lessons.
  Keep each column's convention: `return_pct` in the stock file is a log return in percent (ts-04 relies on it).
- `scripts/validate_content.py` builds `src/generated/lessons/*.json`, the search index and the
  manifest. It also checks the lesson blocks below and fails on links to lessons not yet written.
  Run it after every content edit.
- Path lessons keep metadata in `curriculum.json` (part, objectives, lede, estimatedMinutes, sources).
  Every source id must exist in `docs/research/SOURCE_REGISTRY.md`; add the row first.
- `verify_examples.py` skips lecture lessons that have no example file. hns-20 has one.
- Notebooks (`notebooks/<course>/<id>.ipynb`, offered for download and Colab when they exist) of lecture lessons
  are generated from the verified example: `scripts/build_notebooks.py <id>` (or `--v3-done`), then
  `verify_notebooks.py --lesson <id>`. Never edit them by hand; rebuild after every change to the example.
- XLA lesson metadata (title, section, pages, lede, objectives, chapter goals, lab tool per chapter)
  lives in `scripts/xla_curriculum/` (`xla_plan.py`, `xla_meta/<id>.json`). Run `apply_xla.py`, then
  `validate_content.py`, then `apply_xla.py` again (study minutes read the generated reading time).
- Quiz files exist only for xla-01 to xla-14 and xla-43 to xla-46; newer XLA lessons end with a
  self-check of hint and solution callouts instead.
- XLA figures: `scripts/gen_xla_figures.py <group>` (one group per chapter, c1 to c7, and pa for the
  appendices; no argument runs all) writes `public/images/xla/fig/` and `figures.json`. Most groups load a lesson's example
  module through `example_namespace("xla-NN")`, so a figure shows exactly what the snippet printed.
  Source pictures are self-made or from `public/images/xla/samples/` (licences in LICENSES.md). Never
  reuse the book's figures and never use generated images to stand in for an algorithm's output.
  `scripts/audit_xla_figures.py` checks files, captions, caption parameters against `figures.json`
  and licence rows; run it after adding figures.
- Figures for the other courses: `scripts/gen_figures.py <group>` (modules in `scripts/figlib/`)
  writes `public/images/fig/<group>/` and `figures.json`. Numbers come from the lesson's example
  (`figlib.example`), from the sims' own data (`llmData.ts`, `agent.ts`) or from a retrained model
  checked against the recorded stdout. A rerun gives the same bytes: each figure starts from
  `plt.rcdefaults()` and the site style, and `save()` writes comma decimals on default ticks.
  Groups: ai, app, cv, dl, ds, gen, harness, kag, llm, ml, nlp, ops, pap, py, ts. The cv group processes licensed photos from
  `public/images/xla/samples/` with the lesson's own functions and records each source in the meta.
- `check_git_hygiene.py` (CI and AGENTS gates) fails on a home-folder path with a real user name or a markdown
  `file://` link in any tracked text file. `verify_examples.py` and `verify_notebooks.py` replace the home folder
  with `~` in recorded output (`scripts/local_paths.py`). Lessons name example files in code font; the reader's
  code panel offers the downloads.
- The academic CI (`academic-verification.yml`, Ubuntu, Python 3.13) reruns every example, checks `output` blocks
  against that Linux stdout and uploads it as the `verified-examples-linux` artifact. XGBoost results and the last
  digits of statsmodels optimizers (ETS, SARIMAX) differ from the Windows run even at the pinned versions, as do
  timings, file sizes and the Python version: keep them out of `output` blocks. Linux stdout kept as evidence for
  such lessons lives in `docs/audit/platform_runs/`.
- `validate_content.py` writes `imageSizes` for lessons with images; the reader sets width and
  height so the page does not jump. Output lines quoting round-off digits (1e-7 and below) fail,
  p-values such as 1.62e-24 included: give those in prose as an order of magnitude.
- Minutes: home, course and lesson pages all show `estimatedMinutes`. For non-XLA lectures it is computed from
  the required part only by `scripts/set_minutes.py` (`study_minutes` in validate_content: prose, captions and
  text diagrams at 200 syllables a minute, plus 0,25 per image, matrix or display formula and 1 per sim; code,
  output and folded callouts excluded) and validate_content fails when it is stale: rerun set_minutes after
  editing a lecture. XLA keeps its own minutes from `apply_xla.py`. `readingMinutes` is still generated.

## Lesson markdown extensions

A fenced block whose only line is the spec. The id goes on the line after the fence:

    ```sim
    window-grid kernel=mean border=replicate
    ```

- `sim`: an interactive figure from `src/sims/registry.ts`. Unknown ids fail the unit test
  `tests/unit/sim-registry.test.ts`. `playground`: an older lab from `src/visualizations`
  (id as in `PlaygroundSwitch.tsx`, checked by validate_content), embedded in place.
- `snippet`: the line is a snippet key of the lesson's verified example. Outside XLA, snippets over
  14 lines open collapsed, and lecture lessons fold the old quiz under one line.
- `output`: every non-empty line must appear verbatim in the verified stdout. Copy, never retype.
  Lines with aligned columns (two or more spaces between items), lines starting with `[` and rows of
  five or more numbers never wrap (`isFixedOutputLine`); the block scrolls sideways inside itself.
  Other lines wrap with a hanging indent. Short lines (about 40 characters) still read best. A leading
  `>` of the line is stripped, so blocks work inside callouts with the `> ` prefix.
- `figure`: optional `cols: N` (phones show at most two, `phone: 1` stacks them), then
  `path | caption [| pixelated]` lines and a `caption:` line; a lone image may omit its own caption
  and then uses the block caption as alt text. No `|` inside a caption. `matrix`: `[Title | shade=N]`, rows of numbers, `*` marks a
  cell, `~` a padded cell, at least one numeric cell; optional `caption:`.
- Sim specs are ASCII only: `[a-z0-9-]+` then `key=value` words.
- Callouts: `> [!hint] Gợi ý` (folded), `> [!solution] Lời giải` (folded), `> [!deep] Đào sâu: ...` (folded),
  `> [!book] Đối chiếu giáo trình` (folded, the summary adds the first `tr.N` it cites), `> [!note] Title`,
  `> [!warn] Cần lưu ý`, `> [!sources]` (compact list at the end).
- Text diagrams, readable on phones: `sequence` (`actors:` line, 2 to 5 actors, `A -> B: msg`,
  `A --> B: reply`, `A: note`), `pipeline` (`Box | detail`, at most 7, `loop:` line), `stack`
  (`Layer | detail`, at most 6). A leading `*` highlights a box; an optional `caption:` line.
- ```text blocks wrap on phones; use them for prompts and plain output.
- Images: `![alt](/images/xla/camera.png "Caption")`; the file must exist under `public/`.

## Simulations

- `src/sims/*.tsx`, one default export per sim, lazy loaded. Shared controls in `src/sims/ui.tsx`
  (Seg, Slider, SelectBox, GrayCanvas, SimFrame). Pure math in `src/sims/math/*.ts`.
- Every number a sim shows must come from tested math: `tests/unit/pilot-sims.test.ts` compares
  against `tests/fixtures/pilot_reference.json`, generated by `scripts/gen_pilot_fixtures.py`
  (numpy, scipy.ndimage, torch). Regenerate the fixture when the math changes.
- The pilot sims (window-grid, image-window, filter-window, histogram-eq, noise-lab) use
  `src/sims/math/image.ts` and the pilot fixture above. The later XLA sims (quantize-sample, aliasing,
  point-transform, morph-grid, dft-1d, spectrum-2d, freq-filter, wiener, color-space, edge-detect,
  threshold-seg, huffman, dct-block) add `src/sims/math/xla.ts`, tested by `tests/unit/xla-sims.test.ts`
  against `tests/fixtures/xla_reference.json` from `scripts/gen_xla_fixtures.py`. That script imports
  the example modules xla-45 (entropy, huffman), xla-46 (arithmetic, binary_code) and xla-14 (dct_matrix,
  zigzag, jpeg_block), so keep those functions verbatim and TS and Python rounding identical (round half away
  from zero, Huffman tie order). `tests/unit/png-gray.ts` decodes the test images.
- LLM and agent sims (tokenizer, next-token with `controls`, vector-sim, attention, context-window,
  tool-call, rag-pipeline, agent-loop, harness-debugger, retry-strategies) use `src/sims/math/llm.ts`,
  `src/sims/math/agent.ts` and `src/sims/data/llmData.ts`, tested by `tests/unit/llm-sims.test.ts` and
  `agent-sims.test.ts`. All data is simulated and labelled so; nothing calls a paid API.
- The agent and harness lessons share one running example in `agent.ts`: the November revenue report
  from three CSV files (79,95 triệu), an October file as a trap, an injected email note in the HCM file,
  and a first read that times out. `examples/harness/hns-20.py` replays it in Python.
- Before writing a claim like "median wins", read the number off the running sim. To probe a sim's
  math, run a throwaway script with `npx vite-node` and delete it afterwards.
- Data colours: `--data-1` blue circles and `--data-2` orange squares, always with a legend.
  Never put two vertical scales in one chart.
- Wide figures use `.wide` (52rem on large screens). Check at 390px: nothing may need sideways scroll.

## UI map

- `src/components/layout/AppShell.tsx`: header only (Môn học, Ôn tập, search, theme, "Thêm" menu
  with font size and secondary pages). No sidebar.
- `src/features/curriculum/HomePage.tsx`: first-lesson card or continue card, the course filter, a one-line
  row of group jumps on phones and tablets, pinned courses, then every course by group.
  `CoursePage.tsx` (`/course/:courseId`): lessons grouped by `part`, or the textbook outline for XLA
  with the core or full path switch and a "đọc sau" list per chapter.
- `src/features/playground/PlaygroundPage.tsx` (`/playground?sim=key`): every LLM and agent sim, each
  linked to its lesson.
- `src/features/lab/LabPage.tsx` (`/lab?tool=key`): the image lab. `labMath.ts` only composes the tested
  sim math (image.ts, xla.ts); tests in `tests/unit/lab.test.ts` and `tests/e2e/lab.spec.ts`, which also
  checks that no request other than GET leaves the page. `labTools.ts` holds each tool's text (what,
  what to try, how to read the result) and its lessons; the lesson header links to its tools.
- `src/features/lesson-reader/LessonReaderPage.tsx`: one reading flow, table of contents rail on
  xl screens and a bottom sheet on smaller ones, opened from a "Mục lục" button portalled into the header
  (`#header-page-slot`; nothing floats over the text), resume note from `lastViewedSection`, progress footer.
  Previous and next follow the chosen study path.
- `src/storage/db.ts`: Dexie schema v4. `tests/unit/legacy-xla-migration.test.ts` and
  `tests/e2e/migration.spec.ts` (seeds a v3 database in the browser) cover the migration.
- `src/features/lesson-reader/MarkdownView.tsx`: markdown, KaTeX, callouts, sim/snippet/output blocks.
- Styles and tokens: `src/styles/index.css`. Prose font Literata, UI font Be Vietnam Pro. Code
  turns font ligatures off, so `!=` and `>=` read as typed.
- Every published lesson is a lecture now. The classic reader path (body plus a folded "Đọc thêm") is still
  tested: `reader-flow.test.tsx` serves pap-03 as it was before V3 from `tests/fixtures/classic-*-pap-03.json`.

## Writing style

- Vietnamese, natural sentence-case headings, no em or en dashes, no emoji.
- Comma decimals in prose (4,78) and `4{,}78` in LaTeX. Use `\mid` inside inline math.
- Long inline fractions are unreadable on phones: write `(a + b)/9`, keep `\tfrac` for short ones.
- Keep English terms next to the Vietnamese one the first time: lược đồ xám (histogram).
- Link other lessons by title, not "bài trước" or "bài sau"; course order follows the textbook.
- Facts: never invent citations, numbers or product features. Vendor figures are attributed and
  dated ("theo bảng giá của Anthropic tại thời điểm viết"); prices in examples are marked giả định.
  VNPT AI Hackathon: only the verified facts in the registry. For 2026, two university posts (15 and 19/12/2026,
  rows `vnpt-hackathon-2026-*`) give the theme, launch dates and the two tracks (The Builder: autonomous AI Agent
  systems); no rules, rounds or scoring were published as of 23/12/2026, and hns-21 says so.

## Checks before handing work back

Run the gates listed in AGENTS.md section 4, plus `npx playwright test` after `npm run build`
(it serves `dist` on 5702). For UI work also start `npm run dev` (port 5700) and look at the pages at
1440px and 390px. Lint also runs on docs, so docs follow the same prose rules.

## Local log

`.ai-local/work.log` is gitignored. Add a dated entry of at most five lines after each session.
