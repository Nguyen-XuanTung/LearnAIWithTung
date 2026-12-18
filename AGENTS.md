# AGENTS.md - Engineering and Content Guidelines for LearnAIWithTung

Read `CLAUDE.md` next: it explains the lecture format, lesson markdown blocks, simulations and the textbook rules.

## 1. Repository Identity and Ports
- Product: **LearnAIWithTung (Học AI cùng Tùng)**
- Canonical local demo/dev port: **5700** (`strictPort: true`, `http://localhost:5700`)
- Preview port: **5701** (`strictPort: true`)
- Playwright E2E port: **5702** (`strictPort: true`)
- Do NOT touch ports used by VCraft (5173, 8080, 3307, 5174, 15173, 18080) or SystemLab (5200, 5201, 5202).

## 2. Single Source of Truth
- Curriculum structure lives in `content/curriculum.json`.
- Lesson prose lives in `content/<course>/<id>.md`.
- Runnable Python scripts live in `examples/<course>/<id>.py` with `# === SNIPPET: <key> | <label> ===` markers.
- `scripts/verify_examples.py` executes each `.py` script in `.venv` and emits `src/generated/examples/<id>.json` (with SHA-256 hash and real stdout). Never fake outputs.
- Notebooks (`notebooks/<course>/<id>.ipynb`) are executed top-to-bottom via `scripts/verify_notebooks.py`.

## 3. Vietnamese Prose and Math Rules
- Zero Unicode em dash (`U+2014`) or en dash (`U+2013`) in prose/UI/JSON.
- Zero emojis in lesson prose or educational components.
- Natural Vietnamese sentence-case headings (e.g., `## Ý tưởng cốt lõi`).
- Avoid AI clichés and chained parenthetical English glosses.
- Use `\mid` instead of `|` inside Markdown inline LaTeX math (`$P(y \mid x)$`).
- Follow `docs/content/NOTATION_CONVENTIONS.md` and `docs/content/TERMINOLOGY.md`.

## 4. Verification Gates
Before committing or releasing:
1. `.venv\Scripts\python.exe scripts/lint_vietnamese.py`
2. `.venv\Scripts\python.exe scripts/verify_examples.py`
3. `.venv\Scripts\python.exe scripts/verify_notebooks.py`
4. `.venv\Scripts\python.exe scripts/validate_content.py`
5. `node scripts/validate_math.mjs`
6. `.venv\Scripts\python.exe -m pytest tests/python`
7. `npm run typecheck && npm run lint && npm run test:unit && npm run build`
8. `.venv\Scripts\python.exe scripts/check_git_hygiene.py`
