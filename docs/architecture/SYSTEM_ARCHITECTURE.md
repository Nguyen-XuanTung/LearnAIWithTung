# System Architecture - LearnAIWithTung

## 1. Architectural Philosophy
LearnAIWithTung is a **static, local-first educational web platform** designed around content integrity, zero backend dependency, and deterministic code verification:
- **Content Layer (`content/`, `examples/`, `notebooks/`, `exercises/`, `solutions/`, `public/diagrams/`)**: Human-readable canonical Markdown lessons, runnable Python scripts, executed Jupyter notebooks, structured JSON exercises/quizzes, and original SVG diagrams.
- **Verification & Build Pipeline (`scripts/`)**: Executes every Python example and Jupyter notebook in an isolated CPU `.venv`, lints Vietnamese prose, checks KaTeX math syntax, prevents code drift via SHA-256 checksums, and compiles lazy-loadable JSON payloads into `src/generated/`.
- **Web Application (`src/`)**: React 19 + TypeScript (strict) + Vite SPA with Dexie IndexedDB local persistence, accent-insensitive Vietnamese search, 25 interactive math/ML/DL/CV/NLP playgrounds verified against Python fixtures, and strict port isolation (`5700` dev/demo, `5701` preview, `5702` E2E).

## 2. Data Flow (Zero Code Drift)
1. Author writes `examples/<course>/<id>.py` with `# === SNIPPET: <key> | <label> ===` markers.
2. `scripts/verify_examples.py` executes `.py` in `.venv`, captures real `stdout`, extracts snippets, hashes the source file (`sha256`), and writes `src/generated/examples/<id>.json` plus copies `.py` to `public/downloads/examples/<course>/<id>.py`.
3. `scripts/verify_notebooks.py` validates and executes `notebooks/<course>/<id>.ipynb` via `nbclient` and copies verified `.ipynb` files to `public/downloads/notebooks/<course>/<id>.ipynb`.
4. `scripts/validate_content.py` validates metadata, prerequisite DAG, exercise/quiz completeness, glossary/algorithm/formula references, builds per-lesson JSON payloads under `src/generated/lessons/<id>.json` and `src/generated/search-index.json`, and updates `docs/verification/CURRICULUM_COVERAGE.md`.

## 3. Local-First Persistence (`LearnAIWithTungDB`)
- Stored solely in browser IndexedDB for the canonical origin (`http://localhost:5700` locally, or GitHub Pages origin when deployed).
- Tables: `lessonProgress`, `notes`, `bookmarks`, `reviewItems`, `quizAttempts`, `studySessions`, `preferences`.
- Supports JSON backup export, schema-validated previewed import (merge or replace), and safe reset.
