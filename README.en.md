# Learn AI with Tung (LearnAIWithTung)

> **Understand the intuition, read clean Python code, practice step by step.**

An open-source, self-contained Vietnamese learning platform and complete curriculum for **Foundations**, **Machine Learning**, **Deep Learning**, **Computer Vision**, and **Natural Language Processing**.

## Overview

LearnAIWithTung (Vietnamese title: *Học AI cùng Tùng*) is a 100% static, local-first web application paired with a verified Python codebase and Jupyter notebook collection. No API keys, no GPU, and no backend server are required.

- **5 mandatory courses, 82 sequential lessons**:
  - `foundations`: 8 lessons (`fnd-01` to `fnd-08`) + 16-question course assessment
  - `machine-learning`: 26 lessons (`ml-01` to `ml-26`, plus ISLP supplementary topics) + 42-question assessment
  - `deep-learning`: 20 lessons (`dl-01` to `dl-20`) + 32-question assessment
  - `computer-vision`: 16 lessons (`cv-01` to `cv-16`) + 26-question assessment
  - `natural-language-processing`: 12 lessons (`nlp-01` to `nlp-12`) + 22-question assessment
- **Interactive learning assets**:
  - **82 executed Python scripts** (`examples/<course>/<id>.py`) verified on CPU via `scripts/verify_examples.py` with SHA-256 digests and captured real `stdout`.
  - **82 top-to-bottom executed Jupyter notebooks** (`notebooks/<course>/<id>.ipynb`).
  - **25 TypeScript interactive browser playgrounds** for intuition building.
  - **327 lesson quiz questions**, **82 guided coding exercises**, **138 assessment questions**, **155 bilingual glossary terms**, **21 algorithm reference sheets**, and **45 core formula entries**.
  - **Local IndexedDB progress tracking** with JSON export/import backup (`#/backup`).

## Quick Start (One Command)

```powershell
# Start the local production demo server at http://localhost:5700
python scripts/run_demo.py

# Lifecycle commands
python scripts/run_demo.py --no-open
python scripts/run_demo.py --status
python scripts/run_demo.py --rebuild
python scripts/run_demo.py --stop
```

Ports used exclusively by LearnAIWithTung:
- `5700`: Local demo & Vite dev server (`strictPort: true`)
- `5701`: Vite preview server
- `5702`: Playwright E2E test server

## Development & Verification

```powershell
# Frontend setup and tests
npm install
npm run typecheck
npm run lint
npm run test:unit
npm run build
npx playwright test --reporter=list

# Python environment and verification gates
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/lint_vietnamese.py
.venv\Scripts\python.exe scripts/verify_examples.py
.venv\Scripts\python.exe scripts/verify_notebooks.py
.venv\Scripts\python.exe scripts/validate_content.py
node scripts/validate_math.mjs
.venv\Scripts\python.exe -m pytest tests/python
.venv\Scripts\python.exe scripts/check_git_hygiene.py
```

## Documentation & Licenses

- Vietnamese primary documentation: [README.md](README.md)
- Release handoff report: [FINAL_RELEASE_REPORT.md](FINAL_RELEASE_REPORT.md)
- Verification reports: `docs/verification/`
- Software license: **MIT** ([LICENSE](LICENSE))
- Educational content license: **CC BY-SA 4.0** ([CONTENT_LICENSE.md](CONTENT_LICENSE.md))
- Sources & attributions: [ATTRIBUTION.md](ATTRIBUTION.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
