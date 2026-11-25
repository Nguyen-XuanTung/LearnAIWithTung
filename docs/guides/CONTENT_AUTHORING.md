# Hướng dẫn biên soạn và kiểm chứng bài học

## 1. Cấu trúc tệp của một bài học (`<id>`)

- `content/<course>/<id>.md`: Nội dung bài giảng tiếng Việt kèm YAML frontmatter và công thức KaTeX.
- `examples/<course>/<id>.py`: Script Python chạy độc lập trên CPU, có `# === SNIPPET: <key> | <label> ===`.
- `solutions/<course>/<id>_solution.py`: Lời giải Python chạy được cho bài tập thực hành.
- `exercises/<course>/<id>.json`: Tối thiểu 3 câu hỏi quiz có `explanation` và 1 bài tập có `hints`, `solution`.
- `public/diagrams/<id>.svg`: Hình minh họa SVG nguyên bản hợp lệ XML.
- `notebooks/<course>/<id>.ipynb`: Notebook thực hành đồng bộ với script mẫu.

## 2. Quy trình kiểm chứng sau khi sửa nội dung

```powershell
.\.venv\Scripts\python.exe scripts/verify_examples.py --lesson <id>
.\.venv\Scripts\python.exe scripts/verify_notebooks.py --lesson <id>
.\.venv\Scripts\python.exe scripts/validate_content.py
.\.venv\Scripts\python.exe scripts/lint_vietnamese.py
node scripts/validate_math.mjs
```
