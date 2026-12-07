# Học AI cùng Tùng (LearnAIWithTung)

> **Practice First & Library First: hiểu bản chất, đọc và kiểm chứng được code AI tạo ra, và tự tay làm được dự án thực tế.**

**LearnAIWithTung (Học AI cùng Tùng)** là nền tảng học AI, Machine Learning, Deep Learning, Data Science và Applied AI bằng tiếng Việt, chuyển hoàn toàn sang phương pháp thực hành trước với thư viện chuẩn Python (`pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `pytorch`, `transformers`, `fastapi`, `mlflow`, ...).

Toàn bộ chương trình gồm **14 module (4 giai đoạn)** với **109 bài học** (**89 bài cốt lõi** + **20 chuyên đề tùy chọn**), **109 script Python chạy kiểm chứng 100% trên CPU**, **109 Jupyter Notebook bài học**, **30 Jupyter Notebook dự án (15 Starter + 15 Solution)** và **5 Trung tâm Thực hành Applied AI** được đóng gói tĩnh để học trực tiếp trên trình duyệt hoặc mở thẳng bằng Google Colab.

Production GitHub Pages: https://nguyen-xuantung.github.io/LearnAIWithTung/

---

## 1. Triết lý học tập Practice First & Library First

Nền tảng tập trung rèn luyện năng lực triển khai và kiểm chứng giải pháp AI độc lập cùng AI coding agents thay vì học thuộc công thức hay viết lại mọi thuật toán từ đầu:

- **Lý thuyết đủ dùng:** Hiểu trực giác hoạt động, đầu vào/đầu ra, khi nào nên dùng, khi nào không nên dùng và các giả định quan trọng. Các chứng minh toán học nâng cao được đặt riêng trong chế độ **Chuyên sâu (tùy chọn)**, không chặn tiến độ lộ trình thực hành.
- **Hiểu thư viện & API:** Giải thích lý do chọn thư viện (`pandas`, `scikit-learn`, `statsmodels`, `pytorch`, ...), lớp/hàm cốt lõi, tham số hay chỉnh, lỗi phổ biến và thư viện thay thế.
- **Đọc kết quả & Kiểm chứng:** Phân tích metric, dấu hiệu overfitting, data leakage và mất cân bằng lớp từ output chạy thật.
- **Thực hành đa dạng (Dạng A đến F):** Đọc code, chỉnh sửa code, debug lỗi thực tế, áp dụng trên dữ liệu mới, cải thiện baseline và so sánh nhiều mô hình theo cùng chiến lược validation.
- **AI Coding Practice:** Mỗi bài kèm prompt mẫu để phối hợp với AI agent kèm checklist kiểm chứng output trước khi tin dùng.

Mỗi bài học hỗ trợ **3 chế độ đọc**:
1. **Học nhanh:** Bài toán thực tế, trực giác cốt lõi, khi nào dùng/tránh dùng và mục **Tổng kết nhanh**.
2. **Thực hành (trọng tâm):** Phân tích thư viện, workflow chống data leakage, giải thích từng khối code, đọc kết quả chạy thật và AI Coding Practice.
3. **Chuyên sâu (tùy chọn):** Toán học chuyên sâu, phân tích điều kiện hội tụ và tài liệu chính thức/học thuật.

---

## 2. 5 Trung tâm Thực hành Applied AI

1. **Từ điển Thư viện Python (`#/libraries`):** 24 thư viện chuẩn từ Data/Viz (`numpy`, `pandas`, `polars`, `matplotlib`, `seaborn`) đến ML, Deep Learning, NLP/LLM và MLOps (`scikit-learn`, `statsmodels`, `lightgbm`, `xgboost`, `catboost`, `optuna`, `shap`, `torch`, `transformers`, `sentence-transformers`, `faiss`, `peft`, `fastapi`, `mlflow`, ...) kèm API, pitfalls và code copy-ready.
2. **Ma trận Chọn Mô hình (`#/model-selector`):** Hướng dẫn chọn baseline, contender, metric đánh giá và chiến lược validation cho 9 nhóm bài toán thực tế (Bảng nhỏ/lớn, mất cân bằng, Time Series, NLP, Computer Vision, Retrieval/RAG, GenAI).
3. **Phòng Luyện Đọc Code (`#/code-reading`):** 16 bài lab đọc code, giải thích mục đích khối lệnh và phát hiện lỗi tinh vi do con người hoặc AI agent viết sai.
4. **Debugging Lab Thực chiến (`#/debugging`):** 18 tình huống lỗi thật (`ShapeMismatch`, `DataLeakage`, `MetricTrap`, `SilentNanLoss`, `SettingWithCopy`, ...) với traceback thật, gợi ý từng bước và bản sửa chuẩn.
5. **Dự án End-to-End (`#/projects`):** 15 mini và capstone projects gắn với dataset thật (trong đó có 8 dataset MIT trong `datasets/`) và cặp notebook Starter + Solution mở được trực tiếp trên Google Colab.

---

## 3. Lộ trình 14 Module (109 bài học)

| Giai đoạn | Module | Số bài cốt lõi / tùy chọn | Trọng tâm |
|---|---|---|---|
| Giai đoạn 1 | `python-practical` | 4 / 0 | Python, NumPy, Pandas thực chiến |
| Giai đoạn 1 | `data-science` | 4 / 4 | EDA, Trực quan hóa, Thống kê ứng dụng & Toán đọc thêm |
| Giai đoạn 2 | `ml-fundamentals` | 11 / 3 | Hồi quy, Phân loại, SVM, Tree, Bagging, Boosting |
| Giai đoạn 2 | `ml-advanced` | 5 / 0 | Pipelines nâng cao, LightGBM/XGBoost/CatBoost, Optuna & SHAP |
| Giai đoạn 2 | `unsupervised` | 5 / 0 | Clustering, PCA/UMAP và Anomaly Detection |
| Giai đoạn 2 | `model-evaluation` | 3 / 0 | Validation, Data Leakage, Imbalanced Data & Error Analysis |
| Giai đoạn 2 | `time-series-finance` | 4 / 0 | Chuỗi thời gian, Backtest và Risk Metrics |
| Giai đoạn 3 | `deep-learning` | 16 / 4 | MLP, PyTorch Autograd, AdamW, Regularization, CNN, RNN, Attention |
| Giai đoạn 3 | `computer-vision` | 11 / 6 | OpenCV, Transfer Learning, Augmentation, Detection, Segmentation, ViT |
| Giai đoạn 3 | `nlp` | 9 / 3 | Tiếng Việt, TF-IDF, Embedding, Seq2Seq, BERT/GPT, LoRA |
| Giai đoạn 3 | `genai-llm` | 6 / 0 | Prompting, Structured Output, Embeddings, RAG, Agents & Evals |
| Giai đoạn 4 | `kaggle-applied` | 4 / 0 | Tabular Competition Playbook, Feature Engineering & Ensembling |
| Giai đoạn 4 | `mlops` | 4 / 0 | Model Registry, FastAPI Serving, Docker, Monitoring & Drift |
| Giai đoạn 4 | `paper-repro` | 3 / 0 | Đọc paper, Tái lập thực nghiệm và Ablation Study |

*(Các bài `isSupplementary: true` được gắn nhãn `Tùy chọn` và không tính vào điều kiện hoàn thành 89 bài cốt lõi.)*

---

## 4. Khởi chạy nhanh và phát triển cục bộ

Yêu cầu: Node.js >= 20, npm >= 10, Python >= 3.11.

```powershell
# Cài đặt phụ thuộc JS
npm install

# Khởi chạy dev server tại http://localhost:5700
npm run dev

# Hoặc chạy demo server tĩnh an toàn trên cổng 5700
python scripts/run_demo.py
```

Quy ước cổng của dự án: `5700` (dev/demo), `5701` (preview), `5702` (Playwright E2E).

---

## 5. Cổng kiểm chứng tự động (Verification Gates)

1. `.venv\Scripts\python.exe scripts/lint_vietnamese.py`: 0 em dash/en dash, 0 emoji, tiêu đề tiếng Việt tự nhiên.
2. `.venv\Scripts\python.exe scripts/verify_examples.py`: chạy thật 109/109 script `.py` trong `.venv` và ghi nhận `stdout` kèm SHA-256.
3. `.venv\Scripts\python.exe scripts/verify_notebooks.py`: thực thi top-to-bottom 109/109 notebook bài học (`--projects` để kiểm chứng 15/15 cặp notebook dự án).
4. `.venv\Scripts\python.exe scripts/validate_content.py`: biên dịch và kiểm tra toàn bộ 109 bài học, 14 module và 5 Applied AI Hubs.
5. `node scripts/validate_math.mjs`: kiểm tra toàn bộ biểu thức LaTeX bằng KaTeX.
6. `.venv\Scripts\python.exe -m pytest tests/python`: chạy unit và regression tests Python.
7. `npm run typecheck && npm run lint && npm run test:unit && npm run build`: kiểm tra TypeScript, ESLint, Vitest và bản build production (kèm `GITHUB_PAGES=true`).
8. `.venv\Scripts\python.exe scripts/check_git_hygiene.py`: kiểm tra vệ sinh Git trước khi commit.

---

## 6. Cơ chế lưu tiến độ cục bộ & Giấy phép

- Tiến độ học tập, điểm quiz, bài tập đã làm, ghi chú và bookmark được lưu cục bộ trong IndexedDB (Dexie schema v3 tự động migrate dữ liệu người dùng v1 sang module v2 mà không làm mất lịch sử học).
- Mã nguồn phần mềm: **MIT** ([LICENSE](LICENSE)). Nội dung bài giảng & bài tập: **CC BY 4.0** ([CONTENT_LICENSE.md](CONTENT_LICENSE.md)). Thông báo bên thứ ba: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
