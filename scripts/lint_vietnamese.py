#!/usr/bin/env python3
"""Vietnamese prose and UI string linter for LearnAIWithTung."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_DASHES = ("\u2014", "\u2013")
CLICHES = [
    "trong bối cảnh trí tuệ nhân tạo đang phát triển mạnh mẽ",
    "thế giới kỳ diệu",
    "cuộc cách mạng",
    "kỷ nguyên số",
    "chìa khóa mở ra",
    "đóng vai trò vô cùng quan trọng",
    "có thể nói rằng",
    "không thể phủ nhận rằng",
    "nhìn chung, qua bài viết này",
    "hãy tưởng tượng bạn đang bước vào",
    "bước tiến vượt bậc",
    "vô cùng mạnh mẽ",
]

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)

CHAINED_PARENS_RE = re.compile(
    r"\([^()\n]{2,40}\)\s+[^()\n]{1,40}\([^()\n]{2,40}\)\s+[^()\n]{1,40}\([^()\n]{2,40}\)"
)

PROSE_ELLIPSIS_RE = re.compile(r"[A-Za-zÀ-ỹ][^.!?]*\.\.\.(?:\s|$)")

# Proper nouns / acronyms permitted to remain capitalized in Vietnamese headings
ALLOWED_CAPS_WORDS = {
    "AI", "ML", "DL", "CV", "NLP", "Python", "NumPy", "Pandas", "Matplotlib",
    "SciPy", "Scikit-learn", "PyTorch", "Torchvision", "OpenCV", "XGBoost",
    "LightGBM", "CatBoost", "Optuna", "Google", "Colab", "Jupyter", "GitHub",
    "Linear", "Regression", "Polynomial", "Logistic", "Gradient", "Descent",
    "Batch", "Stochastic", "Mini-batch", "Naive", "Bayes", "Gaussian",
    "Multinomial", "Bernoulli", "Laplace", "Decision", "Tree", "Random",
    "Forest", "Bagging", "AdaBoost", "Boosting", "Support", "Vector", "Machine",
    "SVM", "LDA", "QDA", "KNN", "K-Nearest", "Neighbors", "PCA", "SVD", "t-SNE",
    "UMAP", "DBSCAN", "K-Means", "ROC", "AUC", "PR", "F1", "MSE", "RMSE", "MAE",
    "SMOTE", "Perceptron", "Multilayer", "MLP", "ReLU", "Leaky", "GELU",
    "Softmax", "Sigmoid", "Tanh", "Cross-Entropy", "Backpropagation", "Autograd",
    "Adam", "AdamW", "SGD", "Momentum", "RMSProp", "Xavier", "He", "Dropout",
    "Normalization", "Layer", "CNN", "ResNet", "Residual", "Networks", "RNN",
    "LSTM", "GRU", "BPTT", "Attention", "Transformer", "Self-Attention",
    "Multi-Head", "RGB", "BGR", "HSV", "Sobel", "Laplacian", "Canny", "Otsu",
    "Harris", "SIFT", "ORB", "Homography", "LeNet", "AlexNet", "VGG", "Transfer",
    "Learning", "Data", "Augmentation", "Mixup", "CutMix", "IoU", "NMS", "AP",
    "mAP", "R-CNN", "Faster", "SSD", "YOLO", "DETR", "U-Net", "Dice", "Vision",
    "ViT", "Unicode", "NFC", "NFD", "Bag", "Words", "TF-IDF", "N-gram",
    "Word2Vec", "CBOW", "Skip-gram", "POS", "NER", "BIO", "Sequence",
    "Seq2Seq", "BPE", "WordPiece", "BERT", "GPT", "L1", "L2", "Elastic", "Net",
    "Ridge", "Lasso", "End-to-end", "ISLP", "MML", "D2L", "SLP3", "Szeliski",
    "CS231n", "IndexedDB", "JSON", "CLI", "API", "CPU", "GPU", "HTTP", "URL",
    "LearnAIWithTung", "Machine", "Deep", "Computer", "Natural", "Language",
    "Processing", "Foundations", "Cross-validation", "Resampling",
    "Feature", "Engineering", "Selection", "Anomaly", "Detection",
    "Hyperparameter", "Tuning", "Imbalanced", "Classification", "Evaluation",
    "Regularization", "Clustering", "Hierarchical", "Series", "DataFrame",
    "ndarray", "Broadcasting", "Vectorization", "Jacobian", "Bayes",
    "Perplexity", "Fine-tuning", "PEFT", "LoRA", "Kaggle", "Local", "Outlier",
    "Factor", "Isolation", "One-Class", "One-Hot", "Target", "Encoding",
    "Permutation", "Importance", "Out-of-fold", "Stratified", "K-fold",
    "Group", "Time-series", "Bootstrap", "Grid", "Search", "Bayesian",
    "Optimization", "Early", "Stopping", "Precision-Recall", "Confusion",
    "Matrix", "Accuracy", "Precision", "Recall", "Silhouette", "Elbow",
    "Dendrogram", "Expected", "Value", "Variance", "Covariance", "Normal",
    "Distribution", "Interactive", "Playground", "Level", "From", "Scratch",
    "Practical", "Code", "Notebook", "Exercises", "Quiz", "Glossary",
    "Source", "Sources", "References", "Dataset", "Preprocessing", "Pipeline",
    "Data", "Leakage", "Course", "Foundations", "Part", "I", "II", "III",
    "UTF-8", "CSV", "SVG", "HTML", "Markdown", "KaTeX", "Vite", "React",
    "TypeScript", "MIT", "CC", "BY", "SA", "v1.0", "MIT", "Hugging", "Face",
    "Học", "Tùng", "Việt", "Nam", "Anh",
    "FastAPI", "Streamlit", "Gradio", "Docker", "MLflow", "FAISS", "RAG", "LLM",
    "Pydantic", "Polars", "Statsmodels", "Seaborn", "SHAP", "ARIMA", "SARIMA",
    "GARCH", "HMM", "ETS", "HDBSCAN", "GMM", "OOF", "OCR", "Parquet", "Prompt",
    "Tool", "Agent", "Agents", "Guardrails", "Hallucination", "Reranking", "Chunking",
    "Ablation", "Backtesting", "Walk-forward", "Extra", "Trees", "Histogram",
    "Stacking", "Blending", "Calibration", "Drift", "Serialization", "Inference",
    "Structured", "Output", "Workflow", "Practice", "Coding", "Debug", "Debugging",
    "Paper", "Baseline", "Limitations", "Checklist", "Starter", "Solution", "MLOps",
    "FinML", "GenAI", "Joblib", "Transformers", "Sentence", "Imbalanced-learn",
    "PyArrow", "Transfer", "Augmentation", "Detection", "Segmentation", "Instance",
    "Backbone", "ResNet", "MobileNet", "EfficientNet", "Pretrained", "Submission",
    "Experiment", "Tracking", "Monitoring", "Deployment", "Reproducibility",
    "Study", "Case", "Venv", "SQLite", "Residual", "Residuals", "Volatility",
    "Lag", "Rolling", "Semantic", "Sentiment", "Tokenization", "Vector",
    "Embedding", "Embeddings", "Retrieval", "Metric", "Metrics", "Threshold",
    "Leakage", "Overfitting", "Underfitting", "Bias", "Variance", "Loss",
    "Optimizer", "Epoch", "Tensor", "Tensors", "Cross-Validation", "Target-Encoding",
    "TestClient", "LightGBM", "XGBoost", "CatBoost", "SciPy", "Optuna", "PEFT",
    "Injection", "Evaluation", "Selection", "Calling", "Workflows", "Abstract",
    "Method", "BPE", "WordPiece", "BERT", "PhoBERT", "OpenAI", "PyTorch",
}

VIETNAMESE_LOWER_WORDS = {
    "của", "và", "là", "trong", "cho", "với", "từ", "đến", "về", "khi", "nào",
    "tại", "sao", "như", "thế", "một", "các", "những", "bằng", "trên", "dưới",
    "giữa", "theo", "hay", "hoặc", "không", "nên", "cần", "thường", "gặp",
    "cốt", "lõi", "tưởng", "toán", "học", "thực", "nghiệm", "bài", "tập",
    "tóm", "tắt", "liệu", "tham", "khảo", "lỗi", "hiểu", "đọc", "viết",
    "tính", "sử", "dụng", "dùng", "hình", "minh", "họa", "công", "thức",
    "mục", "tiêu", "kiến", "biết", "cách", "hoạt", "động", "bước", "kết",
    "quả", "giải", "thích", "mạng", "hàm", "mất", "mát", "tối", "ưu", "hóa",
    "dữ", "phân", "loại", "cụm", "hồi", "quy", "tuyến", "độ", "chính", "xác",
    "trực", "quan", "nhận", "diện", "biên", "cạnh", "ảnh", "ngôn", "ngữ",
    "từ", "vựng", "chú", "ý", "lớp", "ẩn", "trọng", "số", "thiên", "lệch",
    "phương", "sai", "đánh", "giá", "mô", "huấn", "luyện", "suy", "luận",
    "kiểm", "tra", "trình", "bày", "tiền", "xử", "lý", "tạo", "mẫu", "đặc",
    "trưng", "bảng", "chọn", "ngưỡng", "nhiều", "biến", "đơn", "giản", "nâng",
    "cao", "mở", "rộng", "hệ", "số", "chặn", "ma", "trận", "đạo", "xác",
    "suất", "thống", "kê", "chuỗi", "văn", "bản", "tiếng", "rò", "rỉ", "quá",
    "khớp", "chưa", "cây", "quyết", "định", "ngẫu", "nhiên", "bộ", "tách",
    "biệt", "lệ", "thuộc", "vào", "qua", "với", "tổng", "quan", "cơ", "bản",
    "hiện", "đại", "truyền", "thống", "tìm", "kiếm", "ngữ", "nghĩa", "giảm",
    "chiều", "phát", "hiện", "bất", "cân", "bằng", "hoàn", "chỉnh", "dự", "án",
    "gian", "lận", "tay", "vài", "cặp", "thư", "viện", "gốc", "tích", "chập",
    "lan", "xuôi", "ngược", "khởi", "điều", "chuẩn", "lọc", "hình", "thái",
    "khớp", "đối", "vùng", "cùng",
}


def strip_code_and_math(md_text: str) -> list[tuple[int, str]]:
    """Return (line_number, line_text) outside fenced code blocks and display math."""
    lines = md_text.splitlines()
    out: list[tuple[int, str]] = []
    in_code = False
    in_math = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped == "$$":
            in_math = not in_math
            continue
        if in_math:
            continue
        # Remove inline code and inline math before prose checks
        cleaned = re.sub(r"`[^`]+`", "", line)
        cleaned = re.sub(r"\$[^$]+\$", "", cleaned)
        out.append((idx, cleaned))
    return out


def is_title_case_vietnamese_heading(heading_text: str) -> bool:
    """Detect unnatural Title Case Vietnamese headings (capitalizing common Vietnamese words)."""
    words = re.findall(r"[A-Za-zÀ-ỹ0-9-]+", heading_text)
    if len(words) < 3:
        return False
    cap_vi_words = 0
    for i, w in enumerate(words):
        if i == 0:
            continue
        if w in ALLOWED_CAPS_WORDS or w.isupper():
            continue
        if w[0].isupper() and w.lower() in VIETNAMESE_LOWER_WORDS:
            cap_vi_words += 1
    return cap_vi_words >= 2


def lint_text_lines(path: Path, lines: list[tuple[int, str]], check_headings: bool = False) -> list[str]:
    errors: list[str] = []
    for ln, text in lines:
        for ch in FORBIDDEN_DASHES:
            if ch in text:
                codepoint = f"U+{ord(ch):04X}"
                errors.append(f"{path.relative_to(ROOT)}:{ln}: Forbidden dash ({codepoint}) found")
        if EMOJI_RE.search(text):
            errors.append(f"{path.relative_to(ROOT)}:{ln}: Emoji found in educational content")
        lowered = text.lower()
        for phrase in CLICHES:
            if phrase in lowered:
                errors.append(f"{path.relative_to(ROOT)}:{ln}: Cliché phrase '{phrase}'")
        if CHAINED_PARENS_RE.search(text):
            errors.append(f"{path.relative_to(ROOT)}:{ln}: Excessive chained parentheses")
        if PROSE_ELLIPSIS_RE.search(text):
            errors.append(f"{path.relative_to(ROOT)}:{ln}: Trailing ellipsis '...' in prose")
        if check_headings and text.lstrip().startswith("#"):
            h_text = re.sub(r"^#+\s*", "", text.lstrip())
            if is_title_case_vietnamese_heading(h_text):
                errors.append(f"{path.relative_to(ROOT)}:{ln}: Title-cased Vietnamese heading '{h_text}'")
    return errors


def extract_json_strings(obj: object, prefix: str = "") -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {
                "starterCode", "code", "sampleInput", "sampleOutput", "latex",
                "formula", "solution", "minimalCode", "buggyCode", "fixedCode",
                "snippet", "errorMessage",
            }:
                continue
            items.extend(extract_json_strings(v, f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            items.extend(extract_json_strings(v, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        cleaned = re.sub(r"`[^`]+`", "", obj)
        cleaned = re.sub(r"\$[^$]+\$", "", cleaned)
        items.append((1, cleaned))
    return items


def check_file(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8")
    if suffix == ".md":
        # Strip frontmatter
        lines = raw.splitlines()
        start_idx = 0
        if lines and lines[0].strip() == "---":
            for i in range(1, len(lines)):
                if lines[i].strip() == "---":
                    start_idx = i + 1
                    break
        body = "\n".join(lines[start_idx:])
        return lint_text_lines(path, strip_code_and_math(body), check_headings=True)
    if suffix == ".json":
        data = json.loads(raw)
        return lint_text_lines(path, extract_json_strings(data), check_headings=False)
    if suffix in {".ts", ".tsx"}:
        # Check string literals for forbidden dashes / emojis
        errors: list[str] = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            for ch in FORBIDDEN_DASHES:
                if ch in line:
                    errors.append(f"{path.relative_to(ROOT)}:{idx}: Forbidden dash U+{ord(ch):04X}")
            if EMOJI_RE.search(line):
                errors.append(f"{path.relative_to(ROOT)}:{idx}: Emoji found in UI source")
        return errors
    return []


def gather_default_files() -> list[Path]:
    files: list[Path] = []
    for folder in ["content", "exercises", "docs"]:
        base = ROOT / folder
        if base.exists():
            files.extend(sorted(base.rglob("*.md")))
            files.extend(sorted(base.rglob("*.json")))
    for root_md in ["README.md", "CONTENT_LICENSE.md", "ATTRIBUTION.md", "FINAL_RELEASE_REPORT.md"]:
        p = ROOT / root_md
        if p.exists():
            files.append(p)
    src_dir = ROOT / "src"
    if src_dir.exists():
        for ext in ("*.ts", "*.tsx"):
            for p in sorted(src_dir.rglob(ext)):
                if "generated" not in p.parts:
                    files.append(p)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Lint Vietnamese prose and UI strings.")
    parser.add_argument("paths", nargs="*", help="Optional files or directories to lint.")
    args = parser.parse_args()

    targets: list[Path] = []
    if args.paths:
        for raw_p in args.paths:
            p = Path(raw_p)
            if not p.is_absolute():
                p = (ROOT / p).resolve()
            if p.is_dir():
                targets.extend(sorted(p.rglob("*.md")))
                targets.extend(sorted(p.rglob("*.json")))
            elif p.exists():
                targets.append(p)
    else:
        targets = gather_default_files()

    all_errors: list[str] = []
    for f in targets:
        all_errors.extend(check_file(f))

    if all_errors:
        for err in all_errors:
            print(err)
        print(f"FAIL: {len(all_errors)} Vietnamese prose/UI violations found across {len(targets)} files.")
        return 1

    print(f"PASS: 0 violations across {len(targets)} checked files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
