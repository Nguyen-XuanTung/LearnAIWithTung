# Dataset Registry

Toàn bộ ví dụ Python, Jupyter notebook và bài tập trong **LearnAIWithTung** ưu tiên dữ liệu hợp pháp, gọn nhẹ, chạy ngay trên CPU mà không yêu cầu tải hàng gigabyte hay nhập API key.

| Dataset ID | Name | Source | License | Download Size | Expected Format | Usage Restrictions | Fallback Dataset | Cache Location |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `synthetic-numpy` | Synthetic Data (NumPy / scikit-learn generators) | Generated locally via `np.random.default_rng` and `sklearn.datasets.make_*` | Project MIT License | 0 bytes (generated in memory) | NumPy arrays / pandas DataFrame | None; fully reproducible with explicit seed | Built-in | In-memory |
| `sklearn-iris` | Iris Plants Dataset | `sklearn.datasets.load_iris` | BSD-3-Clause (UCI origin, bundled in scikit-learn) | Bundled (< 10 KB) | `(150, 4)` float64 + 3 classes | Educational & benchmark use | `make_classification` | Bundled with scikit-learn |
| `sklearn-wine` | Wine Recognition Dataset | `sklearn.datasets.load_wine` | BSD-3-Clause (UCI origin, bundled in scikit-learn) | Bundled (< 20 KB) | `(178, 13)` float64 + 3 classes | Educational & benchmark use | `make_classification` | Bundled with scikit-learn |
| `sklearn-breast-cancer` | Breast Cancer Wisconsin Diagnostic | `sklearn.datasets.load_breast_cancer` | BSD-3-Clause, UCI origin bundled in scikit-learn | Bundled under 120 KB | Array `569 x 30` float64 + binary target | Educational & benchmark use; medical domain note included | `make_classification` | Bundled with scikit-learn |
| `sklearn-digits` | Optical Recognition of Handwritten Digits | `sklearn.datasets.load_digits` | BSD-3-Clause (UCI origin, bundled in scikit-learn) | Bundled (~ 180 KB) | `(1797, 64)` or `(1797, 8, 8)` + 10 classes | Educational image classification on CPU | Synthetic geometric sprites | Bundled with scikit-learn |
| `synthetic-fraud` | Synthetic Imbalanced Card Transactions | Generated deterministically in `ml-26` | Project MIT License | 0 bytes (generated in memory) | Tabular numerical + categorical features, ~1.5% positive fraud rate | Explicitly synthetic; not real banking records | `make_classification(weights=[0.985, 0.015])` | In-memory |
| `synthetic-cv-shapes` | Synthetic Geometric & Textured Images | Generated deterministically via NumPy/OpenCV | Project MIT License | 0 bytes (generated in memory) | `(H, W, 3)` `uint8` / PyTorch `(N, C, H, W)` | None; optional Colab flag for Fashion-MNIST/CIFAR-10 | `load_digits` | In-memory |
| `synthetic-vi-nlp` | Curated Vietnamese Educational Sentences | Authored originally for `nlp-01`..`nlp-12` | CC BY 4.0 / MIT | < 50 KB | UTF-8 NFC strings + topic/sentiment/BIO tags | Educational NLP demonstrations; small scale noted | Inline Python lists | In-memory |
