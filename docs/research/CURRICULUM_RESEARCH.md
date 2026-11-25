# Curriculum Research and Source Mapping

Tài liệu này ánh xạ 5 môn học bắt buộc (82 bài) và các chủ đề mở rộng sau v1.0 về đúng chương, mục và tài liệu chính thức đã kiểm chứng trong [SOURCE_REGISTRY.md](SOURCE_REGISTRY.md).

## 1. Course 00: Foundations for AI (`fnd-01` đến `fnd-08`)

| Lesson ID | Chủ đề | Nguồn chính & Chương mục |
| --- | --- | --- |
| `fnd-01` | Python dành cho Machine Learning | `numpy-docs` (Basics), `islp` Ch. 2.3 (Lab: Introduction to Python) |
| `fnd-02` | NumPy | `numpy-docs` (Quickstart, Broadcasting, Linear Algebra), `d2l` Ch. 2.1 |
| `fnd-03` | Pandas và xử lý dữ liệu | `pandas-docs` (10 minutes to pandas, User Guide), `d2l` Ch. 2.2 |
| `fnd-04` | Đại số tuyến tính | `mml` Ch. 2 (Linear Algebra), Ch. 3 (Norms, Inner Products, Cosine Similarity), `d2l` Ch. 2.3 |
| `fnd-05` | Đạo hàm và gradient | `mml` Ch. 5.1-5.5 (Univariate, Partial Derivatives, Gradients, Chain Rule, Jacobian), `d2l` Ch. 2.4 |
| `fnd-06` | Xác suất và thống kê | `mml` Ch. 6.1-6.5 (Probability Space, Bayes Theorem, Expectation, Variance, Gaussian), `d2l` Ch. 2.6 |
| `fnd-07` | Tối ưu hóa | `mml` Ch. 7.1, 7.3 (Gradient Descent, Convex Optimization), `d2l` Ch. 12.1-12.3 |
| `fnd-08` | Trực quan hóa dữ liệu | `matplotlib-docs` (Pyplot, Histograms, Heatmaps), `islp` Ch. 2.3 |

## 2. Course 01: Machine Learning (`ml-01` đến `ml-26` + ISLP Supplementary)

Trục chương trình dựa trên **ISLP (2023)**, bổ sung các thuật toán thiết yếu cho kỹ sư AI (được đánh dấu `supplementary`).

| Lesson ID | Chủ đề | ISLP / Primary Mapping | Ghi chú phạm vi |
| --- | --- | --- | --- |
| `ml-01` | Machine Learning là gì? | `islp` Ch. 1 & Ch. 2.1 | Core |
| `ml-02` | Dataset và preprocessing | `sklearn` Preprocessing & Pipelines; `islp` Ch. 3.3.1 | Core |
| `ml-03` | Linear Regression | `islp` Ch. 3.1-3.2, `mml` Ch. 9.1-9.2, `sklearn`, `mlcb` | Core |
| `ml-04` | Gradient Descent | `mml` Ch. 7.1, `d2l` Ch. 3.1, `mlcb` | Supplementary to ISLP |
| `ml-05` | Polynomial Regression | `islp` Ch. 3.3.2 & Ch. 7.1, Ch. 2.2.2 (Bias-Variance) | Core |
| `ml-06` | Logistic Regression | `islp` Ch. 4.1-4.3, `sklearn` | Core |
| `ml-07` | K-Nearest Neighbors | `islp` Ch. 2.2.3 & Ch. 4.7.6, `sklearn` | Core |
| `ml-08` | Naive Bayes | `islp` Ch. 4.4.4, `sklearn` Naive Bayes | Core |
| `ml-09` | LDA và QDA | `islp` Ch. 4.4.1-4.4.3, `sklearn` | Core |
| `ml-10` | Decision Tree | `islp` Ch. 8.1, `sklearn` Tree | Core |
| `ml-11` | Random Forest và Bagging | `islp` Ch. 8.2.1-8.2.2, `sklearn` Ensemble | Core |
| `ml-12` | AdaBoost | `sklearn` Ensemble (`AdaBoostClassifier`), `islp` Ch. 8.2.3 (boosting context) | Supplementary to ISLP |
| `ml-13` | Gradient Boosting | `islp` Ch. 8.2.3, `sklearn` GradientBoosting | Core (phân biệt rõ pseudo-residual theo loss) |
| `ml-14` | XGBoost, LightGBM và CatBoost | `gbdt-docs`, `islp` Ch. 8.2.3 | Supplementary to ISLP |
| `ml-15` | Support Vector Machine | `islp` Ch. 9.1-9.3, `mml` Ch. 12, `sklearn` | Core |
| `ml-16` | Regularization | `islp` Ch. 6.2 (Ridge & Lasso), `sklearn` | Core |
| `ml-17` | Model evaluation | `islp` Ch. 2.2, Ch. 4.4.3 (ROC), `sklearn` Metrics | Core |
| `ml-18` | Cross-validation và Resampling | `islp` Ch. 5.1-5.2, `sklearn` Model Selection | Core |
| `ml-19` | Hyperparameter tuning | `sklearn` Grid/Random Search, `gbdt-docs` (Optuna) | Supplementary to ISLP |
| `ml-20` | Imbalanced classification | `sklearn` Class Weighting & Metrics, `islp` Ch. 4.4 | Supplementary to ISLP |
| `ml-21` | Feature Engineering và Feature Selection | `islp` Ch. 6.1, `sklearn` Feature Selection & Inspection | Core + Supplementary |
| `ml-22` | K-Means | `islp` Ch. 12.4.1, `sklearn` Clustering | Core |
| `ml-23` | Hierarchical Clustering và DBSCAN | `islp` Ch. 12.4.2, `sklearn` DBSCAN | Core + Supplementary (DBSCAN) |
| `ml-24` | PCA và Dimensionality Reduction | `islp` Ch. 12.2, `mml` Ch. 10, `sklearn` | Core |
| `ml-25` | Anomaly Detection | `sklearn` Outlier Detection (`IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`) | Supplementary to ISLP |
| `ml-26` | End-to-end Machine Learning Project | `islp` Ch. 2-8 & `sklearn` Pipelines | Capstone synthesis |

## 3. Course 02: Deep Learning (`dl-01` đến `dl-20`)

Tham chiếu chính từ **D2L (PyTorch Edition)** và **PyTorch Official Tutorials**:
- `dl-01`..`dl-05`: Chuyển từ ML sang DL, Perceptron, MLP, Activation Functions, Loss Functions (`d2l` Ch. 3-5, `pytorch-docs`).
- `dl-06`..`dl-10`: Forward pass, Backpropagation & Autograd (`mml` Ch. 5.6, `d2l` Ch. 5.3), PyTorch Fundamentals, Training Loop, Optimizers (`d2l` Ch. 12).
- `dl-11`..`dl-15`: Weight Init & Gradient Problems (`d2l` Ch. 5.4), Regularization (`d2l` Ch. 5.6), Normalization (`d2l` Ch. 8.5), CNN (`d2l` Ch. 7), ResNet (`d2l` Ch. 8.6).
- `dl-16`..`dl-20`: RNN (`d2l` Ch. 9), LSTM & GRU (`d2l` Ch. 10), Attention (`d2l` Ch. 11.1-11.3), Transformer (`d2l` Ch. 11.7), End-to-End PyTorch Image Classification Project (`pytorch-docs`).

## 4. Course 03: Computer Vision (`cv-01` đến `cv-16`)

Tham chiếu chính từ **Szeliski (2nd Edition, 2022)**, **CS231n**, **OpenCV** và **Torchvision**:
- `cv-01`..`cv-07` (Classical CV): Image Representation (`szeliski` Ch. 2), Color & Geometric Transforms (`szeliski` Ch. 2-3, `opencv-docs`), Filtering (`szeliski` Ch. 3.2), Edge Detection (`szeliski` Ch. 7.2), Thresholding & Morphology (`szeliski` Ch. 3.3, `opencv-docs`), Features & Matching (`szeliski` Ch. 7.1), Geometry & Homography (`szeliski` Ch. 2.1, Ch. 8.1).
- `cv-08`..`cv-16` (Deep CV): Image Classification (`cs231n`), CNN Architectures (`szeliski` Ch. 5.4, `d2l` Ch. 8), Transfer Learning (`cs231n`, `pytorch-docs`), Data Augmentation (`szeliski` Ch. 5), Object Detection Fundamentals & Architectures (`szeliski` Ch. 6.3, `cs231n`), Segmentation (`szeliski` Ch. 6.4), Vision Transformer (`szeliski` Ch. 5, `d2l` Ch. 11.8), End-to-End CV Project.

## 5. Course 04: Natural Language Processing (`nlp-01` đến `nlp-12`)

Tham chiếu chính từ **Jurafsky & Martin SLP3 (Jan 2025 / Aug 19, 2026 Web Draft)** và **Hugging Face NLP Course**:
- `nlp-01`..`nlp-04`: Text Preprocessing & Vietnamese Unicode/Word Segmentation (`slp3` Ch. 2), BoW & TF-IDF (`slp3` Ch. 5/6, `sklearn`), Traditional Text Classification (`slp3` Ch. 4 & Appendix), N-gram LMs & Perplexity (`slp3` Ch. 3).
- `nlp-05`..`nlp-08`: Word Embeddings & Word2Vec (`slp3` Ch. 5), Sequence Labeling & BIO (`slp3` Part III Ch. 18), Seq2Seq (`slp3` Ch. 13-14, `d2l` Ch. 10.7), Attention for NLP (`slp3` Ch. 7 & 13, `d2l` Ch. 11.4).
- `nlp-09`..`nlp-12`: Modern Subword Tokenization BPE/WordPiece (`slp3` Ch. 2, `hf-nlp` Ch. 6), Transformer LMs (`slp3` Ch. 7 & 9, `hf-nlp` Ch. 1), Fine-tuning & Semantic Retrieval (`slp3` Ch. 8 & 11, `hf-nlp` Ch. 3), End-to-End Vietnamese NLP Project.
