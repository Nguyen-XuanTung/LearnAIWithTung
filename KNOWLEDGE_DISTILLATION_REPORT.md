# Báo cáo Knowledge Distillation: LearnAIWithTung (82 bài học)

> **Mục tiêu đợt cải cách:** Giảm quá tải nhận thức khi tự học bằng cách cô đọng toàn bộ 82 bài học thuộc 5 môn thành cấu trúc 3 tầng (**Hiểu nhanh**, **Nắm vững**, **Đào sâu** mặc định thu gọn), đồng thời giữ nguyên toàn vẹn chuỗi kiến thức tiên quyết, tính chính xác toán học, 82 ví dụ Python và 82 Jupyter Notebook đã kiểm chứng.

---

## 1. Tổng hợp số liệu trước và sau cô đọng (so với commit `f51c180`)

| Chỉ số đo lường | Trước (`f51c180`) | Sau Knowledge Distillation | Thay đổi |
| --- | --- | --- | --- |
| Tổng số bài học | 82 bài (5 môn) | 82 bài (5 môn, 100% có 3 tầng) | Không thay đổi phạm vi |
| Từ văn xuôi hiển thị mặc định (`Hiểu nhanh` + `Nắm vững`) | 299,264 từ (TB 3,650 từ/bài) | 130,582 từ (TB 1,592 từ/bài; dải 46.2% .. 61.1%) | **-56.4%** |
| Phân bổ 3 tầng mới (toàn bộ 82 bài) | 1 khối tuyến tính dài | `Hiểu nhanh`: 24,353 / `Nắm vững`: 106,229 / `Đào sâu`: 31,464 | Tổng cả 3 tầng: 162,046 từ |
| Biểu thức KaTeX trong bài giảng (mặt đọc mặc định) | 11,381 lượt (`738` disp + `10,643` inl) | **4,298** lượt (`246` disp + `4,052` inl); tầng `Đào sâu` giữ thêm **1,281** lượt | **-62.2%** mật độ toán mặc định |
| Tổng thời lượng học ước tính (`estimatedMinutes`) | 2,350 phút (~39.2 giờ) | 1,076 phút (~17.9 giờ cho mặt đọc cốt lõi) | **-54.2%** |
| Giải thích đáp án `327` câu quiz | Trung bình **60.1** từ/câu (`282/327` câu > 45 từ) | Trung bình **32.0** từ/câu (tối đa **39** từ) | Cô đọng, chỉ thẳng nguyên nhân |
| Ví dụ Python & Jupyter Notebook | 82 `.py` + 82 `.ipynb` | 82 `.py` + 82 `.ipynb` giữ nguyên, chạy lại PASS 82/82 | 0 thay đổi phá vỡ code |

### Tổng hợp theo từng môn học

| Môn học | Số bài | Trước (`f51c180`) | `Hiểu nhanh` | `Nắm vững` | Mặc định (`1+2`) | Giảm mặc định | `Đào sâu` | Thời lượng (cũ -> mới) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `foundations` (Môn 0) | 8 | 21,975 | 2,140 | 7,750 | 9,890 | **-55.0%** | 2,603 | 210 -> 93 phút |
| `machine-learning` (Môn 1) | 26 | 96,390 | 7,748 | 34,670 | 42,418 | **-56.0%** | 9,220 | 725 -> 347 phút |
| `deep-learning` (Môn 2) | 20 | 70,619 | 5,905 | 24,969 | 30,874 | **-56.3%** | 8,537 | 600 -> 266 phút |
| `computer-vision` (Môn 3) | 16 | 63,856 | 4,958 | 22,765 | 27,723 | **-56.6%** | 6,326 | 455 -> 212 phút |
| `natural-language-processing` (Môn 4) | 12 | 46,424 | 3,602 | 16,075 | 19,677 | **-57.6%** | 4,778 | 360 -> 158 phút |

---

## 2. Cải tiến trình đọc bài học, code mẫu và 25 Playground

- **Bộ chuyển đổi 3 chế độ đọc trong `LessonReaderPage.tsx`**: Thanh `role="tablist"` cho phép chuyển giữa `Hiểu nhanh` (mục tiêu 3 đến 5 phút), `Nắm vững` (mặc định khi mở bài, gồm tầng 1 + tầng 2) và `Đào sâu` (hiển thị cả phần chứng minh, suy diễn nâng cao và tài liệu tham khảo). Khi điều hướng sang bài mới, trạng thái tự động đặt lại về `Nắm vững` với phần `Đào sâu` thu gọn (`aria-expanded="false"`).
- **Mount DOM lười cho tầng `Đào sâu` và cập nhật mục lục động**: Nội dung Markdown/KaTeX của tầng `Đào sâu` chỉ được render vào DOM khi người học chủ động mở phần thu gọn hoặc chọn tab `Đào sâu`. Mục lục `Trong bài này` (`<aside>`) và scroll-spy chỉ liệt kê các tiêu đề đang hiển thị ở chế độ hiện tại.
- **Tối ưu hiệu năng render `MarkdownView.tsx`**: Bọc `MarkdownView` và `RichText` bằng `React.memo` kèm hằng số `REMARK_PLUGINS`, `REHYPE_PLUGINS` và bản đồ `components` ở cấp module để các lần cập nhật trạng thái từ IndexedDB không parse lại toàn bộ KaTeX trên màn hình.
- **Mặc định snippet cốt lõi trong `CodeExamplePanel.tsx`**: Khi tải dữ liệu `example`, panel mặc định chọn tab snippet đầu tiên (thay vì hiển thị toàn bộ file `.py` dài), đặt ngưỡng xem trước `24` dòng và tự động reset tab khi đổi bài học.
- **Hướng dẫn quan sát cho toàn bộ 25 Interactive Playgrounds trong `PlaygroundHost.tsx`**: Bổ sung hộp `Cần quan sát gì?` phía trên tất cả 25 playground (`PLAYGROUND_GUIDES`), chỉ rõ cần kéo thanh trượt nào và hiện tượng toán học nào sẽ thay đổi trên đồ thị.
- **Tạo trường dữ liệu có cấu trúc trong `scripts/validate_content.py` và `scripts/validate_math.mjs`**: Tách `tiers` (`quick`, `core`, `deep`), `tierHeadings`, `readingStats` vào `src/generated/lessons/<id>.json` mà vẫn giữ chỉ mục tìm kiếm đầy đủ cả 3 tầng; `validate_math.mjs` phân biệt rõ số biểu thức mặt đọc mặc định (`4,298`) với tầng `Đào sâu` (`1,281`).

---

## 3. Bảng chi tiết toàn bộ 82 bài học (Trước vs Sau)

### Môn 0: Nền tảng cho AI (`fnd-01` .. `fnd-08`)

- **Trọng tâm tầng `Hiểu nhanh` và `Nắm vững`**: Đủ để bước vào Machine Learning: cấu trúc dữ liệu `fit/predict`, NumPy vectorized broadcasting, Pandas chống rò rỉ dữ liệu, chuẩn/tích vô hướng/eigen, quy tắc dây chuyền/Jacobian, Bayes/phân phối, Gradient Descent và trực quan hóa.
- **Nội dung chuyển xuống tầng `Đào sâu`**: Bẫy tham chiếu bộ nhớ Python, bước đệm cache/stride trong NumPy, chi tiết xử lý timezone/hiệu năng Pandas, khai triển trị riêng/SVD, Hessian/điều kiện Lipschitz, suy diễn phân phối liên hợp và chi tiết hội tụ tối ưu.

| ID | Tên bài học | Từ cũ | `Hiểu nhanh` | `Nắm vững` | Mặc định (`1+2`) | Giảm | `Đào sâu` | Toán (cũ -> mặc định / sâu) | Phút (cũ -> mới) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fnd-01` | Python dành cho Machine Learning | 1,359 | 225 | 506 | 731 | -46.2% | 320 | 20 -> 5 / 0 | 20 -> 8 |
| `fnd-02` | NumPy và tính toán vector hóa | 2,359 | 234 | 867 | 1,101 | -53.3% | 310 | 61 -> 12 / 0 | 25 -> 10 |
| `fnd-03` | Pandas và xử lý dữ liệu bảng | 2,787 | 252 | 934 | 1,186 | -57.4% | 312 | 63 -> 7 / 0 | 25 -> 12 |
| `fnd-04` | Đại số tuyến tính | 3,199 | 291 | 1,076 | 1,367 | -57.3% | 358 | 163 -> 29 / 7 | 30 -> 13 |
| `fnd-05` | Đạo hàm và gradient | 3,054 | 312 | 1,103 | 1,415 | -53.7% | 311 | 163 -> 33 / 15 | 30 -> 13 |
| `fnd-06` | Xác suất và thống kê | 2,985 | 271 | 1,097 | 1,368 | -54.2% | 280 | 126 -> 26 / 19 | 30 -> 13 |
| `fnd-07` | Tối ưu hóa cơ bản | 3,015 | 268 | 1,074 | 1,342 | -55.5% | 387 | 162 -> 43 / 16 | 25 -> 12 |
| `fnd-08` | Trực quan hóa dữ liệu | 3,217 | 287 | 1,093 | 1,380 | -57.1% | 325 | 106 -> 26 / 2 | 25 -> 12 |

### Môn 1: Machine Learning (`ml-01` .. `ml-26`)

- **Trọng tâm tầng `Hiểu nhanh` và `Nắm vững`**: Tách rạch ròi bài toán và trực giác trước công thức: anti-leakage Pipeline, OLS và SVD (`lstsq`), các biến thể Gradient Descent, đa thức & Bias-Variance, Logistic Regression, KNN, Naive Bayes, LDA/QDA, Decision Tree, Bagging/RF, AdaBoost, Gradient Boosting, XGBoost/LightGBM/CatBoost, SVM & Kernel, L1/L2/Elastic Net, Precision/Recall/PR-AUC/ngưỡng, Cross-Validation, Tuning, Imbalanced Data, Feature Engineering, K-Means/Hierarchical/DBSCAN, PCA, Anomaly Detection, Recommender Systems và Capstone `ml-26`.
- **Nội dung chuyển xuống tầng `Đào sâu`**: Chứng minh giải tích cực tiểu OLS/Ridge/Lasso, khai triển KKT & bài toán đối ngẫu SVM, phân rã phương sai `rho*sigma^2 + (1-rho)*sigma^2/B`, suy diễn cập nhật Newton-Raphson bậc 2 trong XGBoost/GBDT, định lý Mercer, tính toán ma trận hiệp phương sai/SVD trong PCA và chứng minh hội tụ EM/K-Means.

| ID | Tên bài học | Từ cũ | `Hiểu nhanh` | `Nắm vững` | Mặc định (`1+2`) | Giảm | `Đào sâu` | Toán (cũ -> mặc định / sâu) | Phút (cũ -> mới) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ml-01` | Machine Learning là gì? | 2,815 | 266 | 1,110 | 1,376 | -51.1% | 311 | 113 -> 28 / 13 | 20 -> 10 |
| `ml-02` | Dataset và tiền xử lý dữ liệu | 3,234 | 320 | 1,168 | 1,488 | -54.0% | 343 | 94 -> 20 / 11 | 25 -> 12 |
| `ml-03` | Hồi quy tuyến tính | 3,563 | 291 | 1,305 | 1,596 | -55.2% | 388 | 159 -> 45 / 25 | 30 -> 14 |
| `ml-04` | Gradient Descent và các biến thể | 3,332 | 345 | 1,250 | 1,595 | -52.1% | 414 | 202 -> 17 / 19 | 25 -> 12 |
| `ml-05` | Hồi quy đa thức và Bias-Variance | 3,224 | 318 | 1,144 | 1,462 | -54.7% | 313 | 174 -> 44 / 22 | 25 -> 12 |
| `ml-06` | Hồi quy Logistic | 3,535 | 321 | 1,294 | 1,615 | -54.3% | 327 | 149 -> 43 / 16 | 30 -> 14 |
| `ml-07` | K-Nearest Neighbors | 3,397 | 331 | 1,232 | 1,563 | -54.0% | 363 | 207 -> 35 / 12 | 25 -> 12 |
| `ml-08` | Naive Bayes | 3,658 | 315 | 1,232 | 1,547 | -57.7% | 345 | 194 -> 40 / 15 | 25 -> 12 |
| `ml-09` | Phân tích biệt thức LDA và QDA | 4,350 | 340 | 1,505 | 1,845 | -57.6% | 349 | 214 -> 64 / 23 | 30 -> 16 |
| `ml-10` | Cây quyết định (Decision Tree) | 3,616 | 313 | 1,221 | 1,534 | -57.6% | 329 | 235 -> 38 / 17 | 30 -> 14 |
| `ml-11` | Random Forest và Bagging | 3,944 | 278 | 1,382 | 1,660 | -57.9% | 357 | 303 -> 34 / 18 | 25 -> 12 |
| `ml-12` | AdaBoost | 3,366 | 322 | 1,161 | 1,483 | -55.9% | 302 | 228 -> 53 / 22 | 25 -> 12 |
| `ml-13` | Gradient Boosting | 3,491 | 277 | 1,414 | 1,691 | -51.6% | 305 | 215 -> 75 / 18 | 30 -> 14 |
| `ml-14` | XGBoost, LightGBM và CatBoost | 4,109 | 310 | 1,509 | 1,819 | -55.7% | 410 | 173 -> 60 / 9 | 30 -> 14 |
| `ml-15` | Support Vector Machine | 4,064 | 295 | 1,528 | 1,823 | -55.1% | 444 | 169 -> 88 / 22 | 35 -> 15 |
| `ml-16` | Điều chuẩn L1, L2 và Elastic Net | 3,993 | 291 | 1,477 | 1,768 | -55.7% | 318 | 201 -> 91 / 16 | 25 -> 13 |
| `ml-17` | Đánh giá mô hình và chọn ngưỡng | 4,133 | 276 | 1,475 | 1,751 | -57.6% | 343 | 190 -> 78 / 11 | 30 -> 15 |
| `ml-18` | Cross-validation và Resampling | 3,964 | 280 | 1,479 | 1,759 | -55.6% | 342 | 202 -> 82 / 28 | 25 -> 13 |
| `ml-19` | Tìm kiếm siêu tham số | 3,396 | 256 | 1,171 | 1,427 | -58.0% | 357 | 150 -> 49 / 18 | 25 -> 12 |
| `ml-20` | Phân loại dữ liệu mất cân bằng | 3,615 | 264 | 1,260 | 1,524 | -57.8% | 384 | 187 -> 63 / 6 | 30 -> 14 |
| `ml-21` | Feature Engineering và Feature Selection | 4,238 | 305 | 1,499 | 1,804 | -57.4% | 390 | 182 -> 84 / 12 | 30 -> 14 |
| `ml-22` | Phân cụm K-Means | 3,404 | 271 | 1,205 | 1,476 | -56.6% | 349 | 179 -> 54 / 13 | 25 -> 12 |
| `ml-23` | Phân cụm phân cấp và DBSCAN | 3,890 | 269 | 1,412 | 1,681 | -56.8% | 343 | 172 -> 75 / 12 | 25 -> 13 |
| `ml-24` | PCA và giảm chiều dữ liệu | 4,384 | 315 | 1,529 | 1,844 | -57.9% | 399 | 173 -> 69 / 16 | 30 -> 15 |
| `ml-25` | Phát hiện bất thường | 3,876 | 303 | 1,358 | 1,661 | -57.1% | 273 | 178 -> 59 / 5 | 25 -> 13 |
| `ml-26` | Dự án Machine Learning hoàn chỉnh: Phát hiện gian lận | 3,799 | 276 | 1,350 | 1,626 | -57.2% | 422 | 115 -> 40 / 2 | 45 -> 18 |

### Môn 2: Deep Learning (`dl-01` .. `dl-20`)

- **Trọng tâm tầng `Hiểu nhanh` và `Nắm vững`**: Đi từ Perceptron/XOR tới MLP, Lan truyền ngược bằng tay (`backward`), Autograd & PyTorch `nn.Module`, hàm mất mát & kích hoạt, khởi tạo Xavier/He & BatchNorm/LayerNorm, Optimizer (`SGD`, `Momentum`, `AdamW`), chính quy hóa (`Dropout`, `Weight Decay`), Training Loop thực chiến, CNN (`Conv2d`, `Pooling`, `ReLU`), ResNet (`Skip Connection`), RNN/BPTT, LSTM/GRU, Attention (`Scaled Dot-Product`), Transformer và Capstone `dl-20`.
- **Nội dung chuyển xuống tầng `Đào sâu`**: Định lý xấp xỉ vạn năng, suy diễn Jacobian vector cho Cross-Entropy + Softmax, chứng minh duy trì phương sai qua `L` tầng với Xavier/Kaiming, biến thể gradient clipping/bùng nổ-triệt tiêu trong BPTT, phép biến đổi độ phức tạp `O(n^2 d)` của Self-Attention và biến thể FlashAttention/Pre-LN vs Post-LN.

| ID | Tên bài học | Từ cũ | `Hiểu nhanh` | `Nắm vững` | Mặc định (`1+2`) | Giảm | `Đào sâu` | Toán (cũ -> mặc định / sâu) | Phút (cũ -> mới) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dl-01` | Từ Machine Learning đến Deep Learning | 3,540 | 286 | 1,339 | 1,625 | -54.1% | 416 | 131 -> 68 / 19 | 20 -> 13 |
| `dl-02` | Perceptron và neuron nhân tạo | 4,102 | 312 | 1,434 | 1,746 | -57.4% | 498 | 195 -> 115 / 27 | 25 -> 14 |
| `dl-03` | Mạng Multilayer Perceptron (MLP) | 3,138 | 281 | 1,166 | 1,447 | -53.9% | 413 | 112 -> 33 / 14 | 25 -> 13 |
| `dl-04` | Hàm kích hoạt | 3,309 | 282 | 1,127 | 1,409 | -57.4% | 482 | 160 -> 54 / 41 | 25 -> 13 |
| `dl-05` | Hàm mất mát trong Deep Learning | 3,293 | 267 | 1,126 | 1,393 | -57.7% | 423 | 113 -> 42 / 23 | 25 -> 13 |
| `dl-06` | Lan truyền xuôi và tính tay theo ma trận | 3,098 | 284 | 1,125 | 1,409 | -54.5% | 409 | 119 -> 65 / 18 | 30 -> 14 |
| `dl-07` | Lan truyền ngược (Backpropagation) | 3,547 | 266 | 1,262 | 1,528 | -56.9% | 402 | 112 -> 56 / 20 | 35 -> 15 |
| `dl-08` | PyTorch căn bản | 3,027 | 255 | 1,022 | 1,277 | -57.8% | 332 | 39 -> 20 / 0 | 30 -> 14 |
| `dl-09` | Vòng lặp huấn luyện chuẩn trong PyTorch | 3,424 | 271 | 1,173 | 1,444 | -57.8% | 396 | 82 -> 40 / 21 | 30 -> 14 |
| `dl-10` | Các bộ tối ưu hóa: SGD, Momentum, Adam và AdamW | 4,098 | 306 | 1,413 | 1,719 | -58.1% | 473 | 205 -> 106 / 37 | 30 -> 15 |
| `dl-11` | Khởi tạo trọng số và vấn đề triệt tiêu, bùng nổ gradient | 3,490 | 337 | 1,206 | 1,543 | -55.8% | 411 | 128 -> 54 / 25 | 25 -> 12 |
| `dl-12` | Điều chuẩn trong Deep Learning | 3,694 | 315 | 1,302 | 1,617 | -56.2% | 420 | 98 -> 41 / 18 | 25 -> 12 |
| `dl-13` | Batch Normalization và Layer Normalization | 3,367 | 338 | 1,080 | 1,418 | -57.9% | 437 | 141 -> 57 / 7 | 30 -> 12 |
| `dl-14` | Mạng tích chập (CNN) | 3,700 | 287 | 1,354 | 1,641 | -55.6% | 432 | 95 -> 53 / 13 | 35 -> 13 |
| `dl-15` | Residual Networks (ResNet) | 3,239 | 321 | 1,153 | 1,474 | -54.5% | 441 | 76 -> 47 / 15 | 30 -> 12 |
| `dl-16` | Mạng hồi quy (RNN) và BPTT | 3,431 | 320 | 1,206 | 1,526 | -55.5% | 406 | 138 -> 85 / 31 | 30 -> 12 |
| `dl-17` | LSTM và GRU | 3,516 | 291 | 1,206 | 1,497 | -57.4% | 436 | 140 -> 86 / 26 | 30 -> 13 |
| `dl-18` | Cơ chế Attention | 3,959 | 310 | 1,476 | 1,786 | -54.9% | 386 | 147 -> 84 / 40 | 35 -> 14 |
| `dl-19` | Kiến trúc Transformer | 3,742 | 289 | 1,408 | 1,697 | -54.6% | 513 | 178 -> 75 / 36 | 40 -> 14 |
| `dl-20` | Dự án Deep Learning hoàn chỉnh với PyTorch | 3,905 | 287 | 1,391 | 1,678 | -57.0% | 411 | 81 -> 29 / 10 | 45 -> 14 |

### Môn 3: Computer Vision (`cv-01` .. `cv-16`)

- **Trọng tâm tầng `Hiểu nhanh` và `Nắm vững`**: Luồng xử lý tensor `(N, C, H, W)` và BGR/RGB, không gian màu HSV & phép biến đổi Affine + nội suy, lọc ảnh/tích chập 2D, biên cạnh Sobel/Canny, phân ngưỡng Otsu/hình thái học, đặc trưng Harris/ORB/descriptor, Homography/RANSAC, phân loại CNN, ResNet/MobileNet/EfficientNet, Transfer Learning & Augmentation, Data/Segmentation UNet & Dice/IoU, Object Detection (Faster R-CNN/YOLO/DETR), Metric Learning & Face (`ArcFace`), Semantic Segmentation nâng cao, Vision Transformer (`ViT`) và Capstone `cv-16`.
- **Nội dung chuyển xuống tầng `Đào sâu`**: Điểm kỳ dị HSV và khử răng cưa `INTER_AREA`, tích chập tách rời `1D x 1D` và SVD hạng thấp, phương trình cấu trúc Harris & đáp ứng góc, chứng minh DLT/RANSAC `N` lần thử, khớp cặp song ánh Hungary + gradient `GIoU`, hình học siêu cầu ArcFace và chứng minh cơ chế vá (patch embedding) / Inductive Bias giữa CNN và ViT.

| ID | Tên bài học | Từ cũ | `Hiểu nhanh` | `Nắm vững` | Mặc định (`1+2`) | Giảm | `Đào sâu` | Toán (cũ -> mặc định / sâu) | Phút (cũ -> mới) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cv-01` | Ảnh số và biểu diễn tensor ảnh | 3,279 | 285 | 1,260 | 1,545 | -52.9% | 389 | 63 -> 19 / 1 | 20 -> 11 |
| `cv-02` | Không gian màu và biến đổi ảnh | 4,135 | 337 | 1,429 | 1,766 | -57.3% | 412 | 90 -> 49 / 7 | 25 -> 12 |
| `cv-03` | Lọc ảnh và tích chập không gian | 3,933 | 271 | 1,412 | 1,683 | -57.2% | 375 | 139 -> 48 / 14 | 25 -> 12 |
| `cv-04` | Phát hiện biên cạnh | 3,453 | 281 | 1,314 | 1,595 | -53.8% | 413 | 102 -> 52 / 11 | 25 -> 11 |
| `cv-05` | Phân ngưỡng và hình thái học | 4,260 | 345 | 1,448 | 1,793 | -57.9% | 463 | 136 -> 55 / 17 | 25 -> 13 |
| `cv-06` | Phát hiện và đối khớp đặc trưng | 4,190 | 319 | 1,448 | 1,767 | -57.8% | 354 | 199 -> 59 / 15 | 30 -> 13 |
| `cv-07` | Hình học ảnh và phép biến đổi Homography | 4,228 | 329 | 1,448 | 1,777 | -58.0% | 389 | 169 -> 77 / 28 | 30 -> 13 |
| `cv-08` | Phân loại ảnh bằng CNN | 3,687 | 296 | 1,304 | 1,600 | -56.6% | 365 | 110 -> 48 / 13 | 25 -> 11 |
| `cv-09` | Các kiến trúc CNN kinh điển và hiện đại | 3,820 | 263 | 1,420 | 1,683 | -55.9% | 461 | 68 -> 28 / 17 | 30 -> 14 |
| `cv-10` | Transfer Learning và Fine-tuning | 3,908 | 291 | 1,430 | 1,721 | -56.0% | 356 | 89 -> 46 / 9 | 25 -> 12 |
| `cv-11` | Tăng cường dữ liệu ảnh (Data Augmentation) | 3,600 | 296 | 1,398 | 1,694 | -52.9% | 387 | 105 -> 51 / 14 | 25 -> 12 |
| `cv-12` | Nền tảng Object Detection: IoU, NMS và mAP | 4,454 | 351 | 1,536 | 1,887 | -57.6% | 371 | 122 -> 62 / 15 | 30 -> 15 |
| `cv-13` | Kiến trúc Object Detection: Faster R-CNN, SSD, YOLO và DETR | 4,272 | 335 | 1,470 | 1,805 | -57.7% | 394 | 112 -> 50 / 18 | 35 -> 16 |
| `cv-14` | Phân vùng ảnh (Image Segmentation) | 4,289 | 318 | 1,484 | 1,802 | -58.0% | 387 | 111 -> 42 / 14 | 30 -> 14 |
| `cv-15` | Vision Transformer (ViT) | 4,369 | 333 | 1,518 | 1,851 | -57.6% | 413 | 138 -> 50 / 5 | 30 -> 15 |
| `cv-16` | Dự án Computer Vision hoàn chỉnh | 3,979 | 308 | 1,446 | 1,754 | -55.9% | 397 | 75 -> 19 / 5 | 45 -> 18 |

### Môn 4: Natural Language Processing (`nlp-01` .. `nlp-12`)

- **Trọng tâm tầng `Hiểu nhanh` và `Nắm vững`**: Tiền xử lý chuỗi tiếng Việt & Unicode NFC/NFD, Bag-of-Words & TF-IDF, n-gram & Perplexity, phân loại văn bản chống leakage, Word2Vec (`CBOW`/`Skip-gram`) & Negative Sampling, RNN/LSTM cho chuỗi văn bản, Seq2Seq & Beam Search (`BLEU`), Bahdanau/Luong Attention cho dịch máy, Tokenization (`BPE`/`WordPiece`/`Unigram`), Pretrained Transformers (`BERT`/`GPT`/`T5`), Fine-tuning & LoRA, cùng hệ thống RAG Hybrid Search + Capstone `nlp-12`.
- **Nội dung chuyển xuống tầng `Đào sâu`**: Khung phân tách từ tiếng Việt và quy luật Zipf, suy diễn log-likelihood và `Noise Contrastive Estimation` của Negative Sampling, chứng minh gradient qua gate LSTM, hàm tối ưu thuật toán BPE, phân tích khác biệt Attention nhân quả vs hai chiều, phân rã ma trận hạng thấp `Delta W = B*A` của LoRA và phân tích Hybrid RRF (`MRR@k`).

| ID | Tên bài học | Từ cũ | `Hiểu nhanh` | `Nắm vững` | Mặc định (`1+2`) | Giảm | `Đào sâu` | Toán (cũ -> mặc định / sâu) | Phút (cũ -> mới) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nlp-01` | Biểu diễn và tiền xử lý văn bản tiếng Việt | 2,928 | 314 | 1,037 | 1,351 | -53.9% | 453 | 63 -> 8 / 0 | 25 -> 10 |
| `nlp-02` | Bag of Words và TF-IDF | 3,357 | 306 | 1,175 | 1,481 | -55.9% | 393 | 154 -> 55 / 13 | 25 -> 11 |
| `nlp-03` | Phân loại văn bản truyền thống | 3,808 | 293 | 1,432 | 1,725 | -54.7% | 374 | 103 -> 48 / 14 | 25 -> 12 |
| `nlp-04` | Mô hình ngôn ngữ N-gram và Perplexity | 3,486 | 319 | 1,279 | 1,598 | -54.2% | 392 | 177 -> 96 / 21 | 30 -> 12 |
| `nlp-05` | Word Embeddings và Word2Vec | 3,827 | 347 | 1,353 | 1,700 | -55.6% | 415 | 164 -> 100 / 13 | 30 -> 13 |
| `nlp-06` | Gán nhãn chuỗi: POS Tagging và NER | 3,975 | 257 | 1,401 | 1,658 | -58.3% | 344 | 108 -> 43 / 13 | 25 -> 13 |
| `nlp-07` | Mô hình Sequence-to-Sequence | 3,694 | 270 | 1,308 | 1,578 | -57.3% | 417 | 105 -> 49 / 18 | 30 -> 13 |
| `nlp-08` | Attention trong bài toán NLP | 3,517 | 303 | 1,188 | 1,491 | -57.6% | 394 | 124 -> 69 / 25 | 30 -> 13 |
| `nlp-09` | Tokenization hiện đại: BPE và WordPiece | 4,513 | 298 | 1,548 | 1,846 | -59.1% | 397 | 96 -> 40 / 6 | 30 -> 14 |
| `nlp-10` | Mô hình ngôn ngữ Transformer: BERT và GPT | 4,349 | 283 | 1,466 | 1,749 | -59.8% | 400 | 110 -> 43 / 9 | 35 -> 15 |
| `nlp-11` | Fine-tuning và tìm kiếm ngữ nghĩa | 4,548 | 299 | 1,479 | 1,778 | -60.9% | 398 | 149 -> 80 / 24 | 30 -> 15 |
| `nlp-12` | Dự án NLP hoàn chỉnh: Phân loại và tìm kiếm tiếng Việt | 4,422 | 313 | 1,409 | 1,722 | -61.1% | 401 | 88 -> 39 / 7 | 45 -> 17 |

---

## 4. Kiểm toán liên tục kiến thức tiên quyết qua 5 môn

| Chủ đề xuyên suốt | Mắt xích tiên quyết được giữ nguyên trong tầng cốt lõi (`Nắm vững`) | Phân tầng không lặp thừa |
| --- | --- | --- |
| Đại số tuyến tính | `fnd-04` (vector, chuẩn `L1`/`L2`, tích vô hướng, trực giao, SVD/trị riêng) -> `ml-03`, `ml-09`, `ml-24`, `dl-18` | Định nghĩa cơ bản chỉ giảng ở `fnd-04`; các bài sau chỉ gọi đúng dạng ma trận cần dùng |
| Xác suất | `fnd-06` (xác suất có điều kiện, Bayes, kỳ vọng, phương sai, Gaussian/Bernoulli) -> `ml-06`, `ml-08`, `ml-09`, `ml-17` | Suy diễn phân phối liên hợp và công thức tích phân đẩy xuống tầng `Đào sâu` |
| Gradient | `fnd-05` (đạo hàm riêng, vector gradient, quy tắc dây chuyền, Jacobian) -> `fnd-07`, `ml-04`, `dl-03`, `dl-16` | Giữ nguyên quy tắc dây chuyền và trực giác hướng dốc; khai triển tensor Jacobian tổng quát chuyển vào `Đào sâu` |
| Loss functions | `ml-03` (MSE), `ml-06` (BCE), `dl-05` (Cross-Entropy + Softmax), `dl-13`/`cv-12` (Huber, Focal, Dice/IoU) | Mỗi bài gắn hàm mất mát với bài toán cụ thể, không lặp lại suy diễn Log-Likelihood ở tầng đọc chính |
| Model evaluation | `ml-03` (`MSE`/`RMSE`/`R^2`), `ml-17` (Confusion Matrix, Precision/Recall, ROC/PR-AUC, chọn ngưỡng), `ml-20` (PR-AUC khi mất cân bằng), `nlp-07` (`BLEU`), `cv-13` (`mAP`/`GIoU`) | Phân biệt rõ công thức và bẫy diễn giải theo từng loại tác vụ thay vì lặp lại ma trận nhầm lẫn |
| Data leakage | `ml-02` (`Pipeline` fit trên `train` tách biệt `test`) -> `ml-18` (CV leakage), `ml-20` (SMOTE chỉ trên fold train), `ml-21` (OOF target encoding), `ml-26`, `nlp-04` (vectorizer không nhìn `test`) | Mọi cảnh báo chống rò rỉ dữ liệu được giữ 100% trong tầng `Nắm vững` và `Kiến thức cần nhớ` |
| Tensor shapes | `fnd-02` (`ndarray` và broadcasting) -> `cv-01` (`(H, W, C)` `uint8` OpenCV vs `(N, C, H, W)` `float32` PyTorch), `dl-14` (`(N, C_out, H_out, W_out)`), `dl-18`/`dl-19` (`(B, T, d_model)` / `(B, h, T, d_k)`) | Giữ bảng quy đổi kích thước ngay trước snippet code ở từng bài |
| Backpropagation | `dl-03` (lan truyền ngược từng cổng cộng/nhân bằng tay) -> `dl-04` (`Autograd` trong PyTorch) -> `dl-16` (BPTT và triệt tiêu gradient theo chuỗi thời gian) | Chứng minh tích Jacobian nhiều tầng nằm trong `Đào sâu`, ví dụ số từng bước giữ ở `Nắm vững` |
| Convolution | `cv-03` (kernel 2D, padding, stride, Sobel) -> `dl-14` (`Conv2d`, tích chập đa kênh, tham số chia sẻ) -> `cv-08`/`cv-09` (Residual, Depthwise Separable, FPN) | Tách riêng trực giác xử lý ảnh (`cv-03`) với lớp học tham số trong mạng nơ-ron (`dl-14`) |
| Attention | `dl-18` (Dot-Product Attention, tỷ lệ `1/sqrt(d_k)`, trọng số mềm) -> `nlp-08` (Bahdanau/Luong cho dịch máy) -> `dl-19` (Multi-Head Self-Attention) | Không lặp lại giải thích Softmax/Query-Key cơ bản ở `nlp-08` và `dl-19`; tập trung vào cấu trúc đặc thù mỗi bài |
| Transformer | `dl-19` (Encoder-Decoder, Positional Encoding, Pre-LN/Residual) -> `nlp-10` (`BERT`/`GPT`/`T5`), `nlp-11` (`LoRA`), `cv-15` (`ViT` patch embedding) | Chỉ giữ bảng đối chiếu kiến trúc và kích thước ở mặt đọc chính |

---

## 5. Kết quả kiểm định kỹ thuật và hiệu năng Lighthouse

### 5.1 Ma trận các cổng kiểm định

| Cổng kiểm tra | Lệnh thực thi | Phạm vi | Kết quả thực tế |
| --- | --- | --- | --- |
| Nội dung, cấu trúc 3 tầng & JSON biên dịch | `.venv\Scripts\python.exe scripts/validate_content.py` | 82 bài học, 327 quiz, 82 bài tập, 161 glossary, 21 thuật toán, 45 công thức | PASS (`authored=82/82`, 0 lỗi) |
| Văn phong tiếng Việt & ký tự cấm | `.venv\Scripts\python.exe scripts/lint_vietnamese.py` | Toàn bộ 237 tệp nội dung, UI và kiểm thử | PASS (`0 violations across 237 checked files`) |
| Cú pháp KaTeX & dấu gạch đứng inline | `node scripts/validate_math.mjs` | Toàn bộ 7,526 biểu thức (`4,883` unique, `4,298` mặc định, `1,281` sâu) | PASS (`0 KaTeX syntax errors`) |
| Thuật toán & hồi quy Python | `.venv\Scripts\python.exe -m pytest tests/python` | `tests/python` | PASS (`17 passed`) |
| Thực thi script Python | `.venv\Scripts\python.exe -u scripts/verify_examples.py` | Toàn bộ 82 tệp `.py` | PASS (`82/82 Python examples verified`) |
| Thực thi Jupyter Notebook | `.venv\Scripts\python.exe -u scripts/verify_notebooks.py` | Toàn bộ 82 tệp `.ipynb` | PASS (`82/82 notebooks verified`) |
| TypeScript & ESLint | `npm run typecheck && npm run lint` | Toàn bộ `src/`, `tests/`, `scripts/validate_math.mjs` | PASS (`0` lỗi) |
| Unit & Integration (Vitest) | `npm run test:unit` | 5 tệp, 22 test case (gồm chuyển đổi 3 tầng, mount DOM lười, TOC, tab snippet mặc định) | PASS (`22 passed`) |
| Build production | `npm run build` | `vite build` tạo thư mục `dist/` | PASS (`2087 modules`) |
| Kiểm thử trình duyệt E2E | `npx playwright test --reporter=list` | Luồng 3 tầng, hướng dẫn playground, và toàn bộ 82 route bài học | PASS (`2/2 passed`, 0 page error, 0 ảnh hỏng) |
| Vệ sinh Git & cổng demo | `scripts/run_demo.py` (`--no-open` / `--status` / `--stop`) và `scripts/check_git_hygiene.py` | Cổng `5700` và toàn bộ workspace | PASS |

### 5.2 So sánh Lighthouse CLI trên cổng `5701` (Chromium headless, preset mobile mặc định)

> Ghi chú minh bạch: Ở lần đo ngay sau khi cài package `lighthouse@13.7.0` khi cache lạnh (`BenchmarkIndex = 1818.5`) và trước khi bọc `React.memo` cho `MarkdownView`/`RichText`, kết quả từng bị nhiễu TBT rất cao (Home Perf `75` với TBT `1,350 ms`, `ml-03` Perf `50` với `Style & Layout = 7,953 ms` do re-render khi IndexedDB cập nhật). Sau khi bổ sung `React.memo` và đo lại bằng đúng bộ cờ chuẩn như mốc `f51c180`, kết quả thực tế cải thiện rõ rệt:

| Đường dẫn | Mốc đo | Performance | Accessibility | Best Practices | SEO | FCP | LCP | TBT | CLS | Số phần tử DOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `http://127.0.0.1:5701/` (Home) | Baseline `f51c180` | 99 | 95 | 100 | 91 | 0.9s | 0.9s | 90ms | 0 | N/A |
| `http://127.0.0.1:5701/` (Home) | Sau cải cách (`BenchmarkIndex=3368`) | **100** | 95 | 100 | 91 | 0.9s | 0.9s | **10ms** | 0 | 457 |
| `http://127.0.0.1:5701/#/lesson/ml-03` | Baseline `f51c180` | 66 | 97 | 100 | 92 | 0.9s | 3.7s | 1,230ms | 0 | N/A |
| `http://127.0.0.1:5701/#/lesson/ml-03` | Sau cải cách (`BenchmarkIndex=3523`) | **73** (+7) | 97 | 100 | 92 | 0.9s | 4.1s | **520ms** (-57.7%) | 0 | 3,858 (mặt đọc mặc định giảm từ 159 xuống 45 biểu thức KaTeX) |

---

## 6. Giới hạn trung thực và bước tiếp nhận của chủ dự án

- **Số từ giảm không đồng nghĩa tự động với việc hiểu bài**: Tỷ lệ giảm `-56.4%` chữ hiển thị mặc định và `-62.2%` biểu thức KaTeX trên mặt đọc chính là thước đo định lượng về mức độ gọn gàng của văn bản, không thể thay thế cảm nhận đọc hiểu thực tế của người học.
- **LCP trên di động mô phỏng ở bài dày công thức**: Dù thời gian khóa luồng chính (`TBT`) của `ml-03` đã giảm hơn một nửa (`1,230ms -> 520ms`), LCP ở cấu hình mô phỏng mobile CPU 4x vẫn ở mức `4.1s` vì trình duyệt cần tải và render đồng thời khối công thức KaTeX và ảnh sơ đồ.
- **Đề xuất kiểm tra trực tiếp**: Bạn có thể chạy `.venv\Scripts\python.exe scripts/run_demo.py` (cổng `5700`), mở thử 3 đến 5 bài thuộc các môn khác nhau (ví dụ `fnd-04`, `ml-03`, `ml-13`, `dl-18`, `cv-13`, `nlp-10`), trải nghiệm chuyển qua lại `Hiểu nhanh` -> `Nắm vững` -> `Đào sâu` và kiểm tra trực tiếp khả năng đọc hiểu trước khi quyết định đẩy mã nguồn lên remote.

---

## 7. Tinh chỉnh Final Learning Experience (sau commit `9f62e99`)

- **Đặt `Hiểu nhanh` làm chế độ mặc định**: `LessonReaderPage.tsx` mở mặc định ở tab `Hiểu nhanh` (3 đến 5 phút đọc), hiển thị phần `Hiểu nhanh` cùng mục `Kiến thức cần nhớ` (3 đến 5 ý ngắn để ôn thi/phỏng vấn, không lặp lại khi chuyển sang `Nắm vững` hoặc `Đào sâu`) và hai nút chuyển đổi rõ ràng `Mở tầng Nắm vững` / `Mở tầng Đào sâu`.
- **Rà soát `Hiểu nhanh` trên cả 82 bài học**: Tổng số từ văn xuôi ở tầng `Hiểu nhanh` được bổ sung vừa đủ từ `24,353` từ (TB `297.0` từ/bài) lên `34,011` từ (TB `414.8` từ/bài, dải `331` đến `499` từ) để trả lời trực diện 6 câu hỏi cốt lõi (bản chất, bài toán giải quyết, cơ chế kèm sơ đồ SVG và `Quan sát hình`, 1 công thức trọng tâm khi phù hợp, khi nào nên dùng cùng `45/82` bảng so sánh ngắn, và ví dụ số khớp code thực thi). So sánh byte-for-byte với commit `9f62e99` xác nhận **0 sai khác** trên toàn bộ frontmatter, tầng `Nắm vững` (gồm `Kiến thức cần nhớ` có `{3: 16, 4: 55, 5: 11}` ý) và tầng `Đào sâu`, đồng thời giữ nguyên toàn vẹn `82` notebook, `82` ví dụ Python, `25` playground, `327` quiz và `82` bài tập.
- **Loại bỏ dư thừa mã nguồn và dữ liệu biên dịch**: Gỡ bỏ trường `markdown` và `headings` bị nhân đôi cùng nhánh fallback cũ trong `LessonPayload`, `validate_content.py`, `validate_math.mjs` và `LessonReaderPage.tsx`, giảm tổng dung lượng `src/generated/lessons/` từ `3,373,967` byte xuống còn `2,207,351` byte (**-34.6%**) và toàn thư mục `dist/` còn `17,304,477` byte (`16.50 MB`). Chỉ mục tìm kiếm `search-index.json` tiếp tục lập chỉ mục cả 4 phần (`quick`, `core`, `summary`, `deep`) nên các từ khóa chỉ nằm trong `Đào sâu` như `Lipschitz` vẫn tìm thấy đúng bài (`dl-13`).
- **Khắc phục `npm audit` không dùng `--force`**: Xử lý triệt để cả `8` cảnh báo (`4` low, `1` moderate, `3` critical) bằng nâng cấp tương thích: `cross-spawn` `7.0.6 -> 7.1.2` (`npm audit fix`), `vitest` `^3.0.7 -> ^4.1.12` (gỡ `tinypool` và `@vitest/mocker` lỗi thời), và `katex` `^0.16.21 -> ^0.19.1` kèm `overrides` (`npm audit` hiện tại báo **0 vulnerabilities**).
- **Kiểm định bổ sung ở chế độ mặc định `Hiểu nhanh`**:
  - Toán học (`node scripts/validate_math.mjs`): `0` lỗi KaTeX trên `7,938` biểu thức (`lessonQuick=964 [74 disp, 890 inl]`, `lessonCore=3,746`, `lessonDeep=1,281`).
  - Kiểm thử giao diện & E2E: `22/22` Vitest tests (`vitest v4.1.12`) và `2/2` Playwright E2E (`22.5s`, duyệt toàn bộ `82/82` bài học trong `9.5s` với 0 lỗi trang và 0 ảnh hỏng).
  - Lighthouse CLI (cổng `5701`, Chromium headless): Trang chủ giữ Performance **100** (`TBT 30ms`, `FCP/LCP 0.9s`, `457` DOM elements); bài `ml-03` tăng từ Performance `66` (baseline `f51c180`) / `73` (`9f62e99`) lên Performance **85** (**+19 điểm**), `TBT` giảm còn **220ms** (**-82.1%** so với `1,230ms`), `Speed Index` **1.0s**, `CLS 0`, số phần tử DOM còn **1,627** (`-57.8%` so với `3,858`).
