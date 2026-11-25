# Báo cáo rà soát học thuật độc lập (Academic Review)

Tài liệu này ghi nhận kết quả kiểm chứng độc lập về tính chính xác toán học, giả định, kích thước tensor, ví dụ tính tay, tránh rò rỉ dữ liệu, chính xác API và tính nhất quán của bài tập/quiz cho từng môn học.

## Course 00: Foundations (`fnd-01` đến `fnd-08`)

Lượt rà soát độc lập kiểm tra toàn bộ `fnd-01` đến `fnd-08` và khắc phục triệt để các vấn đề sau:

- `fnd-01` (LOW): Đồng bộ chữ ký hàm `fit(targets)` và `predict(n_samples)` giữa prose, code mẫu và sơ đồ SVG; thêm kiểm tra `n_samples < 0` và `SEED = 42`.
- `fnd-02` (MEDIUM, LOW): Sửa thống nhất quy ước hướng vector thống kê theo cột trong `NOTATION_CONVENTIONS.md`; thêm kiểm tra cột rỗng `X.shape[1] == 0`; đồng bộ format `.tolist()` ở starter code.
- `fnd-03` (HIGH, MEDIUM, LOW): Phát hiện và loại bỏ **target leakage** (cột `efficiency` từng dùng nhãn `score` để tính đặc trưng đầu vào `X`), thay bằng đặc trưng hợp lệ `effective_hours = study_hours * attendance` trên cả bài giảng, code Python, lời giải, JSON bài tập, SVG và notebook; thêm kiểm tra bảng rỗng và fallback trung vị toàn cục.
- `fnd-04` (MEDIUM, LOW): Bổ sung giả định trị riêng phức cho ma trận vuông tổng quát và làm rõ ma trận thực đối xứng đảm bảo trị riêng thực; thêm kiểm tra vuông, đối xứng trước `np.linalg.eigh` trong `fnd-04.py` và `fnd-04.ipynb`.
- `fnd-05` (MEDIUM, LOW): Làm rõ khai triển Taylor cho sai phân trung tâm $O(h^2)$; bổ sung phương trình quy tắc dây chuyền 1 biến trước khi sang batch gradient; định nghĩa tường minh $\mathbf{1}_n$ và vector đơn vị $e_j$.
- `fnd-06` (MEDIUM, LOW): Sửa kiểm tra `NaN` trong bài tập Bayes (`not np.all(...)`), sửa đường dẫn SVG tương đối, làm rõ mẫu số `ddof=1` trong công thức tương quan Pearson.
- `fnd-07` (MEDIUM, LOW): Thêm kiểm tra ma trận vuông rỗng và tính đối xứng cho Hessian trong `classify_critical_point`; bổ sung trường hợp cực đại địa phương và nghiệm không kết luận trong prose; bổ sung giả định ma trận $A$ đối xứng xác định dương vào đề bài tập.
- `fnd-08` (LOW): Tránh lỗi chọn trùng 2 cột DataFrame khi `col_x == col_y` bằng `.iloc[:, 0]` và `.iloc[:, 1]`.

Trạng thái gate Course 00: **VERIFIED**.

## Course 01: Machine Learning (`ml-01` đến `ml-26`)

Lượt rà soát độc lập kiểm tra toàn bộ 26 bài Machine Learning và khắc phục triệt để các lỗi phát hiện được:

- `ml-01`..`ml-04` (MEDIUM, LOW): Chuẩn hóa ký hiệu vector hàng/cột và broadcasting trong `ml-01`, đồng bộ xử lý `NaN` cột phân loại trong `ScratchTabularPreprocessor` của `ml-02`, thêm kiểm tra chiều `(n,)` và giả định phương sai dương trong `ml-03`, sửa ký hiệu chỉ số gradient mini-batch trong `ml-04`.
- `ml-05`..`ml-08` (LOW): Chuẩn hóa ký hiệu cặp mẫu có thứ tự, bổ sung điều kiện biên cho Laplace smoothing và phân phối chuẩn.
- `ml-09`..`ml-12` (HIGH, MEDIUM, LOW): Làm rõ công thức shrinkage của QDA `reg_param` so với LDA `shrinkage` và điều kiện bất biến affine trong `ml-09`; sửa tiêu chuẩn cắt tỉa cost-complexity pruning theo trọng số $n_t/n$ trong `ml-10`; sửa lỗi **HIGH** `DecisionTreeScratch.fit` ghi đè `n_classes_` làm lệch kích thước dự đoán OOB đa lớp trong `ml-11`; bổ sung kiểm tra dữ liệu 0-feature trong `ml-12`.
- `ml-13`..`ml-16` (HIGH, MEDIUM, LOW): Sửa bước suy luận `ml-13` dùng $\gamma_m(X_{\text{test}})$ thay cho cây thô $h_m$; sửa lỗi chuyển vị ma trận ví dụ tính tay `ml-14`; chỉnh tọa độ điểm vi phạm lề trong sơ đồ SVG `ml-15.svg` nằm đúng vùng biên; bổ sung giả định chuẩn cột khác không trong Lasso Coordinate Descent `ml-16`.
- `ml-17`..`ml-20` (HIGH, MEDIUM, LOW): Sửa hàm `average_precision_scratch` trong `ml-17` để gộp đúng các ngưỡng xác suất đồng hạng khớp `sklearn`; đồng bộ kết quả thực thi và diễn giải notebook `ml-18`; sửa diễn đạt trọng số $\beta^2 = 4$ của $F_2$ và giả định $n_1 \ge 2$ cho SMOTE trong `ml-20`.
- `ml-21`..`ml-24` (HIGH/MEDIUM, MEDIUM, LOW): Sửa lỗi đảo số liệu ROC-AUC giữa mô hình 5 cột và 9 cột trong `ml-21.md`; bổ sung fallback khi cụm K-Means rỗng trong `ml-22`; sửa mô tả cơ chế hấp thụ điểm biên DBSCAN theo thứ tự loang cụm trong `ml-23`; bổ sung giả định tổng trị riêng dương cho EVR trong `ml-24`.
- `ml-25`..`ml-26` (HIGH, MEDIUM, LOW): Khôi phục đồng bộ `np.random.default_rng(SEED)` trong notebook `ml-25` để khớp số liệu PR-AUC/F1 với prose và script; sửa 9 lỗi phân tích cú pháp KaTeX do dùng ký hiệu tiền tệ `\$` bên trong toán học `$...$` ở `ml-26.md`, `ml-26.json` và `ml-26.ipynb`.

Trạng thái gate Course 01: **VERIFIED** (26/26 Python examples PASS, 26/26 notebooks PASS, 0 lỗi lint tiếng Việt, 0 lỗi KaTeX).

## Course 02: Deep Learning (`dl-01` đến `dl-20`)

Lượt rà soát độc lập kiểm tra toàn bộ 20 bài Deep Learning và khắc phục các lỗi sau:

- `dl-01`..`dl-04` (HIGH, MEDIUM, LOW): Bổ sung định nghĩa vector $\mathbf{1}_N$ và lớp đầu ra trong `dl-01`; sửa độ dốc đường phân tách tuyến tính AND trên `dl-02.svg` và đồng bộ log epoch lỗi XOR; sửa quy ước vector cột cho $b^{(l)}$ trong chứng minh sụp đổ tuyến tính `dl-03`; sửa ký tự `|` thô trong KaTeX, đối chiếu subgradient của `F.leaky_relu` tại $z=0$ ($\alpha$) và bổ sung thí nghiệm Dying ReLU vào `dl-04.ipynb`.
- `dl-05`..`dl-08` (MEDIUM, LOW): Bổ sung điều kiện $M \ge 1$ và $w_{\text{pos}} > 0$ cho `BCEWithLogitsLoss` ở `dl-05`; kiểm chứng đối chiếu lan truyền xuôi, lan truyền ngược NumPy, finite difference và PyTorch `autograd` ở `dl-06`, `dl-07`, `dl-08`.
- `dl-09`..`dl-12` (HIGH, MEDIUM, LOW): Bổ sung miền $p \in [0, 1)$ cho Dropout ở `dl-09`; bổ sung điều kiện $\beta_1, \beta_2 \in [0, 1)$ và $\eta \lambda < 1$ cho Adam/AdamW ở `dl-10`; sửa quy ước ma trận trọng số hàng-cột trong ví dụ tính tay `dl-11`; tránh trùng ký hiệu $H$ và kiểm tra shape trước early return trong `dl-12`.
- `dl-13`..`dl-16` (HIGH, MEDIUM, LOW): Sửa sai lệch số học `2.22e-16` và phân biệt `ddof=0` vs `ddof=1` trong `BatchNorm1d` (`dl-13`); bổ sung điều kiện kích thước `H_out >= 1` (`dl-14`); sửa ngưỡng trên `grad_stem` của ResNet từ `0.33` thành `0.29` (`dl-15`); sửa escape `\rho` trong JSON `dl-16-q4`, điều kiện biên $\delta_{Z, T+1} = \mathbf{0}$ và đồng bộ kết quả notebook `dl-16.ipynb`.
- `dl-17`..`dl-20` (HIGH, MEDIUM, LOW): Khôi phục đồng bộ seed trong `dl-17.ipynb` để phản ánh đúng hiện tượng triệt tiêu gradient của vanilla RNN (`val_acc=0.50`) so với LSTM/GRU (`1.00`), bổ sung điều kiện bán kính phổ $\rho(W_{hh}) < 1$ và sửa sơ đồ `dl-17.svg`; sửa chú thích padding mask và phân biệt `nn.MultiheadAttention` vs `F.scaled_dot_product_attention` (`dl-18`, `dl-19`); kiểm tra tensor rỗng `arr.size == 0` và quy ước chia cho 0 trong `dl-20`.

Trạng thái gate Course 02: **VERIFIED** (20/20 Python examples PASS, 20/20 notebooks PASS, 0 lỗi lint tiếng Việt, 0 lỗi KaTeX).

## Course 03: Computer Vision (`cv-01` đến `cv-16`)

Lượt rà soát độc lập kiểm tra toàn bộ 16 bài Computer Vision và khắc phục các lỗi sau:

- `cv-01`..`cv-04` (HIGH, MEDIUM, LOW): Thống nhất chỉ số kênh $k$ so với chỉ số cột $c$ trong `cv-01.md`; bổ sung phép lấy phần dư $\bmod 180$ cho OpenCV HSV trong `cv-02.md`; làm rõ giả định $\sigma_s, \sigma_r > 0$ và $W_p \ge 1$ cho lọc song phương trong `cv-03.md`; sửa lỗi **HIGH** ký hiệu toán tử tích chập `*` thành tương quan chéo `\otimes` cho Sobel trong `cv-04.md` và làm rõ ngưỡng/chuẩn Canny.
- `cv-05`..`cv-08` (HIGH, MEDIUM, LOW): Bổ sung miền ràng buộc $p, w \in (0, 1)$ và $\det(H) \neq 0$ cho RANSAC và inverse warp trong `cv-07.md`; sửa lỗi **HIGH** thứ tự `torch.manual_seed(SEED)` trong notebook `cv-08.ipynb` và sai lệch làm tròn phân số `220/255` trong ví dụ tính tay.
- `cv-09`..`cv-12` (HIGH, MEDIUM, LOW): Sửa hướng chia hết group convolution và câu hỏi padding `5x5` trong `cv-09`; sửa nhánh đóng băng `BatchNorm(affine=False)` trong `cv-10` solution; sửa lỗi **HIGH** lệch chỉ số cột `1 -> 3` khi lật ngang ma trận `5x5` ở `cv-11.md` và thứ tự kiểm tra hộp đảo ngược trước khi cắt biên trong `cutmix_pair`; sửa lỗi **HIGH** nhân/chia hệ số chuẩn hóa `convert_bbox_format(..., normalized=True)` trong `cv-12.py`.
- `cv-13`..`cv-16` (MEDIUM, LOW): Đồng bộ số liệu diễn giải với output notebook thực thi trong `cv-13.ipynb` và `cv-14.ipynb`; bổ sung kiểm tra chia cho 0 trong `IoU`/`Dice`; thống nhất quy ước vector hàng $x_p^{(i)\top} E$ của Patch Embedding trong `cv-15.md`; sửa nhãn số kênh encoder trên sơ đồ `cv-16.svg` (`3->16->28->40 ch`).

Trạng thái gate Course 03: **VERIFIED** (16/16 Python examples PASS, 16/16 notebooks PASS, 0 lỗi lint tiếng Việt, 0 lỗi KaTeX).

## Course 04: Natural Language Processing (`nlp-01` đến `nlp-12`)

Lượt rà soát độc lập kiểm tra toàn bộ 12 bài NLP và khắc phục triệt để các lỗi sau:

- `nlp-01`..`nlp-04` (MEDIUM, LOW): Chỉnh xác nhận kỹ thuật về dải regex Unicode NFD trong tiếng Việt ở `nlp-01.md`; chuẩn hóa diễn đạt `np.allclose` trong `nlp-02.md`; đồng nhất cơ số logarit tự nhiên `\ln` và thêm giả định $n_c \ge 1$ trong `nlp-03.md` và `nlp-03.ipynb`; đồng bộ `sampleInput`/`sampleOutput` với `starterCode` trong `nlp-04.json`.
- `nlp-05`..`nlp-08` (HIGH, MEDIUM, LOW): Sửa công thức xác suất subsampling bị đảo chiều trong `nlp-05.md`; bổ sung định nghĩa $d_e, d_h, V_{\text{tgt}}$, tổng mask dương và $\max(1, L)$ cho Beam Search trong `nlp-07.md`; loại bỏ **data leakage** khi dựng từ điển từ `train_pairs + val_pairs` trong `nlp-08.py` và `nlp-08.ipynb` (chỉ dựng trên `train_pairs`), thống nhất vector cột trong công thức Attention và sửa nhãn `Query: s_{t-1}` trên `nlp-08.svg`.
- `nlp-09`..`nlp-12` (HIGH, MEDIUM, LOW): Sửa ví dụ tách subword `"coders"` thành `"code", "r", "s"` trong `nlp-09.md`; khôi phục công thức LaTeX bị lỗi escape trong `nlp-10.ipynb` và thống nhất quy ước ma trận LoRA với `nlp-11`; loại bỏ **data leakage** trong `corpus_for_vocab` của `nlp-11.py` và `nlp-11.ipynb` (loại `test_pairs` và `oos_queries` khỏi bước dựng vocab), đồng thời reset `rng` trước khi so sánh Full Fine-tuning vs LoRA; sửa lỗi đếm sai độ dài NFC (`22` ký tự, `3` token) trong ví dụ tính tay `nlp-12.md`.

Trạng thái gate Course 04: **VERIFIED** (12/12 Python examples PASS, 12/12 notebooks PASS, 0 lỗi lint tiếng Việt, 0 lỗi KaTeX; toàn bộ 82/82 bài học đã được kiểm chứng).

## Bổ sung sau đợt kiểm toán độc lập lần 2 (`FINAL_EDUCATIONAL_AUDIT.md`)

Đợt kiểm toán độc lập toàn diện tiếp tục phát hiện và khắc phục thêm các lỗi học thuật, mã nguồn, rò rỉ dữ liệu và đồ thị tiên quyết bị bỏ sót ở lần phát hành ban đầu:

- **DAG & Metadata (`content/curriculum.json`):** Loại bỏ phụ thuộc ngược `dl-14` khỏi `cv-03` (tránh kéo theo vòng DL trước khi học xử lý ảnh cơ bản); chuẩn hóa `isSupplementary: false` cho `ml-04, ml-12, ml-14, ml-19, ml-20, ml-25` để khớp `mandatoryCount: 26`; bổ sung các cạnh tiên quyết bị thiếu across Foundations, ML, DL, NLP.
- **Thư viện tham khảo (`formulas.json`, `algorithms.json`, `glossary.json`, `islp-supplementary.json`):** Sửa công thức Skip-gram (`f-skipgram`, tách vector tâm/ngữ cảnh $u, v$), L1/L2 (`f-l1-l2`), EMA của Adam (`f-adam`), Laplace Naive Bayes (`f-nb-laplace`), Homography DLT (`f-homography`), thay văn bản mô tả bằng LaTeX cho LightGBM/CatBoost và bổ sung code PyTorch thực tế cho U-Net/ViT; bổ sung 6 thuật ngữ còn thiếu theo `TERMINOLOGY.md` (`glossary.json` nâng lên 161 mục).
- **Foundations (`fnd-01`..`fnd-08`):** Loại bỏ thói quen điền khuyết nhãn mục tiêu `y` trong `fnd-03` (`dropna` trên `score`/`price_billion` và thay bài tập trùng lặp bằng schema bất động sản); tách tên `pred_error = y_hat - y` khỏi khái niệm phần dư thống kê trong `fnd-05`; sửa guard `NaN` trong `fnd-06`; chuẩn hóa phát biểu lồi mạnh trong `fnd-07` và `fnd-07.svg`; sửa boxplot trộn đơn vị và lỗi `col_x == col_y` trong `fnd-08`.
- **Machine Learning (`ml-01`..`ml-26`):** Bắt buộc `alpha > 0` ở `ml-08`; kiểm tra nhãn `{0, 1}` trước ép kiểu int ở `ml-11`; loại bỏ rò rỉ tập `test` trong regularization path của `ml-16.ipynb`; thêm OOF 5-fold cho Target Encoding ở `ml-26` và ghi nhận trung thực chỉ số OOF/Test mới; sửa tổng trị riêng PCA (`ml-assess-38`).
- **Deep Learning (`dl-01`..`dl-20`):** Đồng bộ seed `TinyDigitCNN` (`dl-01`) và `TabularMLP` (`dl-08`); bổ sung đạo hàm GELU và Jacobian Softmax (`dl-04`); sửa `mask.shape` validation trước nhánh `not training` (`dl-12`); khắc phục ô nhiễm trạng thái `bn_model.eval()` trước `train()` (`dl-13`); đồng bộ `bias_z = 1.0` cho GRU với `bias_f = 1.0` của LSTM (`dl-17`); tách Best Checkpoint cho cả `BaselineMLP` và `MiniResNet` (`dl-20`).
- **Computer Vision (`cv-01`..`cv-16`):** Sửa `RuntimeWarning` chia 0 ở pixel đen trong `rgb_to_hsv_uint8` (`cv-02`); đổi tích chập thành tương quan chéo `\otimes` và `correlate2d_reflect` (`cv-04`); kiểm tra điểm thẳng hàng qua singular value & `det` trong DLT Homography (`cv-07`); giữ `BatchNorm2d(affine=False)` ở `.eval()` (`cv-10`); kiểm tra box đảo ngược trước clamp (`cv-11`); sửa khớp 1-1 chuẩn COCO trong mAP (`cv-12`); bổ sung đầy đủ `TinyDETR` vào notebook `cv-13`; bảo vệ `eps=0.0` trong `cv-14`; sửa biểu thức độ phức tạp MHSA trong `cv-15`.
- **NLP (`nlp-01`..`nlp-12`):** Loại bỏ rò rỉ từ vựng/probe trong `nlp-10`; bổ sung tách validation sweep để chọn ngưỡng `gamma`/`alpha` ở `nlp-11` và `nlp-12`; sửa lỗi `max_ngram=4` làm không tách được cụm 5 âm tiết `"xử lý ngôn ngữ tự nhiên"` ở `nlp-12`.
- **25 Interactive Playgrounds:** Nâng cấp `SVM` thành bộ giải SMO 2D thật (Linear & RBF), thêm đường cong ROC/PR, dùng đường cong chữ U thực nghiệm cho Polynomial Overfitting, thêm Max/Avg Pool 2x2 với Sobel chuẩn và triển khai BPE theo tần suất kho từ khớp `tests/fixtures/playground_reference.json`.
- **Cân bằng trắc nghiệm:** Phân bố lại đồng đều 338 câu hỏi trên 82 bài học và 5 đề kiểm tra môn để loại bỏ thiên lệch đáp án ở vị trí đầu (`0`).
