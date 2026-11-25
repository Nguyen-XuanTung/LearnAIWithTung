# Báo cáo kiểm toán độc lập chất lượng giáo dục và phát hành v1.0 (`FINAL_EDUCATIONAL_AUDIT.md`)

> **Quyết định phát hành (Release Decision):** **`RELEASE READY: LOCAL VERIFIED`**
> Toàn bộ nền tảng web, 82/82 bài giảng, 82 ví dụ Python, 82 Jupyter Notebook, 25 interactive playground, 327 câu quiz bài học, 5 đề kiểm tra môn, bộ kiểm thử Vitest/Pytest/Playwright E2E, cài đặt sạch `npm ci` và Lighthouse CLI trên cổng cục bộ đều đã vượt qua kiểm chứng thực tế sau các bản sửa cuối. Tuy nhiên, việc **push lên GitHub công khai và triển khai GitHub Pages thực tế** vẫn ở trạng thái **`NOT RUN`** theo quy ước không tự ý đẩy code ra ngoài.

---

## 1. Bối cảnh và phương pháp kiểm toán độc lập

Báo cáo phát hành ban đầu (`FINAL_RELEASE_REPORT.md` trước khi kiểm toán) tuyên bố sẵn sàng phát hành dựa trên kiểm tra cú pháp tự động (`lint_vietnamese.py`, `validate_math.mjs`), `14` unit test và `2` Playwright E2E test cơ bản. Đợt kiểm toán độc lập này thực hiện rà soát từ góc độ giảng viên ML/DL/CV/NLP, sinh viên tự học, biên tập viên tiếng Việt và kỹ sư QA:

1. Đọc trực tiếp toàn bộ 82 bài học Markdown, 82 script `.py`, 82 notebook `.ipynb`, 82 tệp bài tập/quiz JSON, 82 lời giải `_solution.py`, 5 đề kiểm tra môn và các thư viện tra cứu.
2. Kiểm tra mã nguồn ứng dụng React/TypeScript (`src/features/`, `src/storage/`, `src/lib/`, `src/visualizations/`) và 25 playground so với thuật toán tham chiếu Python/scikit-learn/PyTorch.
3. Kiểm chứng nguyên nhân con số `12.352` công thức KaTeX và phân tích khả năng đọc hiểu thực tế trên trình duyệt.
4. Sửa trực tiếp các lỗi có bằng chứng, bổ sung test hồi quy thực chất và chạy lại toàn bộ cổng kiểm chứng.

---

## 2. Giải phẫu con số `12.352` công thức KaTeX

Kiểm tra trực tiếp `scripts/validate_math.mjs` trước kiểm toán cho thấy con số **12.352** không phải 12.352 định lý độc lập, và cũng không đồng nghĩa mọi công thức đều đúng về mặt toán học:

- **Cấu phần gốc của 12.352:** `displayBlock=662`, `displayInlineLine=70`, `inline=10.533` (trong đó khoảng **4.168** là token ký hiệu đơn lẻ dài từ 5 ký tự trở xuống như `$0$`, `$n$`, `$K$`, `$x$`), `quizQ=324`, `quizExp=718`, `formulasJson=45`.
- **Điểm mù của bộ kiểm tra cũ:** Bộ kiểm tra trước đây dùng `strict: false` và **bỏ sót hoàn toàn** phương án quiz (`quizOpt`: 341 biểu thức), đề bài tập (`exPrompt`: 35), gợi ý (`exHint`), đề kiểm tra tổng hợp môn (`assessments`: 694) và thư viện thuật toán (`algorithms`: 42). Ngoài ra không đếm số công thức duy nhất (`7.032` biểu thức duy nhất khi đó).
- **Sau khi mở rộng `scripts/validate_math.mjs`:** Bộ kiểm tra hiện quét đầy đủ bài giảng, câu hỏi/phương án/giải thích quiz, đề/gợi ý bài tập, 5 đề kiểm tra môn và toàn bộ `references/*.json` + `glossary.json`.
- **Số liệu kiểm chứng sau sửa lỗi:** **13.620** lượt biểu thức (`strict: false`), tương ứng **7.535** biểu thức duy nhất và **778** công thức display duy nhất (`lessonDisplay=738`, `lessonInline=10.643`, `quizExercise=1.478`, `assessments=694`, `references=67`), **0 lỗi cú pháp KaTeX**. Về mặt đúng sai toán học, toàn bộ công thức quan trọng đã được đối chiếu độc lập và sửa trực tiếp theo từng môn bên dưới.

---

## 3. Tổng hợp các lỗi đã phát hiện, bằng chứng, cách sửa và kết quả kiểm chứng

### 3.1. Nền tảng web, hiển thị KaTeX, trạng thái và lưu trữ (`src/`)

| Hạng mục / Tệp | Mức độ | Bằng chứng trước kiểm toán | Cách sửa đã áp dụng | Kiểm chứng |
|---|---|---|---|---|
| Render LaTeX trong Quiz & Exercise (`QuizPanel.tsx`, `ExercisePanel.tsx`) | Critical | Đề quiz, phương án `options`, giải thích, `ex.prompt` và `hints` render chữ thô (`$\hat{y}$`, `\|v\|_2`), làm học viên không đọc được toán học | Tách helper `RichText` dùng ReactMarkdown + KaTeX tại `src/features/lesson-reader/MarkdownView.tsx` và bọc toàn bộ quiz/exercise | Unit test `reader-flow.test.tsx` + E2E trên `#quiz-section` của `ml-03` PASS |
| Render LaTeX trong Tra cứu (`AlgorithmsPage.tsx`, `FormulasPage.tsx`) | High | `AlgorithmsPage` render thô `$P(y=1 \mid x)$` và ẩn hoàn toàn trường `keyFormula` của 21 thuật toán; `FormulasPage` render thô ở `useCase`/`assumptions` | Dùng `RichText` cho `coreIdea`, `keyFormula` (hiện rõ khối công thức chính), `summary` của ISLP và `useCase`/`assumptions` | Typecheck + ESLint + E2E render trang `#/algorithms` & `#/formulas` PASS |
| Ảnh SVG trùng lặp, TOC `HashRouter` và reset state (`LessonReaderPage.tsx`, `MarkdownView.tsx`, `AssessmentsPage.tsx`) | High | 66 bài có ảnh trong `.md` lẫn `<figure>` đầu bài tạo ảnh kép; `/diagrams/*.svg` sẽ vỡ trên `/LearnAIWithTung/`; TOC `<a href="#...">` đẩy route về `/`; đổi bài học không reset state quiz | Ẩn `<figure>` đầu nếu Markdown đã nhúng `id.svg`; chuẩn hóa ảnh nội dung qua `assetPath()`; chuyển TOC sang `<button>` dùng `scrollIntoView`; gắn `key={lessonId}`/`key={selectedCourse}` và `useEffect` reset | `reader-flow.test.tsx` + E2E kiểm tra TOC button, 82 route `0` ảnh hỏng & build `GITHUB_PAGES=true` PASS |
| Race condition mất ghi chú (`LessonNotesPanel.tsx`) | High | `setTimeout` 450ms sau khi mount có thể lưu chuỗi rỗng xóa mất ghi chú cũ khi IndexedDB chưa tải xong hoặc chuyển bài nhanh | Thêm `loadedLessonIdRef`, `dirtyRef`, `textRef` và flush khi unmount/đổi bài | Integration test `reader-flow.test.tsx` + E2E reload giữ nguyên ghi chú PASS |
| Thiếu validation & merge thiếu bảng khi sao lưu (`backupService.ts`, `BackupPage.tsx`) | Medium | Chỉ kiểm tra mảng gốc của backup mà không kiểm tra phần tử bên trong `notes`/`bookmarks`/`quizAttempts`/`studySessions`; chế độ `merge` bỏ qua `quizAttempts`, `studySessions`; chọn lại cùng file không kích hoạt `onChange` | Thêm type guard chi tiết từng bản ghi; mở rộng `merge` cho cả `quizAttempts`, `studySessions` và `preferences`; reset `e.target.value = ''` sau khi đọc file | Unit test `progress-and-backup.test.ts` + E2E round-trip Export/Reject/Reset/Restore PASS |
| Gói JS khởi động & chỉ mục tìm kiếm (`App.tsx`, `scripts/validate_content.py`) | Medium | Mọi route phụ nạp tĩnh vào `index` bundle (`347.56 kB`); `search-index.json` nặng `1.64 MB` do lập chỉ mục cả code block, lệnh LaTeX và từ lặp | Chuyển route phụ sang `React.lazy` + `Suspense`; lược fenced code block, lệnh LaTeX và khử trùng lặp token trong `normalizedText` | `index-*.js` còn `289.65 kB` (`84.87 kB` gzip); `search-index-*.js` còn `373.40 kB` (`126.73 kB` gzip); Home Lighthouse Perf `99` |
| 7 cảnh báo ESLint `react-hooks/exhaustive-deps` | Low | 7 cảnh báo hook phụ thuộc hằng số cục bộ trong các playground TSX | Đưa các mảng hằng số dữ liệu mẫu ra ngoài component | `npm run lint`: `0` lỗi, `0` cảnh báo |

### 3.2. Notebook execution & phân bố trắc nghiệm toàn hệ thống

| Hạng mục / Tệp | Mức độ | Bằng chứng trước kiểm toán | Cách sửa đã áp dụng | Kiểm chứng |
|---|---|---|---|---|
| 82/82 Notebook mất toàn bộ hình vẽ & rò rỉ đường dẫn (`scripts/verify_notebooks.py`, `ml-11.ipynb`, 82 `.ipynb`) | High | `verify_notebooks.py` đặt `MPLBACKEND="Agg"` và notebook gọi `plt.close(fig)` mà không gọi `plt.show()`, khiến 82/82 `.ipynb` tải về có 0 ảnh biểu đồ; `ml-11.ipynb` lưu sẵn stderr chứa đường dẫn Windows cục bộ | Gỡ `MPLBACKEND` khỏi `verify_notebooks.py` và các file mẫu; thêm `plt.show()` trước `plt.close()` trong 82 notebook; Việt hóa tiêu đề cell và sửa `b_grid` của `ml-11.ipynb` | `verify_notebooks.py` 82/82 PASS; kiểm tra lại toàn bộ 82 `.ipynb`: `81/82` có `image/png`, `0` stderr, max `315.0 KB` |
| Thiên lệch vị trí đáp án quiz & đề môn (`exercises/*/*.json`, `exercises/assessments/*.json`) | High | Trước kiểm toán: ML `72/78` câu chọn 1 đáp án nằm ở vị trí `0`, DL `53/60`, CV `48/48`, NLP `34/40`; `23/27` câu nhiều đáp án ở `[0,1,2]` | Chạy hoán vị phân tầng tất định theo `sha256` trên 338 câu hỏi (giữ nguyên tập chuỗi đáp án đúng) | Tỉ lệ tối đa mỗi vị trí `0..3` giảm còn `25.0%..30.0%` trên mọi môn và đề tổng hợp; kiểm định bằng test tự động |

### 3.3. Tính nhất quán chương trình & Tài liệu tra cứu (`curriculum.json`, `docs/`, `content/references/`)

| Hạng mục / Tệp | Mức độ | Bằng chứng trước kiểm toán | Cách sửa đã áp dụng | Kiểm chứng |
|---|---|---|---|---|
| Phụ thuộc chéo & đếm `mandatoryCount` (`content/curriculum.json`, `.md`) | High | `cv-03` (Bài 3 CV) đòi hỏi tiên quyết `dl-14` (Bài 14 DL); `ml-04, ml-12, ml-14, ml-19, ml-20, ml-25` đặt `isSupplementary: true` mâu thuẫn với `mandatoryCount: 26`; thiếu nhiều cạnh tiên quyết giữa Foundations/ML/DL/NLP | Gỡ `dl-14` khỏi `cv-03`; đổi `isSupplementary: false` cho cả 6 bài ML; bổ sung đầy đủ cạnh tiên quyết trong `curriculum.json` và frontmatter `.md` | `curriculum-and-search.test.ts` + `validate_content.py` PASS |
| Sai lệch công thức, code giả & thiếu thuật ngữ (`formulas.json`, `algorithms.json`, `glossary.json`, `islp-supplementary.json`) | High | `f-skipgram` dùng chung ký hiệu vector `v`; `f-l1-l2` viết `MSE` nhưng thiếu hệ số `1/2` (hoặc ghi sai đạo hàm); `f-adam` thiếu biểu thức EMA; `lightgbm`/`catboost` ghi chữ thay công thức; `unet`/`vit` chỉ có comment; thiếu 6 thuật ngữ trong `TERMINOLOGY.md`; `islp-supplementary.json` chưa bọc LaTeX cho alpha/beta | Sửa toàn bộ công thức và thêm code PyTorch thực tế cho U-Net/ViT; bổ sung 6 thuật ngữ (`g-156..161`, glossary tăng từ 155 lên 161); bọc `$...$` ở ISLP | `validate_content.py` + `validate_math.mjs` + `lint_vietnamese.py` PASS |
| Sai lệch giấy phép giữa README và `CONTENT_LICENSE.md` | Medium | `CONTENT_LICENSE.md` ghi **CC BY 4.0**, nhưng `README.md`, `README.en.md` và `FINAL_RELEASE_REPORT.md` ghi nhầm **CC BY-SA 4.0**; `README.md` ghi 4 chủ đề ISLP (thực tế 5), 155 glossary (hiện 161) và `nbconvert` thay vì `nbformat`/`nbclient` | Cập nhật đồng nhất **CC BY 4.0** và thông số chính xác trong `README.md`, `README.en.md`, `docs/guides/PYTHON_SETUP.md`, `FINAL_RELEASE_REPORT.md` | Rà soát đối chiếu tệp pháp lý & lint PASS |

### 3.4. Kiểm toán học thuật, code mẫu và bài tập theo từng môn

| Môn / Bài liên quan | Mức độ | Lỗi phát hiện & bằng chứng | Cách sửa đã áp dụng | Kiểm chứng |
|---|---|---|---|---|
| **Foundations** (`fnd-01`..`08`, `fnd-07.svg`, `foundations.json`) | High | `fnd-03` điền khuyết trung bình trực tiếp lên biến mục tiêu `y` (`score`) và bài tập chép nguyên schema sinh viên; `fnd-05` dùng nhầm tên `residual` cho `\hat{y}-y` và `np.round(grad, 6)` trong hàm gradient làm sai lệch độ chính xác sai phân; `fnd-06` kiểm tra điều kiện vượt qua được `NaN`; `fnd-07` phát biểu sai giữa lồi chặt và lồi mạnh; `fnd-08` vẽ boxplot trộn đơn vị và lỗi `col_x == col_y` | `fnd-03` loại bỏ hàng thiếu mục tiêu (`dropna`) và thay bài tập thành dự đoán giá nhà `prepare_housing_features`; tách khái niệm `sai số dự đoán` trong `fnd-05` (`rel_err = 3.28e-12`); sửa guard `NaN` ở `fnd-06`; sửa lý thuyết lồi mạnh và sơ đồ `fnd-07.svg`; sửa boxplot cùng đơn vị ở `fnd-08` | 8/8 script `.py`, 8/8 notebook `.ipynb`, 8/8 solution và `pytest test_fnd03/06/08` PASS |
| **Machine Learning** (`ml-01`..`26`, `machine-learning.json`) | High | `ml-08` cho phép `alpha=0` gây chia 0/NaN; `ml-11` không kiểm tra nhãn `{0, 1}` trước khi ép `int64`; `ml-16.ipynb` dùng tập `test` để chọn regularization path; `ml-17` chưa gộp điểm đồng hạng trong PR-AUC trên notebook; `ml-26` tính target encoding trên toàn tập `train` thay vì OOF 5-fold; `ml-assess-38` tổng trị riêng không khớp số chiều 4D chuẩn hóa | Cấm `alpha <= 0` ở `ml-08`; kiểm tra `(y == 0) \| (y == 1)` ở `ml-11`; tách `train/val` cho `ml-16.ipynb`; thêm OOF 5-fold vào `FraudFeatureEngineer` ở `ml-26` và cập nhật số liệu OOF/Test thật (`PR-AUC=0.3806, Savings=$1,310`); sửa `ml-assess-38` | 26/26 script `.py`, 26/26 notebook `.ipynb` (`0` stderr), `pytest test_ml08_and_ml11` PASS |
| **Deep Learning** (`dl-01`..`20`, `deep-learning.json`) | High | `dl-02` chia 0 khi vẽ ranh giới dọc; `dl-04` thiếu đạo hàm GELU/Softmax Jacobian; `dl-11` không chặn `bool` làm `int`; `dl-12` bỏ qua kiểm tra `mask.shape` khi `training=False`; `dl-13` gọi `eval()` trước `train()` làm nhiễm running stats; `dl-16` chiếu vector chưa chuẩn hóa; `dl-17` thiếu `bias_z=1.0` cho GRU; `dl-20` chưa lưu best validation checkpoint cho `BaselineMLP` và đặt `nn.ReLU(inplace=True)` | Chuẩn hóa đủ các hàm/lớp toán học, guard biên đầu vào, đồng bộ RNG và lưu best validation checkpoint công bằng giữa `BaselineMLP` (`95.19%`) và `MiniResNet` (`98.52%`) ở `dl-20`; thống nhất thuật ngữ `neuron` và `phần dư` | 20/20 script `.py`, 20/20 notebook `.ipynb`, `pytest test_dl11_dl12_dl14` PASS |
| **Computer Vision** (`cv-01`..`16`, `computer-vision.json`) | High | `cv-02` phát sinh `RuntimeWarning` chia 0 ở pixel đen trong `rgb_to_hsv_uint8`; `cv-03` ghi nhầm công thức unsharp mask ($\alpha=1$ thay vì $4$); `cv-04` dùng ký hiệu tích chập cho tương quan chéo; `cv-07` chỉ kiểm tra thẳng hàng bằng singular value nhỏ mà không kiểm tra `det(H_norm)` cho 4 điểm thẳng hàng; `cv-10` sót `BatchNorm(affine=False)` khi đóng băng; `cv-11` clamp trước khi kiểm tra hộp đảo ngược; `cv-12` chấm trùng GT đã khớp khi tính mAP và bơm trùng giả; `cv-13.ipynb` thiếu `TinyDETR`; `cv-14` chia 0 khi `eps=0.0`; `cv-15` ghi sai độ phức tạp MHSA | Khắc phục toàn bộ các lỗi thuật toán, biên và ổn định số học; bổ sung `TinyDETR` + `detr_bipartite_match` vào `cv-13.ipynb`; cập nhật benchmark khách quan hơn ở `cv-12`; thống nhất thuật ngữ `vùng cảm thụ`, `phân vùng`, `điểm ngoại lai` | 16/16 script `.py`, 16/16 notebook `.ipynb`, `pytest test_cv02/07/10/11/12/14` PASS |
| **NLP** (`nlp-01`..`12`, `natural-language-processing.json`) | High | `nlp-03` thiếu guard vocab rỗng; `nlp-05` sigmoid tràn số ở `np.where`; `nlp-07` dùng `topk` không mask `PAD_ID`; `nlp-10` để lộ cặp từ kiểm tra `cloze_probes` vào tập huấn luyện và lộ vocab qua `val`; `nlp-11`/`nlp-12` chưa có validation sweep tách biệt cho siêu tham số `gamma`/`alpha`; `nlp-12` giới hạn cứng `max_ngram=4` làm cụm 5 âm tiết `"xử lý ngôn ngữ tự nhiên"` không bao giờ khớp được | Tách holdout triệt để trong `nlp-10` (BERT `0.8750` vs GPT `0.0625`); bổ sung tập validation chọn `gamma*`/`alpha*` ở `nlp-11`/`nlp-12`; đặt `max_ngram=None` tự tính theo độ dài cụm từ dài nhất trong từ điển; loại bỏ giá trị magic `-1e9` thay bằng `float("-inf")` | 12/12 script `.py`, 12/12 notebook `.ipynb`, `pytest test_nlp12` PASS |

### 3.5. Kiểm toán 25 Interactive Playgrounds (`src/visualizations/`)

| Playground / Tệp | Mức độ | Vấn đề trước kiểm toán | Cách sửa & Kiểm chứng |
|---|---|---|---|
| `VectorLab` & `GaussianHistogram` (`foundations.ts`) | Medium | Thiếu bảo vệ vector không khi tính cos/góc; phương sai mẫu chưa dùng hiệu chỉnh `ddof=1` | Trả `isZeroVector=true` (`null` góc/cos); đổi sang `n - 1`; thêm test trong `playground-math.test.ts` |
| `GradientDescentLab` (`foundations.ts`) | Low | Khó nhận biết khi học quá lớn gây phân kỳ | Bổ sung cờ `diverged` kèm cảnh báo trực quan trên biểu đồ |
| `PolynomialOverfittingLab` (`MLPlaygrounds.tsx`) | High | Dữ liệu mô phỏng cũ chưa thể hiện đúng đường cong chữ U (underfitting -> sweet spot -> overfitting) | Dùng đường cong lỗi kiểm chứng được: `deg 1..7`, `valMse` nhỏ nhất tại `deg=2` (`0.00085`) và tăng vọt tại `deg=7` (`0.14425`) |
| `SvmMarginLab` (`ml.ts`, `MLPlaygrounds.tsx`) | High | Trước đây mô phỏng gần đúng thay vì giải bài toán đối ngẫu SVM thực thụ | Viết bộ giải SMO 2D thật (`solveSvm2D`) hỗ trợ nhân Linear và RBF, đối chiếu margin width và accuracy với `sklearn.svm.SVC` qua `playground_reference.json` |
| `RocPrLab`, `KMeansClusteringLab`, `DbscanLab` (`ml.ts`, `MLPlaygrounds.tsx`) | Medium | Thiếu vẽ đường cong PR song song ROC; K-Means Step 0 tính lệch inertia; DBSCAN chưa có fixture đối chiếu scikit-learn | Tích hợp `computeRocPrCurves` (khớp `roc_auc_score` và `average_precision_score`), đồng bộ inertia bước 0 qua `computeKMeansInertia` và kiểm chứng `runDbscan2D` khớp `sklearn.cluster.DBSCAN` |
| `ConvPoolingLab`, `BpeTokenizerLab`, `BackpropStepperLab` (`dl_cv_nlp.ts`, `DL_CV_NLP_Playgrounds.tsx`) | High | Kernel Sobel dùng hệ số chưa chuẩn; thiếu Pooling 2x2 thật; BPE chỉ chạy 1 từ đơn lẻ thay vì học quy tắc gộp trên kho từ; Backprop cập nhật tuần tự sai đồng thời | Bổ sung `pool2dValid` Max/Avg 2x2 khớp PyTorch `F.conv2d`/`F.max_pool2d`/`F.avg_pool2d`, triển khai `trainCorpusBpe` + `applyBpeMerges` khớp Python reference và cập nhật đồng thời `w, b` |

---

## 4. Ma trận kết quả kiểm chứng cuối cùng

| Cổng kiểm tra | Lệnh thực thi | Kết quả quan sát thực tế |
|---|---|---|
| 1. Lint văn phong tiếng Việt | `.venv\Scripts\python.exe scripts/lint_vietnamese.py` (+ kiểm tra riêng `FINAL_EDUCATIONAL_AUDIT.md`) | PASS (`0` vi phạm) |
| 2. Thực thi 82 code mẫu Python | `.venv\Scripts\python.exe scripts/verify_examples.py` | PASS (`82/82` ví dụ đạt) |
| 3. Thực thi 82 Jupyter Notebook | `.venv\Scripts\python.exe scripts/verify_notebooks.py` | PASS (`82/82` notebook chạy sạch; `81/82` nhúng ảnh PNG; `0` stderr; max `315.0 KB`) |
| 4. Kiểm tra cấu trúc nội dung & search index | `.venv\Scripts\python.exe scripts/validate_content.py` | PASS (`82/82` bài, `327` quiz, `82` exercise, `161` glossary, `21` thuật toán, `45` công thức; `search-index.json`: `393.6 KB`) |
| 5. Kiểm tra parser KaTeX mở rộng | `node scripts/validate_math.mjs` | PASS (`0` lỗi trên `13.620` lượt biểu thức / `7.535` duy nhất / `778` display duy nhất) |
| 6. Pytest thuật toán & hồi quy Python | `.venv\Scripts\python.exe -m pytest tests/python` | PASS (`17 passed` gồm 9 test chuẩn thư viện và 8 test hồi quy các lỗi đã sửa) |
| 7. TypeScript, ESLint, Vitest & Build | `npm run typecheck`, `npm run lint`, `npm run test:unit`, `npm run build` | PASS (`0` lỗi TS, `0` lỗi & `0` cảnh báo ESLint, `21 passed` Vitest trên 5 tệp, `dist` = `17.30 MB`, `index` JS = `289.65 kB` / `84.87 kB` gzip) |
| 8. Build đường dẫn GitHub Pages | `GITHUB_PAGES=true npm run build` | PASS (tạo asset URL `/LearnAIWithTung/assets/...`; đã build lại `/` ngay sau kiểm tra) |
| 9. Cài đặt sạch trong thư mục cô lập | `npm ci; typecheck; lint; test:unit; build` tại `%TEMP%\learnai-fresh-verify` | PASS (`21 passed`, build `4.14s`) |
| 10. Playwright E2E toàn hệ thống | `npx playwright test --reporter=list` (cổng `5702`) | PASS (`2/2` tests: quy trình học, download HTTP 200, TOC, reset playground, review queue, backup export/reject/reset/restore, 4 viewport, `82/82` route với `0` lỗi JS và `0` ảnh hỏng) |
| 11. Lighthouse CLI Audit | Chạy trực tiếp trên preview cổng `5701` bằng Chromium | Home (`/`): Perf `99`, A11y `95`, BP `100`, SEO `91` (`FCP 0.9s`, `LCP 0.9s`, `TBT 90ms`, `CLS 0`). Bài `ml-03`: Perf `66`, A11y `97`, BP `100`, SEO `92` (`FCP 0.9s`, `LCP 3.7s`, `TBT 1,230ms`, `CLS 0`) |
| 12. Vòng đời `run_demo.py` & vệ sinh Git | `run_demo.py --no-open` -> `--status` -> `--stop`; `check_git_hygiene.py` | PASS (cổng `5700` phục vụ HTTP 200 và dừng sạch sẽ; `0` tệp tạm/secret bị theo dõi) |

---

## 5. Hạn chế còn lại và những điểm bạn nên tự kiểm tra

1. **Tải CPU trên bài học dày công thức (`Lighthouse Perf 66` ở `ml-03`):** Trong mô phỏng thiết bị di động chậm của Lighthouse, trang có hàng trăm công thức KaTeX như `ml-03` tốn khoảng `1.230 ms` TBT để render đồng bộ toàn bộ Markdown + KaTeX một lần. Hiện trạng chưa tái kiến trúc sang render phân trang/ảo hóa từng đoạn để giữ nguyên trải nghiệm đọc liền mạch và tìm kiếm tại chỗ bằng Ctrl+F trên trình duyệt máy tính.
2. **`npm audit` báo 7 cảnh báo nền:** Gồm `4 low` từ chuỗi `katex`/`rehype-katex`/`remark-math` (chủ yếu liên quan `trust: true`, nhưng ứng dụng luôn chạy với `trust: false` trên nội dung tĩnh đáng tin cậy) và `1 moderate` + `2 critical` chỉ nằm ở `devDependencies` (`vitest`, `@vitest/mocker`, `tinypool`, yêu cầu nâng major lên Vitest v4 để tắt cảnh báo và không đi vào gói production `dist/`).
3. **Dữ liệu tổng hợp quy mô CPU:** Để mọi `.py` và `.ipynb` chạy dưới vài chục giây không cần GPU hay tải bộ dữ liệu hàng trăm MB, nhiều bài dùng dữ liệu tổng hợp có chủ đích (có chú thích minh bạch trong bài).
4. **Cần tự kiểm tra thủ công trước khi đẩy công khai:**
   - Chạy `python scripts/run_demo.py` trên máy bạn để mở thử vài bài trọng điểm (`fnd-03`, `ml-15`, `ml-26`, `dl-20`, `cv-12`, `nlp-12`), kéo thanh trượt các playground (`SVM`, `ROC/PR`, `Conv/Pool`, `BPE`) và kiểm tra hiển thị công thức trong quiz/bài tập/tra cứu thuật toán.
   - Mở thử một vài `.ipynb` tải về từ trang web (như `ml-23.ipynb` hoặc `cv-04.ipynb`) trong VS Code hoặc Google Colab để xác nhận biểu đồ hiển thị sẵn đẹp mắt.
   - Khi hài lòng, chủ động chạy `git push -u origin main` và bật GitHub Pages bằng GitHub Actions theo hướng dẫn trong `FINAL_RELEASE_REPORT.md`.
