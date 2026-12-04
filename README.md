# Học AI cùng Tùng (LearnAIWithTung)

> **Hiểu ý tưởng, đọc code, tự thực hành.**

Một nền tảng web học tập tĩnh, mã nguồn mở bằng tiếng Việt dành cho sinh viên Công nghệ thông tin và người tự học nghiêm túc các lĩnh vực **Foundations**, **Machine Learning**, **Deep Learning**, **Computer Vision** và **Natural Language Processing**. Toàn bộ 82 bài giảng, 82 ví dụ Python chạy kiểm chứng trên CPU, 82 Jupyter notebook thực thi tuần tự, 25 công cụ mô phỏng tương tác, 327 câu quiz, 82 bài tập thực hành có lời giải và 5 bài kiểm tra tổng hợp theo môn được đóng gói sẵn để bạn mở lên và học liền mạch từ bài đầu tiên đến bài cuối cùng.

---

## 1. Giới thiệu dự án và mục tiêu

**LearnAIWithTung (Học AI cùng Tùng)** được xây dựng theo triết lý *"Nội dung học là sản phẩm chính; website là phương tiện giúp người học tiếp cận nội dung mạch lạc hơn"*. Dự án giải quyết vấn đề phổ biến khi tự học AI: tài liệu tiếng Anh phân mảnh, công thức thiếu trực giác hình học, và code minh họa không tái lập được trên máy cá nhân.

Mỗi bài học trong hệ thống được tổ chức theo cấu trúc 3 tầng nhận thức để giảm quá tải khi tự học:
- **Hiểu nhanh (chế độ mặc định, 3 đến 5 phút):** Mở đầu trực diện để trả lời 6 câu hỏi cốt lõi (đây là gì, dùng làm gì, cơ chế hoạt động, công thức trọng tâm nhất nếu cần, khi nào nên dùng, ví dụ đơn giản nhất), đi kèm sơ đồ SVG trực quan và mục **Kiến thức cần nhớ** (3 đến 5 ý ngắn gọn phục vụ ôn thi và phỏng vấn).
- **Nắm vững (chọn mở theo nhu cầu, 10 đến 15 phút):** Cơ chế hoạt động chi tiết, ví dụ tính tay từng bước, bảng đối chiếu biến thể, lỗi thường gặp và đoạn code Python cốt lõi.
- **Đào sâu (mặc định thu gọn):** Chứng minh toán học, điều kiện hội tụ, trường hợp biên và tài liệu tham khảo học thuật.
- **Thực hành đồng bộ:** Code mẫu Python chạy được hoàn toàn trên CPU (`examples/<course>/<id>.py`, mặc định mở sẵn snippet cốt lõi kèm đầu ra SHA-256), Jupyter Notebook (`notebooks/<course>/<id>.ipynb`), 25 công cụ mô phỏng tương tác kèm gợi ý `Cần quan sát gì?`, câu hỏi trắc nghiệm và bài tập lập trình có lời giải.

Nền tảng hoạt động 100% tĩnh trên trình duyệt: không yêu cầu API key, không cần GPU, không cần backend hay cơ sở dữ liệu máy chủ.

---

## 2. Đối tượng người học phù hợp

- Sinh viên ngành Công nghệ thông tin, Khoa học máy tính hoặc Kỹ thuật phần mềm muốn học có hệ thống từ nền tảng toán đến các mô hình Deep Learning, Computer Vision và NLP hiện đại.
- Lập trình viên chuyển hướng sang AI/ML cần nắm vững bản chất toán học, giả định mô hình, cách cài đặt thuật toán từ đầu bằng NumPy/PyTorch trước khi dùng thư viện cấp cao.
- Người tự học cần một lộ trình khép kín có sẵn quiz, bài tập tự kiểm tra, từ điển thuật ngữ và công cụ theo dõi tiến độ cục bộ.

---

## 3. Toàn cảnh chương trình 5 môn học

Chương trình gồm **5 môn học bắt buộc** với **82 bài giảng** phân thành 3 tầng (`Hiểu nhanh` mặc định, `Nắm vững`, `Đào sâu`), **327 câu quiz bài học**, **82 bài tập tự thực hành**, **5 bài kiểm tra tổng hợp theo môn (138 câu hỏi)**, **25 công cụ tương tác trực quan**, **161 thuật ngữ glossary**, **21 hồ sơ thuật toán** và **45 công thức trọng tâm**.

| Mã môn | Tên môn học | Số bài học | Bài kiểm tra cuối môn | Playground tương tác | Trạng thái |
|---|---|---|---|---|---|
| `foundations` | Course 00: Toán và Python nền tảng (`fnd-01` đến `fnd-08`) | 8 | 16 câu | 4 | Hoàn thành & kiểm chứng |
| `machine-learning` | Course 01: Machine Learning (`ml-01` đến `ml-26`, kèm bổ sung ISLP) | 26 | 42 câu | 12 | Hoàn thành & kiểm chứng |
| `deep-learning` | Course 02: Deep Learning (`dl-01` đến `dl-20`) | 20 | 32 câu | 5 | Hoàn thành & kiểm chứng |
| `computer-vision` | Course 03: Computer Vision (`cv-01` đến `cv-16`) | 16 | 26 câu | 2 | Hoàn thành & kiểm chứng |
| `natural-language-processing` | Course 04: Natural Language Processing (`nlp-01` đến `nlp-12`) | 12 | 22 câu | 2 | Hoàn thành & kiểm chứng |
| **Tổng cộng** | **5 môn học hoàn chỉnh** | **82** | **138 câu** | **25** | **82/82 VERIFIED** |

---

## 4. Lộ trình tự học khuyến nghị

1. Bắt đầu từ **Course 00 (`fnd-01`)** để chuẩn hóa thao tác NumPy, Pandas, Đại số tuyến tính, Giải tích ma trận, Xác suất thống kê, Tối ưu hóa Gradient Descent và trực quan hóa dữ liệu.
2. Học tuần tự **Course 01 (`ml-01` đến `ml-26`)**: đi từ học có giám sát (Hồi quy, Phân loại, Cây quyết định, Random Forest, Gradient Boosting, SVM), kỹ thuật đánh giá và tránh rò rỉ dữ liệu đến học không giám sát (K-Means, DBSCAN, PCA, phát hiện bất thường) và quy trình học máy hoàn chỉnh. Có thể tham khảo thêm 5 chủ đề bổ sung từ giáo trình ISLP tích hợp trong môn học.
3. Chuyển sang **Course 02 (`dl-01` đến `dl-20`)**: từ Perceptron, MLP, lan truyền ngược, PyTorch Autograd, các bộ tối ưu Adam/AdamW, chuẩn hóa BatchNorm/LayerNorm đến CNN, ResNet, RNN/LSTM/GRU, Self-Attention và kiến trúc Transformer.
4. Tiếp nối với **Course 03 (`cv-01` đến `cv-16`)**: xử lý ảnh số, lọc không gian, phát hiện biên Canny, biến đổi hình học và Homography, từ LeNet/VGG/ResNet đến Object Detection (IoU, NMS, mAP, YOLO/DETR), Semantic Segmentation (U-Net), Vision Transformer và bài toán phân loại/nhận diện ảnh thực tế.
5. Hoàn thiện với **Course 04 (`nlp-01` đến `nlp-12`)**: chuẩn hóa Unicode tiếng Việt, Bag-of-Words, TF-IDF, N-gram, Word2Vec, POS/NER, Seq2Seq, cơ chế Attention trong dịch máy, Subword Tokenization (BPE/WordPiece), BERT/GPT, tinh chỉnh tham số hiệu quả LoRA và bài toán phân loại ý định/trích xuất thực thể tiếng Việt.

Hướng dẫn phương pháp học chi tiết được trình bày trong [HOW_TO_LEARN.md](docs/guides/HOW_TO_LEARN.md).

---

## 5. Khởi chạy nhanh bằng một lệnh

Repository cung cấp script `scripts/run_demo.py` giúp bạn khởi chạy giao diện học tập ngay trên máy cá nhân chỉ với một lệnh, tự động kiểm tra bản build tĩnh mới nhất và mở trình duyệt mặc định:

```powershell
# Khởi chạy bản production tĩnh và mở trình duyệt tại http://localhost:5700
python scripts/run_demo.py
```

Các tùy chọn quản lý vòng đời demo server:

```powershell
# Khởi chạy nhưng không tự mở tab trình duyệt
python scripts/run_demo.py --no-open

# Ép build lại frontend (npm run build) trước khi phục vụ
python scripts/run_demo.py --rebuild

# Chạy Vite dev server ở chế độ phát triển trên cổng 5700
python scripts/run_demo.py --dev

# Kiểm tra trạng thái server đang chạy (trả về JSON chi tiết)
python scripts/run_demo.py --status

# Dừng server đang chạy trên cổng 5700 một cách an toàn
python scripts/run_demo.py --stop
```

Quy ước cô lập cổng của dự án:
- Cổng demo và dev chuẩn: `5700` (`http://localhost:5700`, `strictPort: true`).
- Cổng preview thủ công: `5701`.
- Cổng kiểm thử Playwright E2E: `5702`.
- Script kiểm tra an toàn cổng đang bị chiếm trước khi khởi chạy, tránh ghi đè hoặc tắt nhầm tiến trình của ứng dụng khác.

---

## 6. Chạy phát triển giao diện và kiểm thử tự động

Yêu cầu hệ thống: Node.js >= 20, npm >= 10, Python >= 3.11.

```powershell
# 1. Cài đặt phụ thuộc JavaScript
npm install

# 2. Chạy dev server trên http://localhost:5700
npm run dev

# 3. Kiểm tra kiểu TypeScript, ESLint, unit test và build production
npm run typecheck
npm run lint
npm run test:unit
npm run build

# 4. Chạy kiểm thử đầu cuối Playwright (tất cả 82 bài học và đa kích thước màn hình)
npx playwright test --reporter=list
```

---

## 7. Thiết lập môi trường Python cho code mẫu và notebook

Mọi ví dụ Python đều được thiết kế chạy nhanh trên CPU, không phụ thuộc GPU hay tải dữ liệu nặng từ Internet. Chi tiết xem thêm tại [PYTHON_SETUP.md](docs/guides/PYTHON_SETUP.md).

```powershell
# Tạo môi trường ảo cục bộ .venv và cài thư viện
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Chạy thử một ví dụ bài học
.venv\Scripts\python.exe examples/machine-learning/ml-03.py
```

Để mở notebook cục bộ (cài thêm `jupyterlab` nếu môi trường chỉ mới cài `requirements.txt`):

```powershell
.venv\Scripts\python.exe -m pip install jupyterlab
.venv\Scripts\python.exe -m jupyter lab notebooks/machine-learning/ml-03.ipynb
```

---

## 8. Sử dụng notebook trên Google Colab

Nếu bạn không muốn cài đặt Python trên máy cá nhân, bạn có thể mở trực tiếp các file `.ipynb` trong `notebooks/<course>/<id>.ipynb` bằng Google Colab sau khi repository được đẩy công khai lên GitHub, hoặc tải trực tiếp file `.ipynb` ngay trên trang bài học và upload lên Colab. Tham khảo hướng dẫn đầy đủ tại [COLAB_GUIDE.md](docs/guides/COLAB_GUIDE.md).

---

## 9. Cấu trúc thư mục repository

```text
LearnAIWithTung/
|-- content/                     # Curriculum JSON, 82 bài Markdown, glossary, references
|   |-- curriculum.json          # Nguồn sự thật duy nhất của 5 môn và 82 bài học
|   |-- foundations/ ... natural-language-processing/
|   |-- glossary/glossary.json   # 161 thuật ngữ AI song ngữ
|   +-- references/              # algorithms.json (21), formulas.json (45)
|-- examples/                    # 82 file Python CPU độc lập theo từng môn
|-- notebooks/                   # 82 Jupyter Notebook đã thực thi top-to-bottom
|-- exercises/                   # 82 bộ bài tập thực hành + 5 đề kiểm tra tổng hợp môn
|-- public/                      # Sơ đồ SVG bài học và bản sao tải về (.py, .ipynb)
|-- src/                         # Mã nguồn React 19 + TypeScript + Tailwind CSS + Dexie
|   |-- features/                # Reader, quiz, exercises, notes, search, backup, references
|   |-- visualizations/          # 25 interactive playgrounds và các hàm toán học thuần TS
|   |-- storage/                 # IndexedDB schema, repository tiến độ, backup JSON
|   +-- generated/               # Dữ liệu biên dịch bài học, ví dụ đã chạy và chỉ mục tìm kiếm
|-- scripts/                     # Các công cụ lint, verify examples/notebooks, validate math, run_demo
|-- tests/                       # Pytest (toán/thuật toán), Vitest (unit/integration), Playwright E2E
+-- docs/                        # Nghiên cứu giáo trình, quy chuẩn tiếng Việt, hướng dẫn và báo cáo
```

---

## 10. Quy trình kiểm chứng nội dung, toán học và thực thi code

Hệ thống tự động hóa 8 cổng kiểm tra chất lượng trước mỗi bản phát hành:

1. `.venv\Scripts\python.exe scripts/lint_vietnamese.py`: kiểm tra 0 em dash/en dash, 0 emoji, tiêu đề sentence-case tiếng Việt tự nhiên, không sáo ngữ.
2. `.venv\Scripts\python.exe scripts/verify_examples.py`: chạy thật 82/82 file `.py` trong `.venv` và ghi nhận `stdout` kèm SHA-256 vào `src/generated/examples/`.
3. `.venv\Scripts\python.exe scripts/verify_notebooks.py`: thực thi tuần tự 82/82 file `.ipynb` từ đầu đến cuối bằng `nbformat` và `nbclient` qua kernel `.venv` (timeout không bỏ sót cell).
4. `.venv\Scripts\python.exe scripts/validate_content.py`: xác nhận đủ 82 bài, cấu trúc quiz/exercise/glossary/references khớp `curriculum.json`.
5. `node scripts/validate_math.mjs`: biên dịch kiểm tra toàn bộ công thức toán học bằng parser KaTeX.
6. `.venv\Scripts\python.exe -m pytest tests/python`: kiểm thử đơn vị các thuật toán số học Python.
7. `npm run typecheck`, `npm run lint`, `npm run test:unit`, `npm run build`, `npx playwright test`: kiểm thử toàn bộ giao diện, logic chấm điểm, backup và 82 đường dẫn bài học.
8. `.venv\Scripts\python.exe scripts/check_git_hygiene.py`: đảm bảo không theo dõi bí mật, file tạm hay thư mục build/venv vào Git.

---

## 11. Cơ chế lưu tiến độ cục bộ và sao lưu JSON

Mọi dữ liệu học tập (trạng thái hoàn thành bài học, điểm quiz, bài tập đã làm, thời gian học chủ động, bookmark, ghi chú cá nhân, mức độ tự hiểu bài, danh sách cần ôn tập và cài đặt giao diện) được lưu hoàn toàn cục bộ trong **IndexedDB** của trình duyệt thông qua thư viện Dexie. Bạn có thể xuất toàn bộ tiến độ thành một tệp JSON để sao lưu hoặc chuyển sang máy tính khác tại mục **Sao lưu** (`#/backup`). Chi tiết xem [PROGRESS_BACKUP.md](docs/guides/PROGRESS_BACKUP.md).

---

## 12. Hình ảnh giao diện thực tế

Tất cả ảnh chụp màn hình dưới đây được tạo trực tiếp từ phiên bản build thực tế qua Playwright:

![Trang tổng quan LearnAIWithTung trên desktop](docs/screenshots/dashboard-desktop.png)

![Trang đọc bài ML-03 Hồi quy tuyến tính ở chế độ sáng](docs/screenshots/lesson-ml03.png)

![Trang đọc bài ở chế độ tối](docs/screenshots/lesson-dark.png)

![Thư viện tra cứu thuật toán](docs/screenshots/algorithms-ref.png)

![Giao diện đọc bài trên màn hình di động 390x844](docs/screenshots/mobile-reader.png)

---

## 13. Hướng dẫn triển khai tĩnh và GitHub Pages

Repository đi kèm workflow GitHub Actions [.github/workflows/deploy-pages.yml](.github/workflows/deploy-pages.yml) hỗ trợ tự động build (`GITHUB_PAGES=true`, `base: '/LearnAIWithTung/'`) và xuất bản lên GitHub Pages mỗi khi bạn push lên nhánh `main`. Hướng dẫn chi tiết từng bước nằm tại [DEPLOYMENT_GUIDE.md](docs/guides/DEPLOYMENT_GUIDE.md).

---

## 14. Nguồn học thuật tham khảo và ghi công

Chương trình giảng dạy được đối chiếu từ các giáo trình chuẩn mực và tài liệu chính thức của thư viện:
- *Mathematics for Machine Learning* (Deisenroth, Faisal, Ong)
- *An Introduction to Statistical Learning with Applications in Python* (James, Witten, Hastie, Tibshirani, Taylor)
- *Machine Learning cơ bản* (Vũ Hữu Tiệp) và tài liệu Scikit-learn
- *Dive into Deep Learning* & bản dịch tiếng Việt D2L, PyTorch Documentation, Stanford CS231n
- *Computer Vision: Algorithms and Applications* (Richard Szeliski) và OpenCV Documentation
- *Speech and Language Processing* (Jurafsky & Martin, 3rd ed. web draft) và Hugging Face NLP Course

Xem danh mục nguồn đầy đủ trong [SOURCE_REGISTRY.md](docs/research/SOURCE_REGISTRY.md) và thông tin ghi công tại [ATTRIBUTION.md](ATTRIBUTION.md).

---

## 15. Giấy phép mã nguồn và nội dung

- Mã nguồn phần mềm nền tảng: giấy phép **MIT** ([LICENSE](LICENSE)).
- Nội dung bài giảng, bài tập, sơ đồ và tài liệu tiếng Việt: giấy phép **CC BY 4.0** ([CONTENT_LICENSE.md](CONTENT_LICENSE.md)).
- Thông báo thư viện và tài liệu bên thứ ba: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## 16. Giới hạn hiện tại và định hướng mở rộng

- Code mẫu và notebook mặc định chạy trên dữ liệu tổng hợp vừa phải hoặc tập con tiêu chuẩn để đảm bảo mọi bài học đều chạy nhanh trên CPU cá nhân; khi huấn luyện mô hình quy mô lớn trên dữ liệu thực tế, người học có thể chuyển sang GPU trên Google Colab.
- Phiên bản v1.0 tập trung vào nền tảng vững chắc của 5 môn học cốt lõi (Foundations, ML, DL, CV, NLP). Các chủ đề chuyên sâu tiếp theo như Reinforcement Learning, Retrieval-Augmented Generation quy mô sản xuất hoặc MLOps phân tán có thể được mở rộng thành môn học mới theo đúng cấu trúc `content/curriculum.json`.
