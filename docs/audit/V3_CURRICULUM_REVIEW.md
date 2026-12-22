# Rà soát học liệu đợt V3

Tệp này do `scripts/v3_review.py` sinh ra từ `content/curriculum.json`, các bài đã dựng trong `src/generated/lessons`, kế hoạch `docs/audit/v3_plan.json` và trạng thái `docs/audit/v3_status.json`. Sửa hai tệp JSON rồi chạy lại script, đừng sửa tay tệp này.

Cột hiện trạng đo phần đọc chính: bỏ code, output, hình, công thức hiển thị, các khối gập (đào sâu, lời giải, gợi ý, đối chiếu giáo trình, nguồn) và mục Thực hành với code. Tiếng Việt đếm theo âm tiết, khoảng 200 âm tiết một phút. Mục tiêu V3: phần đọc chính dưới khoảng 700 âm tiết.

## Tổng hợp

| Môn | Số bài | Đã sửa | Giữ nguyên | Chưa sửa |
|---|---|---|---|---|
| AI căn bản | 8 | 8 | 0 | 0 |
| Python thực dụng | 4 | 0 | 0 | 4 |
| Data Science | 8 | 0 | 0 | 8 |
| ML cơ bản | 14 | 14 | 0 | 0 |
| Đánh giá mô hình | 3 | 1 | 0 | 2 |
| ML nâng cao | 5 | 0 | 0 | 5 |
| Unsupervised | 5 | 0 | 0 | 5 |
| Time Series & FinML | 4 | 0 | 0 | 4 |
| Xử lý ảnh | 52 | 0 | 52 | 0 |
| Deep Learning | 20 | 1 | 0 | 19 |
| Computer Vision | 17 | 0 | 0 | 17 |
| NLP | 12 | 0 | 0 | 12 |
| GenAI & LLM | 6 | 0 | 0 | 6 |
| LLM | 15 | 1 | 0 | 14 |
| Ứng dụng LLM | 15 | 1 | 0 | 14 |
| AI Agent | 11 | 0 | 0 | 11 |
| Agent Harness | 21 | 1 | 0 | 20 |
| Kaggle & Applied ML | 4 | 0 | 0 | 4 |
| MLOps & Deploy | 4 | 0 | 0 | 4 |
| Đọc & tái lập Paper | 3 | 0 | 0 | 3 |
| Tổng | 231 | 27 | 52 | 152 |

## AI căn bản (`ai-basics`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ai-01 | AI rộng nhất, ML học từ dữ liệu, DL là ML dùng mạng nơ-ron nhiều lớp | lecture, 495 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 (trước: lecture, 495 âm tiết, hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2) | rules-vs-learning; stack bốn vòng | Hàng trên người viết quy tắc, hàng dưới thuật toán rút ra quy tắc | Đã sửa. Trước: không có hình, chỉ sơ đồ bốn vòng. Đã làm: sơ đồ ai viết quy tắc: người hay thuật toán học, ngay sau tình huống lọc thư rác | Sơ đồ khái niệm, không có số liệu |
| ai-02 | Có nhãn thì học ánh xạ; không nhãn thì tìm cấu trúc | lecture, 469 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 469 âm tiết, hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2) | ai02-supervised, ai02-clusters | Hai hình cùng điểm: một bên có nhãn, một bên máy tự chia | Đã sửa. Trước: không có hình nào. Đã làm: cặp hình cùng 120 điểm: tô theo nhãn đỗ/trượt và theo 3 cụm K-Means; chú thích nêu cụm giữa lẫn 22 đỗ, 18 trượt | Dữ liệu tự sinh có seed, ghi rõ trong chú thích |
| ai-03 | Phân loại đoán nhãn, hồi quy đoán số | lecture, 476 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 476 âm tiết, hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2) | ai03-classification, ai03-regression | Trái là vùng màu theo nhãn, phải là đường và đoạn cam là sai số | Đã sửa. Trước: không có hình nào. Đã làm: cặp hình ranh giới phân loại và đường hồi quy có đoạn sai số | Dữ liệu tự sinh có seed, ghi rõ trong chú thích |
| ai-04 | Train để học, validation để chọn, test để báo cáo một lần | lecture, 462 âm tiết đọc chính (3 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 500 âm tiết, hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2) | ai04-split, ai04-kfold | Phần lớn để học, hai phần nhỏ để chọn và để đo | Đã sửa. Trước: bảng ba phần, không có hình. Đã làm: thanh chia 700/150/150 đúng tỉ lệ thay bảng; sơ đồ kiểm định chéo 5 phần | Sơ đồ, số mẫu là ví dụ |
| ai-05 | Mô hình phải tốt trên dữ liệu chưa gặp | lecture, 505 âm tiết đọc chính (3 phút), hình 1, mô phỏng 1, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 512 âm tiết, hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 2) | ai05-curve; sim knn-regions | Đường xanh luôn trên đường cam; khoảng cách lớn nhất ở K = 1 | Đã sửa. Trước: mô phỏng knn-regions và bảng ba giá trị K. Đã làm: đường độ chính xác trên dữ liệu đã học và trên 200 điểm mới cho mọi K lẻ, tính lại trên chính dữ liệu của mô phỏng và khớp bảng cũ (assert trong figlib/ai.py) | Dữ liệu mô phỏng 60 điểm |
| ai-06 | Accuracy đánh lừa khi lớp lệch; nhìn ma trận nhầm lẫn | lecture, 445 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 455 âm tiết, hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2) | ai06-confusion | Hai bảng cùng 95%, chỉ ô bắt được khác nhau | Đã sửa. Trước: bảng nhầm lẫn bằng chữ cho một mô hình. Đã làm: hình hai bảng nhầm lẫn cạnh nhau, cùng accuracy 95%, recall 0% và 80% | Số đếm là ví dụ của bài |
| ai-07 | Rò rỉ dữ liệu: đặc trưng chứa đáp án hoặc thông tin tương lai | lecture, 515 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 515 âm tiết, hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2) | ai07-timeline | Mọi thứ bên phải đường nét đứt là rò rỉ | Đã sửa. Trước: không có hình nào. Đã làm: dòng thời gian: thời điểm dự đoán ở tuần 4, cột nào sau đó là rò rỉ | Sơ đồ khái niệm |
| ai-08 | Mạng nơ-ron là phép nhân cộng xếp lớp; Transformer thêm attention | lecture, 425 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 (trước: lecture, 425 âm tiết, hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2) | ai08-neuron; pipeline mạng nhiều lớp | Mỗi cạnh nhân một trọng số, cộng b, qua ReLU | Đã sửa. Trước: nơ-ron tính tay chỉ bằng công thức. Đã làm: hình một nơ-ron mang đúng số của phép tính tay | Không có |

## Python thực dụng (`python-practical`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| fnd-01 | Đọc và viết được Python dùng trong code AI: hàm, list, dict, comprehension | classic, 1596 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ một dòng comprehension tách thành vòng lặp; bảng list và dict cạnh nhau với cùng dữ liệu |  | Chưa sửa |  |
| fnd-02 | NumPy tính cả mảng một lần thay cho vòng lặp; shape quyết định phép tính | classic, 1503 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Hình broadcasting: mảng 3x1 cộng 1x4 thành 3x4; biểu đồ thời gian vòng lặp và vector hóa đo thật |  | Chưa sửa |  |
| fnd-03 | pandas đọc bảng thành DataFrame; chọn, lọc, nhóm, nối bảng | classic, 1610 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Hình một bảng nhỏ trước và sau groupby; so sánh kích thước file CSV, JSON, Parquet đo thật |  | Chưa sửa |  |
| py-04 | Đọc traceback từ dưới lên, cô lập môi trường bằng venv | classic, 1578 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ đọc traceback có tô dòng gây lỗi; sơ đồ ba dự án với ba venv |  | Chưa sửa |  |

## Data Science (`data-science`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| fnd-08 | EDA: nhìn phân phối, quan hệ và dữ liệu thiếu trước khi dựng mô hình | classic, 1769 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Histogram, boxplot và scatter của cùng tập dữ liệu; một điểm ngoại lai được chỉ ra |  | Chưa sửa |  |
| ml-02 | Làm sạch, mã hóa, chuẩn hóa dữ liệu; chỉ fit trên tập train | classic, 1733 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ fit trên train rồi transform test; hình trước và sau chuẩn hóa |  | Chưa sửa |  |
| ml-21 | Đặc trưng tốt làm mô hình đơn giản đủ dùng; không đưa nhãn vào đặc trưng | classic, 1665 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Hai lớp không tách được bằng đường thẳng, thêm đặc trưng x^2 thì tách được |  | Chưa sửa |  |
| ds-04 | Mean, độ lệch chuẩn, tương quan và kiểm định đọc như thế nào | classic, 1986 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bốn tập dữ liệu cùng mean và tương quan nhưng hình khác nhau; hình tương quan dương, âm, bằng 0 |  | Chưa sửa |  |
| fnd-04 | Vector, ma trận và phép nhân ma trận là cách AI tổ chức dữ liệu và tham số | classic, 1680 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Mũi tên vector, phép cộng; ma trận biến đổi một hình vuông; tô hàng và cột khi nhân |  | Chưa sửa |  |
| fnd-05 | Đạo hàm là độ dốc cục bộ; gradient chỉ hướng tăng nhanh nhất; chain rule nối các bước | classic, 1594 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Tiếp tuyến trên đồ thị; contour với mũi tên gradient; chuỗi hai hàm với đạo hàm từng khâu |  | Chưa sửa |  |
| fnd-06 | Xác suất có điều kiện và Bayes: tỉ lệ nền thay đổi kết luận | classic, 1792 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Lưới 1000 người cho xét nghiệm dương tính; histogram mô phỏng rút mẫu |  | Chưa sửa |  |
| fnd-07 | Gradient descent đi từng bước ngược gradient; learning rate quyết định hội tụ | classic, 1671 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Đường đi trên contour với ba learning rate; đường loss theo vòng lặp |  | Chưa sửa |  |

## ML cơ bản (`ml-fundamentals`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ml-01 | Quy trình ML: bài toán, dữ liệu, baseline, đánh giá, lặp lại | lecture, 619 âm tiết đọc chính (4 phút), hình 2, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 (trước: classic, 1678 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | ml-task-cls/reg/clu, ml-baseline (scripts/figlib/ml.py); sơ đồ pipeline | Hình ba thanh: đoán luôn ở lại đúng 118 mà không bắt được ai | Đã sửa. Trước: classic: bảng bốn nhánh học máy, sơ đồ chung chung, bảng thư viện, quy trình sáu bước, kết quả kể lại bằng lời. Đã làm: ba hình từ hai bảng dữ liệu của khóa (nhãn rời đi, giá nhà, cụm KMeans của cùng 800 khách); tính tay baseline 118/160, luật viết tay chọn trước (122/160, bắt 5/42) và mô hình (129/160, bắt 21/42); quy trình thành sơ đồ năm bước; bảng cụm và học tăng cường vào Đào sâu | Luật viết tay chọn trước khi xem kết quả, không tinh chỉnh; điểm trên hình phân loại được lệch nhẹ theo chiều dọc (seed 1), có ghi trong chú thích |
| ml-03 | Hồi quy tuyến tính chọn đường thẳng có tổng bình phương phần dư nhỏ nhất | lecture, 650 âm tiết đọc chính (4 phút), hình 4, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 2341 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | linreg-fit, linreg-hand-01/009, linreg-pred-simple/multi, linreg-resid; playground linear-regression | Đường cam khớp nhất vì tổng bình phương đoạn đen nhỏ nhất | Đã sửa. Trước: classic, bảng thư viện sáu cột, chuỗi số kết quả dài, sơ đồ SVG chung chung. Đã làm: đường hồi quy trên 480 căn và phần dư của một căn; ba căn tính tay hai đường (tổng bình phương 5 và 1,5) và công thức OLS; MAE, RMSE, R² tính trên chính ba căn; đoán so với thật một cột và tám cột; biểu đồ phần dư chỉ ra căn biệt thự; hệ số, p-value và phương trình chuẩn gập vào Đào sâu | Bảng housing_prices.csv không ghi nguồn thị trường, bài nói rõ; số trên hình được assert với stdout của ml-03.py |
| ml-16 | Ridge và Lasso phạt trọng số lớn; Lasso đưa bớt hệ số về 0 | lecture, 676 âm tiết đọc chính (4 phút), hình 3, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1679 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | reg-path-ridge/lasso, reg-shrink, reg-collinear | Lasso đưa hẳn hệ số về 0, Ridge chỉ co lại | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, quy trình 6 bước, ba bảng số kể lại bằng lời. Đã làm: Đường hệ số của Ridge và Lasso theo alpha trên pipeline giá nhà (Lasso còn 10 cột ở alpha 0,05, chỉ còn diện tích ở 1,5); tính tay phép co với một hệ số (Ridge chia đôi, Lasso trừ 0,2, 0,1 thành 0); hai cột diện tích gần trùng, tổng hệ số luôn 2,13; nói rõ kiểm định chéo chọn alpha gần 0 trên bộ này | Bộ giá nhà là bảng luyện tập không rõ nguồn; trên bộ này phạt không giúp dự đoán, bài nói thẳng điều đó |
| ml-05 | Đa thức bậc cao khớp nhiễu; bias và variance | lecture, 543 âm tiết đọc chính (3 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1533 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | poly-degrees, poly-curve; playground polynomial-overfitting | Lỗi học giảm mãi, lỗi kiểm tra có đáy ở bậc 3 | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, bảng số bậc 1 đến 5 kể cả các số không ổn định. Đã làm: ba đường bậc 1, 2, 7 trên đúng dữ liệu của phòng thực hành; tính tay bậc 2; đếm số cột; đường lỗi kiểm định chéo theo bậc từ file ví dụ; Ridge giữ bậc 5; chỉ trích output bậc 1 đến 3 vì bậc 4, 5 không ổn định giữa các máy | Số bậc 4, 5 chỉ nêu bằng lời (hơn 150, hơn 200) vì nghiệm không phạt nhạy với làm tròn |
| ml-06 | Logistic regression cho xác suất qua sigmoid; ngưỡng biến xác suất thành nhãn | lecture, 612 âm tiết đọc chính (4 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1607 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | logit-sigmoid, logit-threshold; playground logistic-threshold | Hạ ngưỡng bắt thêm khách sắp rời, đổi lại nhiều cuộc gọi nhầm hơn | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, bảng số ngưỡng bảy dòng không có hình. Đã làm: sigmoid với một khách đi từ 25% lên 52% khi đổi hợp đồng (hiệu hai hệ số one-hot, sửa cách đọc 'so với 0'); tính tay odds; log loss tính tay; xác suất 160 khách kiểm tra với hai ngưỡng, bắt 21 và 31 trên 42; chọn ngưỡng trên OOF; lời giải quiz q1 thêm cách so hai loại hợp đồng | Ngưỡng 0,3 lấy từ file ví dụ (OOF trên tập học); số trên hình assert với stdout |
| ml-07 | KNN đoán nhãn bằng phiếu bầu của K điểm gần nhất; nhạy với K và thang đo | lecture, 701 âm tiết đọc chính (4 phút), hình 4, mô phỏng 2, sơ đồ 0, tự kiểm tra 3 (trước: lecture, 1678 âm tiết, hình 0, mô phỏng 3, sơ đồ 0, tự kiểm tra 4) | knn-vote, knn-regions-k1/k15, knn-scale-buoi/phut, knn-wine (scripts/figlib/ml.py); sim knn-explorer, knn-regions | Nhìn hình đầu: ba đường nối, hai ô vuông một chấm tròn, nên Trượt | Đã sửa. Trước: bảng khoảng cách sáu dòng và ba khối lý thuyết dài trước hình đầu tiên; không có hình tĩnh. Đã làm: hình bỏ phiếu ngay sau tình huống; cặp hình K = 1 và K = 15 với độ chính xác đo được; cặp hình đổi buổi sang phút; hình chuẩn hóa trên tập rượu vang lấy số từ file ví dụ; học lười, hồi quy và lời nguyền số chiều chuyển vào Đào sâu; 7 câu trắc nghiệm giữ nguyên ID, gập lại | Số đo vùng quyết định dựa trên dữ liệu mô phỏng 60 điểm, đã ghi rõ trong chú thích |
| ml-08 | Naive Bayes nhân xác suất từng đặc trưng theo giả định độc lập | lecture, 617 âm tiết đọc chính (4 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1641 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | nb-words, nb-gauss | Một từ chưa gặp ở nhãn khen kéo tỉ số xuống 0,04 lần | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, output có cột thời gian chạy (không lặp lại được). Đã làm: hệ số nhân của từng từ cho một bình luận mới, tính tay từ bảng đếm thật và assert bằng MultinomialNB; làm trơn và logarit; GaussianNB với hai đường chuẩn và tiên nghiệm; nói rõ bộ bình luận quá dễ nên không dùng để so mô hình | Không trích dòng có fit_ms vì đổi theo máy; bộ bình luận không dấu |
| ml-10 | Cây quyết định chia dữ liệu bằng các câu hỏi có hoặc không | lecture, 487 âm tiết đọc chính (3 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1593 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | tree-top, tree-depth; playground decision-tree-split | Cây tự do đúng 100% khi học nhưng 75% trên khách mới | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, cây in bằng export_text 40 dòng. Đã làm: hai tầng đầu của cây thật với số khách mỗi nút; Gini tính tay cho câu hỏi đầu (0,39 xuống 0,34); đường đúng trên dữ liệu học và khách mới theo độ sâu 1 tới 20, assert với bảng của file ví dụ; ccp_alpha và độ quan trọng gập vào Đào sâu | Cây hai tầng vẽ lại với min_samples_leaf=10, assert các ngưỡng chia khớp luật in ra của file ví dụ |
| ml-11 | Random forest lấy phiếu của nhiều cây học trên mẫu khác nhau | lecture, 530 âm tiết đọc chính (3 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1725 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | rf-trees, rf-ntrees; playground bagging-variance | Từng cây đúng 72 tới 84%, cả rừng 85% | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, ba bảng số không có hình. Đã làm: ba cây của cùng một rừng và phiếu của cả 200 cây trên dữ liệu của mô phỏng KNN; đường độ chính xác theo số cây; bootstrap tính tay (0,368); trung bình xác suất tính tay; phương sai theo tương quan trong Đào sâu; sửa lời hướng dẫn phòng thực hành bagging-variance (nó tính công thức, không vẽ đường dự đoán) | Hình dùng dữ liệu 2D tự sinh có seed; số trên dữ liệu nhà mạng lấy từ stdout |
| ml-15 | SVM chọn đường phân tách có lề rộng nhất; kernel cho ranh giới cong | lecture, 475 âm tiết đọc chính (3 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1607 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | svm-margin, svm-gamma-01/10; playground svm-margin-kernel | Chỉ hai điểm khoanh tròn quyết định ranh giới | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, ba bảng số. Đã làm: SVM tuyến tính trên tám điểm của phòng thực hành: hai vectơ hỗ trợ, lề bằng khoảng cách giữa chúng (1,64) tính tay và khớp với phòng thực hành; kernel RBF tính tay với gamma 0,1 và 10; hai hình gamma trên dữ liệu của bài KNN (86,5% và 68% trên điểm mới); chuẩn hóa trên dữ liệu ung thư vú | Hình gamma dùng dữ liệu 2D tự sinh có seed |
| ml-13 | Gradient boosting thêm từng cây nhỏ sửa phần dư của các cây trước | lecture, 502 âm tiết đọc chính (3 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1697 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | boost-stages, boost-lr | Mỗi cây chỉ sửa phần còn sai của các cây trước | Đã sửa. Trước: classic, lý thuyết dài, bảng thư viện, bốn bảng số không có hình. Đã làm: bốn giai đoạn boosting trên dữ liệu tự sinh có seed; hai vòng tính tay trên ba khách; phần dư là đạo hàm âm; sai số kiểm tra theo số cây cho ba tốc độ học, assert với bảng của file ví dụ; hàm sai số chống ngoại lai và boosting phân loại gập vào Đào sâu | Hình giai đoạn dùng dữ liệu tự sinh có seed |
| ml-04 | Gradient descent và các biến thể batch, mini-batch, momentum | lecture, 557 âm tiết đọc chính (3 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1595 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | gd-paths, gd-epochs (scripts/figlib/ml.py) | Hình đầu: cùng một lượt đọc, SGD đi ba bước và tới gần đích hơn | Đã sửa. Trước: classic: lý thuyết, công thức và ví dụ tay viết thành đoạn dài, kết quả kể lại bằng lời, không có hình. Đã làm: hình đường đi một epoch trên ba điểm y = 2x + 1 (Batch GD một bước, SGD ba bước) trên đường đồng mức MSE, khớp từng số với stdout; tính tay cả hai; hình MSE theo epoch của Batch, mini-batch, SGD trên 600 dòng; giới hạn tốc độ học 0,18 tính từ Hessian và chạy thử, chuẩn hóa và momentum vào Đào sâu | Dữ liệu 600 dòng là dữ liệu tự sinh có seed trong file ví dụ |
| ml-09 | LDA và QDA mô hình hóa mỗi lớp bằng một phân phối chuẩn | lecture, 505 âm tiết đọc chính (3 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1553 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | da-hand, da-regions-lda/qda (scripts/figlib/ml.py) | Hình đầu: B gần tâm xanh nhưng nằm ngoài vòng QDA | Đã sửa. Trước: classic: công thức ma trận dày đặc trước ví dụ, ví dụ tay viết thành đoạn, không có hình. Đã làm: hình mười điểm tính tay: đường LDA 2x1 + x2 = 11 (trung trực hai tâm) và vòng QDA quanh lớp chụm, điểm B gần lớp 0 mà QDA xếp lớp 1; tính tay cả hai; cặp hình vùng LDA và QDA trên kịch bản 2 (75% và 81,7%); kịch bản nhiều chiều thành câu tự kiểm tra; liên hệ Naive Bayes và logistic trong Đào sâu | Dữ liệu các kịch bản là dữ liệu tự sinh có seed trong file ví dụ; số của kịch bản nhiều chiều chỉ nêu trong lời, không trích khối output |
| ml-12 | AdaBoost tăng trọng số những điểm bị đoán sai | lecture, 580 âm tiết đọc chính (3 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1339 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | ada-moons-stump/ada50, ada-round-1/2/3/sum (scripts/figlib/ml.py) | Hình ba vòng: điểm vừa sai to dần và vòng sau phải đoán đúng nó | Đã sửa. Trước: classic: công thức và chứng minh hàm mất mát mũ trước ví dụ, ví dụ ba vòng viết thành đoạn, không có hình. Đã làm: cặp hình một gốc cây và 50 gốc cây trên hai mặt trăng (76,7% và 91,1%); bốn hình ba vòng tính tay với điểm to theo trọng số, điểm sai khoanh tròn và vùng bỏ phiếu cuối; tính tay ε, α, cập nhật trọng số và F; nhiễu nhãn thành câu tự kiểm tra và Đào sâu; hai quy ước α giải thích | Dữ liệu hai mặt trăng tự sinh bằng make_moons có seed |

## Đánh giá mô hình (`model-evaluation`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ml-17 | Metric phân loại và hồi quy; ngưỡng đổi precision và recall | lecture, 596 âm tiết đọc chính (4 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1914 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | eval-threshold, eval-roc, eval-pr (scripts/figlib/ml.py); playground confusion-matrix-metrics | Hình đầu: dời ngưỡng sang trái bắt thêm ô vuông cam nhưng kéo theo chấm xanh | Đã sửa. Trước: classic: bảng công thức mọi chỉ số, bảng thư viện, quy trình, bốn bảng số kể lại bằng lời; playground nằm cuối. Đã làm: hình 160 khách test theo xác suất với ngưỡng 0,5 và 0,175 (đếm được TP, FP, FN khớp stdout); tính tay precision, recall, F1 và chi phí 120 so với 60; cặp ROC và PR trên validation với hai điểm ngưỡng; playground confusion-matrix-metrics nhúng tại chỗ; MAE, RMSE, R² tính tay; hiệu chuẩn, F2 và Youden J vào Đào sâu | Giá lỗi 1 và 5 là giả định của file ví dụ; dữ liệu telecom_churn là bảng luyện tập |
| ml-18 | Chia train, validation, test; cross-validation luân phiên các fold | classic, 1807 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ 5 fold luân phiên; sơ đồ chia theo thời gian |  | Chưa sửa |  |
| ev-03 | Baseline trước, rồi chẩn đoán underfitting và overfitting | classic, 1845 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Learning curve train và validation; bảng lỗi theo nhóm dữ liệu |  | Chưa sửa |  |

## ML nâng cao (`ml-advanced`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ml-14 | Các thư viện boosting cho bảng dữ liệu và khi nào chọn cái nào | classic, 2074 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Biểu đồ điểm và thời gian huấn luyện đo thật của các thư viện trên cùng tập |  | Chưa sửa |  |
| mla-02 | Gộp nhiều mô hình: bagging, boosting, stacking | classic, 1977 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ ba cách gộp; lỗi từng mô hình so với mô hình gộp |  | Chưa sửa |  |
| ml-19 | Tìm siêu tham số có hệ thống thay vì đoán tay | classic, 1834 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Lưới tìm kiếm so với tìm ngẫu nhiên trên cùng không gian; đường điểm tốt nhất theo số lần thử |  | Chưa sửa |  |
| mla-04 | Giải thích mô hình: đặc trưng nào quan trọng, xác suất có đáng tin | classic, 1948 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Biểu đồ permutation importance; đường calibration trước và sau hiệu chỉnh |  | Chưa sửa |  |
| ml-20 | Dữ liệu mất cân bằng: accuracy đánh lừa, cần recall, PR và ngưỡng | classic, 1892 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ma trận nhầm lẫn của mô hình luôn đoán lớp đông; đường precision recall theo ngưỡng |  | Chưa sửa |  |

## Unsupervised (`unsupervised`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ml-22 | K-means lặp gán điểm vào tâm gần nhất rồi dời tâm | classic, 1798 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bốn khung trạng thái của K-means trên cùng dữ liệu; elbow theo K |  | Chưa sửa |  |
| ml-23 | DBSCAN tìm cụm theo mật độ, có điểm nhiễu; phân cụm phân cấp | classic, 1993 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Core, border, noise trên dữ liệu hình trăng; K-means thất bại cạnh DBSCAN |  | Chưa sửa |  |
| uns-03 | GMM gán xác suất thuộc cụm; đánh giá cụm khi không có nhãn | classic, 1941 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ellipse GMM và điểm tô theo xác suất; silhouette theo số cụm |  | Chưa sửa |  |
| ml-24 | PCA chiếu dữ liệu lên hướng có phương sai lớn nhất | classic, 1901 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Điểm 2D với hai hướng chính và hình chiếu; phương sai giữ lại theo số thành phần |  | Chưa sửa |  |
| ml-25 | Phát hiện bất thường: điểm khác xa phần đông | classic, 1787 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Isolation Forest tô điểm bất thường; histogram điểm số bất thường với ngưỡng |  | Chưa sửa |  |

## Time Series & FinML (`time-series-finance`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ts-01 | Đặc trưng trễ và trung bình trượt; kiểm định chuỗi thời gian không xáo trộn | classic, 1517 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Chuỗi thời gian với cột lag; sơ đồ walk-forward split |  | Chưa sửa |  |
| ts-02 | ARIMA, làm trơn hàm mũ và mô hình cây cho dự báo | classic, 1760 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Dự báo của từng mô hình trên cùng chuỗi, có khoảng tin cậy |  | Chưa sửa |  |
| ts-03 | Biến động thay đổi theo thời gian; GARCH và HMM nhận ra trạng thái | classic, 1797 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Lợi suất với biến động GARCH; chuỗi tô màu theo trạng thái HMM |  | Chưa sửa |  |
| ts-04 | Backtest đi tiến theo thời gian; tránh nhìn trộm tương lai | classic, 2031 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ walk-forward; đường lợi nhuận có và không có look-ahead bias |  | Chưa sửa |  |

## Xử lý ảnh (`image-processing`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| xla-15 | Xử lý ảnh là gì | lecture, 1444 âm tiết đọc chính (7 phút), hình 3, mô phỏng 0, sơ đồ 2, tự kiểm tra 3 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-16 | Ánh sáng và mắt người | lecture, 2181 âm tiết đọc chính (13 phút), hình 8, mô phỏng 0, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-17 | Cảm biến ảnh | lecture, 1150 âm tiết đọc chính (6 phút), hình 3, mô phỏng 0, sơ đồ 1, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-18 | Lấy mẫu và độ phân giải | lecture, 798 âm tiết đọc chính (4 phút), hình 2, mô phỏng 2, sơ đồ 3, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-19 | Lượng tử hóa và mức xám | lecture, 865 âm tiết đọc chính (5 phút), hình 3, mô phỏng 1, sơ đồ 1, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-20 | Pixel và ma trận ảnh | lecture, 869 âm tiết đọc chính (5 phút), hình 2, mô phỏng 0, sơ đồ 1, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-01 | Bài tập chương 2 | lecture, 948 âm tiết đọc chính (5 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 12 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-21 | Cửa sổ trượt: nhân rồi cộng | lecture, 1223 âm tiết đọc chính (7 phút), hình 1, mô phỏng 1, sơ đồ 3, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-04 | Cửa sổ đơn vị, đạo hàm và trung bình | lecture, 855 âm tiết đọc chính (4 phút), hình 3, mô phỏng 1, sơ đồ 2, tự kiểm tra 3 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-22 | Ảnh âm tính và luật số mũ | lecture, 875 âm tiết đọc chính (5 phút), hình 6, mô phỏng 1, sơ đồ 1, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-23 | Xói mòn và mở rộng | lecture, 1294 âm tiết đọc chính (7 phút), hình 3, mô phỏng 1, sơ đồ 4, tự kiểm tra 6 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-05 | Opening và closing | lecture, 1122 âm tiết đọc chính (7 phút), hình 4, mô phỏng 1, sơ đồ 3, tự kiểm tra 6 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-24 | Lược đồ xám | lecture, 698 âm tiết đọc chính (4 phút), hình 3, mô phỏng 1, sơ đồ 2, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-03 | Cân bằng lược đồ xám | lecture, 809 âm tiết đọc chính (5 phút), hình 5, mô phỏng 1, sơ đồ 2, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-06 | Biến đổi ảnh trong miền tần số | lecture, 960 âm tiết đọc chính (5 phút), hình 4, mô phỏng 2, sơ đồ 1, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-25 | Bài tập chương 3 | lecture, 939 âm tiết đọc chính (6 phút), hình 3, mô phỏng 1, sơ đồ 2, tự kiểm tra 15 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-26 | Làm mượt: lọc trung bình và lọc Gaussian | lecture, 1460 âm tiết đọc chính (8 phút), hình 4, mô phỏng 1, sơ đồ 4, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-27 | Lọc trung vị | lecture, 1003 âm tiết đọc chính (5 phút), hình 5, mô phỏng 1, sơ đồ 2, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-28 | Làm mượt trong miền tần số | lecture, 1033 âm tiết đọc chính (6 phút), hình 6, mô phỏng 1, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-02 | Tăng tương phản và tách ngưỡng | lecture, 952 âm tiết đọc chính (6 phút), hình 6, mô phỏng 1, sơ đồ 1, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-29 | Làm đầy lỗ trống và làm mượt biên | lecture, 1466 âm tiết đọc chính (8 phút), hình 5, mô phỏng 0, sơ đồ 3, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-30 | Mô hình suy giảm và các loại nhiễu | lecture, 1676 âm tiết đọc chính (10 phút), hình 5, mô phỏng 0, sơ đồ 1, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-07 | Khôi phục ảnh khi chỉ có nhiễu | lecture, 1931 âm tiết đọc chính (11 phút), hình 7, mô phỏng 2, sơ đồ 2, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-31 | Lọc thích nghi và nhiễu tuần hoàn | lecture, 1918 âm tiết đọc chính (11 phút), hình 6, mô phỏng 1, sơ đồ 2, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-09 | Hàm suy giảm, lọc ngược và lọc Wiener | lecture, 1846 âm tiết đọc chính (11 phút), hình 9, mô phỏng 1, sơ đồ 1, tự kiểm tra 6 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-32 | Bài tập chương 4 | lecture, 1372 âm tiết đọc chính (7 phút), hình 10, mô phỏng 0, sơ đồ 0, tự kiểm tra 17 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-33 | Màu sắc và mô hình RGB | lecture, 1576 âm tiết đọc chính (9 phút), hình 6, mô phỏng 0, sơ đồ 1, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-34 | CMY và CMYK | lecture, 818 âm tiết đọc chính (5 phút), hình 5, mô phỏng 0, sơ đồ 0, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-35 | Mô hình HSI | lecture, 1493 âm tiết đọc chính (9 phút), hình 5, mô phỏng 1, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-10 | YCbCr và chuyển đổi giữa các mô hình | lecture, 1085 âm tiết đọc chính (7 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-36 | Xử lý ảnh màu: bù màu, tách ngưỡng, làm mịn | lecture, 1068 âm tiết đọc chính (7 phút), hình 7, mô phỏng 0, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-37 | Ảnh màu giả | lecture, 987 âm tiết đọc chính (6 phút), hình 6, mô phỏng 0, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-38 | Bài tập chương 5 | lecture, 1196 âm tiết đọc chính (7 phút), hình 6, mô phỏng 0, sơ đồ 0, tự kiểm tra 14 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-39 | Cạnh và gradient | lecture, 882 âm tiết đọc chính (5 phút), hình 4, mô phỏng 0, sơ đồ 2, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-40 | Roberts, Prewitt và Sobel | lecture, 736 âm tiết đọc chính (5 phút), hình 3, mô phỏng 1, sơ đồ 4, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-41 | Toán tử la bàn và Laplace | lecture, 964 âm tiết đọc chính (7 phút), hình 6, mô phỏng 1, sơ đồ 5, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-11 | Bộ tách cạnh Canny | lecture, 1079 âm tiết đọc chính (6 phút), hình 8, mô phỏng 1, sơ đồ 5, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-08 | Tách cạnh trong miền tần số | lecture, 997 âm tiết đọc chính (6 phút), hình 8, mô phỏng 0, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-12 | Phân vùng ảnh | lecture, 1527 âm tiết đọc chính (10 phút), hình 8, mô phỏng 1, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-42 | Bài tập chương 6 | lecture, 858 âm tiết đọc chính (4 phút), hình 1, mô phỏng 0, sơ đồ 1, tự kiểm tra 9 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-43 | Vì sao nén được ảnh | lecture, 864 âm tiết đọc chính (5 phút), hình 3, mô phỏng 0, sơ đồ 1, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-44 | Độ đo thông tin và chất lượng ảnh | lecture, 911 âm tiết đọc chính (5 phút), hình 2, mô phỏng 0, sơ đồ 0, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-45 | Mã Huffman | lecture, 750 âm tiết đọc chính (4 phút), hình 1, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-46 | Mã số học | lecture, 691 âm tiết đọc chính (4 phút), hình 1, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-13 | Mã loạt dài và mã dự đoán | lecture, 1142 âm tiết đọc chính (7 phút), hình 3, mô phỏng 0, sơ đồ 4, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-14 | Chuẩn nén JPEG | lecture, 1975 âm tiết đọc chính (11 phút), hình 5, mô phỏng 1, sơ đồ 2, tự kiểm tra 6 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-47 | Đánh giá chất lượng nén JPEG | lecture, 951 âm tiết đọc chính (6 phút), hình 5, mô phỏng 0, sơ đồ 1, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-48 | Bài tập chương 7 | lecture, 1095 âm tiết đọc chính (6 phút), hình 1, mô phỏng 1, sơ đồ 2, tự kiểm tra 12 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-49 | Đọc thêm: tích chập | lecture, 1171 âm tiết đọc chính (7 phút), hình 1, mô phỏng 1, sơ đồ 1, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-50 | Đọc thêm: biến đổi Fourier | lecture, 1320 âm tiết đọc chính (8 phút), hình 4, mô phỏng 1, sơ đồ 0, tự kiểm tra 5 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-51 | Đọc thêm: biến đổi cosin rời rạc | lecture, 1024 âm tiết đọc chính (6 phút), hình 4, mô phỏng 0, sơ đồ 0, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |
| xla-52 | Từ MATLAB sang Python | lecture, 1651 âm tiết đọc chính (10 phút), hình 5, mô phỏng 0, sơ đồ 0, tự kiểm tra 4 |  |  | Giữ nguyên. Đã làm: Giữ nguyên nội dung (đã cải tổ theo giáo trình); kiểm tra hiển thị dùng chung | Theo XLA_OVERHAUL.md |

## Deep Learning (`deep-learning`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| dl-01 | Khi nào cần deep learning: dữ liệu ảnh, chữ, âm thanh và nhiều mẫu | classic, 1371 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Biểu đồ dữ liệu bảng so với ảnh; điểm theo lượng dữ liệu của hai cách |  | Chưa sửa |  |
| dl-08 | Tensor, Dataset, DataLoader và nn.Module là bốn mảnh của mọi code PyTorch | classic, 1392 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ dữ liệu đi từ Dataset qua DataLoader thành batch vào model; shape từng bước |  | Chưa sửa |  |
| dl-03 | Một neuron nhân trọng số, cộng bias, qua hàm kích hoạt; MLP xếp nhiều lớp | lecture, 599 âm tiết đọc chính (3 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 (trước: classic, 1299 âm tiết, hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0) | mlp-circles-linear/relu, mlp-221 (scripts/figlib/dl.py); playground mlp-forward-pass | Nhìn hình đầu: đường thẳng 42,5% so với vòng khép kín 100% | Đã sửa. Trước: bài classic dài: bối cảnh dữ liệu bảo hiểm, lý thuyết shape, workflow, AI coding practice trước khi có hình; số liệu trong khối text không được kiểm. Đã làm: hình hai vòng tròn không và có ReLU (huấn luyện lại đúng như file ví dụ, script so độ chính xác với stdout); mạng 2-2-1 mang đủ số của một lần lan truyền xuôi; tính tay ba nơ-ron; công thức gộp hai tầng tuyến tính; playground cũ nhúng tại chỗ; quiz 4 câu giữ ID, gập lại | Số RMSE trên dữ liệu bảo hiểm chỉ nêu trong Đào sâu vì huấn luyện bằng số thực có thể lệch nhẹ giữa các máy |
| dl-04 | Hàm kích hoạt bẻ cong đầu ra; không có nó mạng nhiều lớp vẫn chỉ là đường thẳng | classic, 1251 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Đồ thị ReLU, sigmoid, tanh, GELU; ranh giới của mạng có và không có kích hoạt |  | Chưa sửa |  |
| dl-05 | Hàm mất mát đo sai số; MSE cho hồi quy, cross-entropy cho phân loại | classic, 1110 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Đường MSE và cross-entropy theo dự đoán; ví dụ tính tay |  | Chưa sửa |  |
| dl-07 | Lan truyền ngược tính gradient qua quy tắc chuỗi; autograd làm tự động | lecture, 1420 âm tiết đọc chính (9 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 4 | Đồ thị tính toán có số; bảng gradient từng nút |  | Chưa sửa |  |
| dl-09 | Vòng huấn luyện năm bước và cách đọc đường loss | classic, 1336 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Đường loss train và validation; ba đường loss hỏng thường gặp |  | Chưa sửa |  |
| dl-10 | Optimizer, learning rate, batch size và epoch quyết định cách đi xuống loss | classic, 1404 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ba learning rate trên cùng hàm; đường loss SGD và Adam đo thật |  | Chưa sửa |  |
| dl-12 | Regularization và normalization giảm overfitting, giúp học ổn định | classic, 1782 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Đường train và validation có và không có dropout, weight decay |  | Chưa sửa |  |
| dl-14 | CNN trượt bộ lọc trên ảnh, ra feature map; pooling thu nhỏ | classic, 1609 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bộ lọc trượt trên ảnh nhỏ; feature map thật của một lớp tích chập; shape qua từng lớp |  | Chưa sửa |  |
| dl-15 | Kết nối tắt giúp mạng sâu học được | classic, 1404 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ khối residual; loss của mạng sâu có và không có kết nối tắt |  | Chưa sửa |  |
| dl-16 | RNN mang trạng thái ẩn qua từng bước của chuỗi | classic, 1259 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ RNN mở theo thời gian với giá trị ẩn; dự báo chuỗi sin |  | Chưa sửa |  |
| dl-17 | LSTM và GRU giữ thông tin xa nhờ cổng | classic, 1471 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | So sánh RNN và LSTM trên bài cần nhớ xa; sơ đồ cổng gọn |  | Chưa sửa |  |
| dl-18 | Attention tính trọng số cho từng vị trí rồi lấy tổng có trọng số | classic, 1275 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bản đồ nhiệt attention của một câu nhỏ; phép tổng có trọng số các vector |  | Chưa sửa |  |
| dl-19 | Transformer xếp attention và mạng truyền thẳng thành khối | classic, 1403 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ một khối encoder với shape tensor; mask nhân quả |  | Chưa sửa |  |
| dl-20 | Một dự án DL từ dữ liệu tới báo cáo | classic, 1384 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ quy trình dự án; đường học và ma trận nhầm lẫn cuối |  | Chưa sửa |  |
| dl-02 | Perceptron là đường thẳng; XOR cần hai lớp | classic, 1858 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bốn điểm XOR không tách được bằng một đường; mạng hai lớp tách được |  | Chưa sửa |  |
| dl-06 | Lan truyền xuôi viết gọn bằng nhân ma trận | classic, 1481 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Tô hàng và cột của phép nhân cho một lớp; shape qua từng lớp |  | Chưa sửa |  |
| dl-11 | Khởi tạo trọng số giữ tín hiệu không tắt, không nổ | classic, 1704 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Độ lệch chuẩn của activation qua từng lớp với ba cách khởi tạo |  | Chưa sửa |  |
| dl-13 | BatchNorm chuẩn hóa theo batch, LayerNorm theo từng mẫu | classic, 1269 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Lưới batch x đặc trưng tô vùng được chuẩn hóa của mỗi cách |  | Chưa sửa |  |

## Computer Vision (`computer-vision`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| cv-01 | Ảnh số là mảng số; OpenCV và PyTorch xếp kênh khác nhau | classic, 1662 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Một vùng ảnh phóng to với giá trị điểm; ba kênh màu; HWC so với CHW |  | Chưa sửa |  |
| cv-08 | Phân loại ảnh: cả ảnh nhận một nhãn với xác suất | classic, 1762 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ảnh mẫu với xác suất top 5; ma trận nhầm lẫn |  | Chưa sửa |  |
| cv-09 | Chọn backbone theo độ chính xác, tốc độ và kích thước | classic, 1796 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Biểu đồ số tham số và độ chính xác của các backbone theo nguồn chính thức |  | Chưa sửa |  |
| cv-10 | Transfer learning giữ phần đã học, chỉ huấn luyện phần cuối | classic, 1779 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ lớp bị khóa và lớp được huấn luyện; đường học có và không có pretrained |  | Chưa sửa |  |
| cv-11 | Augmentation tạo biến thể ảnh; nhãn phải biến đổi theo | classic, 1576 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Cùng ảnh qua các phép biến đổi thật; bounding box đi theo ảnh lật |  | Chưa sửa |  |
| cv-12 | IoU đo độ chồng hai hộp; NMS bỏ hộp trùng; mAP tổng hợp | classic, 1633 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Hai hộp với vùng giao và hợp có số; NMS trước và sau |  | Chưa sửa |  |
| cv-13 | Các họ mô hình phát hiện vật thể: hai bước, một bước, transformer | classic, 1733 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ ba họ; cùng ảnh với các hộp dự đoán |  | Chưa sửa |  |
| cv-14 | Phân đoạn ngữ nghĩa gán nhãn từng điểm; phân đoạn đối tượng tách từng vật | classic, 1659 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Cùng một cảnh với mask ngữ nghĩa và mask từng đối tượng |  | Chưa sửa |  |
| cv-15 | ViT cắt ảnh thành mảnh rồi xử lý như chuỗi token | classic, 1635 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ảnh cắt thành lưới 16 mảnh; sơ đồ mảnh thành token |  | Chưa sửa |  |
| cv-17 | OCR đọc chữ trong ảnh; embedding ảnh để tìm ảnh giống | classic, 2001 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Vùng chữ có hộp và kết quả nhận dạng; ảnh truy vấn và ảnh gần nhất |  | Chưa sửa |  |
| cv-16 | Một dự án CV từ dữ liệu tới đánh giá | classic, 1737 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ quy trình; ma trận nhầm lẫn và ảnh đoán sai |  | Chưa sửa |  |
| cv-02 | HSV tách màu khỏi độ sáng; affine dời, xoay, co giãn ảnh | classic, 1995 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Cùng ảnh ở RGB và HSV; lưới điểm trước và sau affine |  | Chưa sửa |  |
| cv-03 | Lọc ảnh bằng cửa sổ trượt | classic, 1972 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ảnh gốc và sau ba bộ lọc; liên kết bài Xử lý ảnh |  | Chưa sửa |  |
| cv-04 | Tìm cạnh bằng đạo hàm ảnh: Sobel, Canny | classic, 1968 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ảnh gốc, độ lớn Sobel, Canny; liên kết bài Xử lý ảnh |  | Chưa sửa |  |
| cv-05 | Otsu chọn ngưỡng tự động; hình thái học sửa mask | classic, 2030 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Histogram với ngưỡng Otsu; mask trước và sau đóng mở |  | Chưa sửa |  |
| cv-06 | Điểm đặc trưng giúp ghép hai ảnh | classic, 1940 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Điểm Harris trên ảnh; ghép ORB giữa hai ảnh |  | Chưa sửa |  |
| cv-07 | Homography ánh xạ mặt phẳng giữa hai góc nhìn | classic, 1894 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bốn cặp điểm và ảnh sau khi nắn phẳng |  | Chưa sửa |  |

## NLP (`nlp`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| nlp-01 | Tiền xử lý đưa văn bản về dạng thống nhất; không phải pipeline nào cũng bỏ stopword | classic, 1451 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Một câu tiếng Việt qua từng bước tiền xử lý |  | Chưa sửa |  |
| nlp-02 | Bag of words đếm từ; TF-IDF giảm trọng số từ có ở mọi văn bản | classic, 1389 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bảng đếm từ của hai câu; bảng TF-IDF tính tay |  | Chưa sửa |  |
| nlp-03 | Phân loại văn bản: đặc trưng TF-IDF hay mô hình pretrained | classic, 1508 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Từ có trọng số lớn nhất của mỗi lớp; điểm hai cách trên cùng tập |  | Chưa sửa |  |
| nlp-05 | Embedding đặt câu cùng nghĩa gần nhau; đo bằng cosine | classic, 1259 âm tiết đọc chính (6 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ma trận cosine giữa vài câu; chiếu 2D có ghi rõ là chiếu |  | Chưa sửa |  |
| nlp-06 | NER gán nhãn thực thể cho từng token | classic, 1425 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Câu có tô màu thực thể; nhãn BIO từng token |  | Chưa sửa |  |
| nlp-09 | BPE ghép dần cặp ký tự hay gặp thành token | classic, 1332 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Các lượt ghép BPE trên một kho chữ nhỏ; cùng câu qua hai tokenizer |  | Chưa sửa |  |
| nlp-10 | BERT đọc hai chiều, được fine-tune cho từng bài toán | classic, 1462 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ token vào BERT và đầu ra phân loại; mask từ |  | Chưa sửa |  |
| nlp-11 | Sentence embedding để tìm kiếm ngữ nghĩa | classic, 1402 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Truy vấn và các câu xếp hạng theo cosine |  | Chưa sửa |  |
| nlp-12 | Một dự án NLP tiếng Việt hoàn chỉnh | classic, 1612 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ quy trình; ma trận nhầm lẫn và câu đoán sai |  | Chưa sửa |  |
| nlp-04 | Mô hình n-gram đoán từ theo vài từ trước; perplexity đo độ bất ngờ | classic, 1579 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bảng đếm bigram; xác suất câu tính tay |  | Chưa sửa |  |
| nlp-07 | Seq2seq nén câu nguồn thành vector rồi giải mã | classic, 1449 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ encoder decoder với nút cổ chai |  | Chưa sửa |  |
| nlp-08 | Attention cho decoder nhìn lại từng từ nguồn | classic, 1445 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bản đồ căn chỉnh attention giữa hai câu |  | Chưa sửa |  |

## GenAI & LLM (`genai-llm`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| gen-01 | Prompt rõ ràng, đầu ra có cấu trúc, chọn mô hình theo việc | classic, 784 âm tiết đọc chính (4 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Prompt mơ hồ và prompt rõ cạnh nhau; JSON theo schema |  | Chưa sửa |  |
| gen-02 | Embedding và chia đoạn để tìm kiếm vector với FAISS | classic, 1492 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Tài liệu cắt thành đoạn; truy vấn và đoạn gần nhất |  | Chưa sửa |  |
| gen-03 | RAG đầy đủ: đánh giá truy xuất, xếp hạng lại, giảm bịa | classic, 1525 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ RAG có bước rerank; recall theo k |  | Chưa sửa |  |
| gen-04 | Code của tool calling và vòng lặp agent | classic, 1418 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ tuần tự gọi công cụ; liên kết bài lộ trình chính |  | Chưa sửa |  |
| gen-05 | Đánh giá LLM, guardrail và chặn prompt injection | classic, 1537 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ lớp kiểm tra vào và ra; bảng ca kiểm thử |  | Chưa sửa |  |
| gen-06 | Fine-tuning và LoRA: học thêm ít tham số | classic, 1665 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ma trận trọng số đóng băng cộng tích hai ma trận nhỏ; số tham số so sánh |  | Chưa sửa |  |

## LLM (`llm`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| llm-01 | LLM là mô hình đoán token; sản phẩm chat bọc thêm nhiều phần | lecture, 640 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 | Sơ đồ lớp: lõi mô hình, ứng dụng chat, công cụ |  | Chưa sửa |  |
| llm-02 | Mô hình sinh từng token một trong vòng lặp | lecture, 1084 âm tiết đọc chính (6 phút), hình 0, mô phỏng 1, sơ đồ 1, tự kiểm tra 3 | Vòng lặp sinh token từng bước với phân phối xác suất |  | Chưa sửa |  |
| llm-03 | Tokenizer cắt chữ thành token; token ID khác nội dung token | lecture, 793 âm tiết đọc chính (4 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 | Cùng câu tiếng Việt và tiếng Anh tô theo token với số đếm |  | Chưa sửa |  |
| llm-04 | Embedding đặt câu cùng nghĩa gần nhau | lecture, 621 âm tiết đọc chính (3 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 2 | Ma trận cosine giữa các câu; hình hai vector và góc |  | Chưa sửa |  |
| llm-05 | Attention cho mỗi token nhìn các token khác | lecture, 606 âm tiết đọc chính (3 phút), hình 0, mô phỏng 1, sơ đồ 1, tự kiểm tra 2 | Bản đồ nhiệt attention có trục và nhãn |  | Chưa sửa |  |
| llm-06 | Pretraining học viết tiếp; post-training dạy làm trợ lý | lecture, 615 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ ba giai đoạn huấn luyện với dữ liệu mỗi giai đoạn |  | Chưa sửa |  |
| llm-07 | Fine-tuning đổi cách làm, không đáng tin để thêm kiến thức | lecture, 581 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Bảng chọn: prompt, RAG hay fine-tune theo nhu cầu |  | Chưa sửa |  |
| llm-08 | Inference: đọc prompt một lần, sinh từng token tuần tự | lecture, 589 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Dòng thời gian: thời gian chờ token đầu và tốc độ sinh |  | Chưa sửa |  |
| llm-09 | Context window chứa mọi thứ mô hình thấy trong một lần gọi | lecture, 617 âm tiết đọc chính (3 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 2 | Thanh ngân sách context chia system, lịch sử, công cụ, tài liệu |  | Chưa sửa |  |
| llm-10 | Temperature đổi hình dạng phân phối xác suất từ cùng logits | lecture, 604 âm tiết đọc chính (3 phút), hình 2, mô phỏng 1, sơ đồ 0, tự kiểm tra 2 (trước: lecture, 656 âm tiết, hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 2) | temperature, top-p (scripts/figlib/llm.py, đọc NGRAM_SENTENCES từ llmData.ts); sim next-token controls | Ba hàng cột: T thấp cột cao vọt lên, T cao các cột gần nhau | Đã sửa. Trước: bảng năm dòng cho ba mức temperature, không có hình nào trước mô phỏng. Đã làm: hình ba mức temperature ngay sau tình huống và hình top-p trước và sau khi cắt, cả hai tính từ chính 22 câu mẫu của mô phỏng next-token; bảng thay bằng phép tính tay đối chiếu với hình | Mô hình đồ chơi đếm từ, đã ghi rõ trong lời mô phỏng |
| llm-11 | Mô hình suy luận sinh thêm token nghĩ trước khi trả lời | lecture, 655 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | So sánh số token và thời gian của trả lời ngay và suy luận |  | Chưa sửa |  |
| llm-12 | Ảnh được cắt thành mảnh và đổi thành token | lecture, 535 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Ảnh chia lưới mảnh thành token đi cùng token chữ |  | Chưa sửa |  |
| llm-13 | Mô hình bịa vì luôn sinh câu nghe hợp lý | lecture, 692 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ nguồn kiến thức: huấn luyện, context, RAG; cách kiểm tra |  | Chưa sửa |  |
| llm-14 | Giới hạn: kiến thức có hạn, không chắc chắn, tính toán dễ sai | lecture, 565 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Bảng giới hạn và cách phần mềm bù vào |  | Chưa sửa |  |
| llm-15 | Chatbot, ứng dụng LLM và agent khác nhau ở phần bao quanh | lecture, 589 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 | Ba sơ đồ cùng mô hình với các phần bao khác nhau |  | Chưa sửa |  |

## Ứng dụng LLM (`llm-apps`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| app-01 | Một lời gọi API gồm mô hình, tin nhắn, tham số và phản hồi | lecture, 609 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ yêu cầu và phản hồi JSON có chú thích |  | Chưa sửa |  |
| app-02 | System prompt đặt quy tắc chung, user prompt chứa câu hỏi | lecture, 450 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ các tin nhắn theo vai trò |  | Chưa sửa |  |
| app-03 | Prompt tốt: bối cảnh, nhiệm vụ, ví dụ, định dạng | lecture, 530 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Prompt mơ hồ và prompt rõ cạnh nhau với kết quả |  | Chưa sửa |  |
| app-04 | Structured output trả JSON theo schema; schema đúng chưa chắc nội dung đúng | lecture, 418 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Văn bản tự do so với JSON theo schema; chỗ kiểm tra |  | Chưa sửa |  |
| app-05 | Mô hình đề xuất gọi công cụ, chương trình mới thực thi | lecture, 874 âm tiết đọc chính (4 phút), hình 0, mô phỏng 1, sơ đồ 2, tự kiểm tra 4 (trước: lecture, 836 âm tiết, hình 0, mô phỏng 1, sơ đồ 1, tự kiểm tra 3) | sequence get_schedule, sequence notes.txt; sim tool-call | Sơ đồ thứ hai: lỗi đi ngược về mô hình như một kết quả, mô hình hỏi lại người dùng | Đã sửa. Trước: đã có sơ đồ tuần tự và mô phỏng; thiếu luồng lỗi đọc file mà đề cương V3 nêu. Đã làm: thêm sơ đồ tuần tự read_file("notes.txt") trả File not found và câu tự kiểm tra về cách báo lỗi, nêu trường is_error của API Anthropic | Tên trường JSON theo API của Anthropic, hãng khác đặt tên khác (đã nói trong bài) |
| app-06 | Chọn và sắp xếp những gì đưa vào context | lecture, 544 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Thanh context trước và sau khi chọn lọc |  | Chưa sửa |  |
| app-07 | Tìm kiếm vector: nhúng truy vấn, tìm đoạn gần nhất | lecture, 458 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 | Truy vấn và các đoạn xếp theo cosine; ví dụ đoạn bị bỏ sót |  | Chưa sửa |  |
| app-08 | RAG tìm tài liệu trước rồi đưa vào context | lecture, 636 âm tiết đọc chính (3 phút), hình 0, mô phỏng 1, sơ đồ 1, tự kiểm tra 2 | Sơ đồ RAG; ví dụ tìm sai đoạn dẫn tới trả lời sai |  | Chưa sửa |  |
| app-09 | MCP chuẩn hóa cách nối công cụ; không tự cấp mọi quyền | lecture, 524 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 | Sơ đồ host, client, server |  | Chưa sửa |  |
| app-10 | Cache tái dùng phần prompt giống nhau | lecture, 544 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Thanh prompt chia phần cố định và phần mới; chi phí có và không có cache (giả định) |  | Chưa sửa |  |
| app-11 | Chi phí và độ trễ tính theo token | lecture, 583 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Biểu đồ chi phí theo số người dùng với giá giả định |  | Chưa sửa |  |
| app-12 | Chọn mô hình theo độ khó từng yêu cầu | lecture, 547 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ định tuyến có điều kiện |  | Chưa sửa |  |
| app-13 | Đánh giá bằng bộ ca kiểm thử cố định | lecture, 569 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Bảng ca kiểm thử và kết quả hai phiên bản |  | Chưa sửa |  |
| app-14 | Dữ liệu không tin cậy có thể chứa lệnh; quyền công cụ giới hạn thiệt hại | lecture, 602 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ ranh giới dữ liệu và chỉ dẫn |  | Chưa sửa |  |
| app-15 | Chọn mức đơn giản nhất đủ dùng: một lần gọi, RAG hay agent | lecture, 489 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 | Cây quyết định chọn kiến trúc |  | Chưa sửa |  |

## AI Agent (`agents`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| agt-01 | Agent lặp quan sát, hành động cho tới khi xong | lecture, 1017 âm tiết đọc chính (5 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | So sánh một lần gọi, workflow, agent |  | Chưa sửa |  |
| agt-02 | Vòng lặp agent: mô hình chọn, công cụ chạy, kết quả quay lại | lecture, 667 âm tiết đọc chính (3 phút), hình 0, mô phỏng 1, sơ đồ 1, tự kiểm tra 3 | Sơ đồ vòng lặp với trạng thái mỗi vòng |  | Chưa sửa |  |
| agt-03 | Công cụ là tay và mắt của agent | lecture, 727 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Bảng công cụ đọc và công cụ ghi; quan sát quay lại |  | Chưa sửa |  |
| agt-04 | Lập kế hoạch trước, sửa kế hoạch khi gặp bất ngờ | lecture, 691 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Kế hoạch ba bước và bản sửa sau một lỗi |  | Chưa sửa |  |
| agt-05 | Trí nhớ của agent là thứ phần mềm lưu rồi đưa vào lại | lecture, 636 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ ba nơi lưu: context, file trạng thái, bộ nhớ lâu dài |  | Chưa sửa |  |
| agt-06 | Workflow cố định hay agent tự quyết | lecture, 693 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Hai sơ đồ cạnh nhau cho cùng bài trả lời email |  | Chưa sửa |  |
| agt-07 | Một agent hay nhiều agent: lợi khi việc tách độc lập | lecture, 469 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Sơ đồ chia việc song song và chi phí phối hợp |  | Chưa sửa |  |
| agt-08 | Chọn lúc agent hỏi người | lecture, 598 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Bảng mức rủi ro hành động và cách duyệt |  | Chưa sửa |  |
| agt-09 | Agent làm hỏng: phát hiện sớm, sửa rẻ | lecture, 560 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Dòng thời gian lỗi lan truyền và điểm chặn |  | Chưa sửa |  |
| agt-10 | Đọc đúng điểm benchmark agent | lecture, 602 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 2 | Thanh điểm có ghi rõ điều kiện đo |  | Chưa sửa |  |
| agt-11 | Nhiều việc không cần agent | lecture, 485 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 2 | Cây quyết định có hay không dùng agent |  | Chưa sửa |  |

## Agent Harness (`harness`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| hns-01 | Model, agent, framework, runtime, harness khác nhau theo chức năng | lecture, 1192 âm tiết đọc chính (6 phút), hình 0, mô phỏng 0, sơ đồ 2, tự kiểm tra 3 | Sơ đồ lớp lồng nhau với ví dụ mỗi lớp |  | Chưa sửa |  |
| hns-02 | Cùng mô hình, khác harness cho kết quả khác | lecture, 1201 âm tiết đọc chính (6 phút), hình 0, mô phỏng 1, sơ đồ 1, tự kiểm tra 3 | Mô phỏng hai harness; trạng thái cuối của môi trường |  | Chưa sửa |  |
| hns-03 | Vòng đời một lần chạy qua các giai đoạn | lecture, 740 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ giai đoạn có vòng lặp |  | Chưa sửa |  |
| hns-04 | Registry giữ danh sách công cụ, dispatcher chạy, kết quả quay lại | lecture, 817 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ tuần tự qua registry và dispatcher |  | Chưa sửa |  |
| hns-05 | Harness lắp prompt từ nhiều phần theo thứ tự | lecture, 846 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Thanh prompt chia phần có số token |  | Chưa sửa |  |
| hns-06 | Context đầy dần; compaction rút gọn mà giữ yêu cầu chính | lecture, 945 âm tiết đọc chính (5 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 | Thanh context qua các lượt trước và sau compaction |  | Chưa sửa |  |
| hns-07 | Bộ nhớ làm việc và trạng thái lưu lâu dài | lecture, 903 âm tiết đọc chính (5 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Sơ đồ ba nơi nhớ và nơi nên tin |  | Chưa sửa |  |
| hns-08 | Chia nhiệm vụ, giao bước cố định cho code | lecture, 790 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ workflow có bước mô hình và bước code |  | Chưa sửa |  |
| hns-09 | Nhiều agent có chi phí phối hợp | lecture, 871 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ orchestrator và worker |  | Chưa sửa |  |
| hns-10 | Sandbox giới hạn phạm vi lệnh chạm tới | lecture, 696 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ ranh giới sandbox |  | Chưa sửa |  |
| hns-11 | Quyền và phê duyệt quyết định lệnh nào được chạy | lecture, 748 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Bảng quyết định cho phép, hỏi, cấm |  | Chưa sửa |  |
| hns-12 | Bộ ba nguy hiểm: dữ liệu riêng, nội dung lạ, kênh gửi ra | lecture, 874 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Sơ đồ ba điều kiện và cách cắt một nhánh |  | Chưa sửa |  |
| hns-13 | Checkpoint lưu đủ để chạy tiếp | lecture, 731 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 | Dòng thời gian có và không có checkpoint |  | Chưa sửa |  |
| hns-14 | Retry có giới hạn, timeout, khôi phục lỗi | lecture, 860 âm tiết đọc chính (5 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 | Mô phỏng chiến lược thử lại; dòng thời gian thử lại |  | Chưa sửa |  |
| hns-15 | Ngân sách bước, token và tiền là cầu dao | lecture, 716 âm tiết đọc chính (4 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Biểu đồ chi phí cộng dồn theo lượt với giá giả định |  | Chưa sửa |  |
| hns-16 | Artifact đúng tên, định dạng, vị trí | lecture, 615 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Cây thư mục kết quả đúng và sai |  | Chưa sửa |  |
| hns-17 | Trace và log cho biết sai từ lượt nào | lecture, 809 âm tiết đọc chính (4 phút), hình 0, mô phỏng 1, sơ đồ 0, tự kiểm tra 3 | Dòng trace có lượt lỗi được tô |  | Chưa sửa |  |
| hns-18 | Verifier kiểm tra kết quả thật, không tin lời mô hình | lecture, 609 âm tiết đọc chính (3 phút), hình 1, mô phỏng 0, sơ đồ 1, tự kiểm tra 3 (trước: lecture, 670 âm tiết, hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3) | verify-claim (scripts/figlib/agent.py); pipeline vòng kiểm tra | Cột cam Hà Nội dài gấp đôi cột xanh: lệch đúng 31 triệu của file tháng 10 | Đã sửa. Trước: bảng bốn cột rộng trên điện thoại, không có hình; lượt 8 đến 10 chỉ kể bằng lời. Đã làm: hình báo cáo của mô hình cạnh số bộ kiểm tra tính lại (110,95 so với 79,95 triệu, đọc thẳng dữ liệu agent.ts và đối chiếu với lần chạy harness đầy đủ); sơ đồ vòng kiểm tra và sửa; bảng ba loại kiểm tra thành danh sách | Số liệu là ví dụ chạy chung của khóa, dữ liệu giả lập |
| hns-19 | Đánh giá bằng trạng thái cuối qua nhiều lần chạy | lecture, 907 âm tiết đọc chính (5 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Bảng kết quả nhiều lần chạy của hai phiên bản harness |  | Chưa sửa |  |
| hns-20 | Một harness tối giản ghép mọi bộ phận | lecture, 636 âm tiết đọc chính (3 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Sơ đồ tổng hợp cuối khóa |  | Chưa sửa |  |
| hns-21 | Đọc kiến trúc harness có sẵn bằng bộ câu hỏi | lecture, 1142 âm tiết đọc chính (6 phút), hình 0, mô phỏng 0, sơ đồ 0, tự kiểm tra 3 | Sơ đồ tổng hợp các bộ phận để đối chiếu |  | Chưa sửa |  |

## Kaggle & Applied ML (`kaggle-applied`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| kag-01 | Đọc đề, chọn metric, baseline và CV hợp lệ | classic, 1804 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ quy trình thi; điểm CV so với điểm public |  | Chưa sửa |  |
| kag-02 | Feature engineering, ensemble và ghi lại thí nghiệm | classic, 1988 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bảng thí nghiệm; điểm từng mô hình và ensemble |  | Chưa sửa |  |
| kag-03 | Case study hồi quy và chuỗi thời gian có pipeline nộp bài | classic, 1846 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Dự báo cạnh giá trị thật; sơ đồ pipeline nộp bài |  | Chưa sửa |  |
| ml-26 | Phát hiện gian lận: lớp hiếm, metric, ngưỡng, rò rỉ | classic, 1806 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Ma trận nhầm lẫn ở ba ngưỡng; đường PR; sơ đồ chia theo thời gian |  | Chưa sửa |  |

## MLOps & Deploy (`mlops`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| ops-01 | Lưu mô hình cùng toàn bộ pipeline và kiểm thử dự đoán | classic, 1682 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ pipeline lưu thành một file; kiểm thử vào ra |  | Chưa sửa |  |
| ops-02 | Đưa mô hình thành API và kiểm thử API | classic, 1621 âm tiết đọc chính (8 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ yêu cầu HTTP tới mô hình và phản hồi JSON |  | Chưa sửa |  |
| ops-03 | Ghi lại thí nghiệm bằng MLflow, đóng gói bằng Docker | classic, 1470 âm tiết đọc chính (7 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bảng so sánh các lần chạy; sơ đồ lớp của image Docker |  | Chưa sửa |  |
| ops-04 | Theo dõi mô hình sau khi chạy thật: dữ liệu trôi | classic, 1847 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Histogram đặc trưng lúc huấn luyện và lúc chạy thật; điểm drift theo tuần |  | Chưa sửa |  |

## Đọc & tái lập Paper (`paper-repro`)

| Mã bài | Ý chính cần hiểu | Hiện trạng đo được | Hình và giải thích cần có | Cách đọc nhanh | Đã sửa và kiểm chứng | Còn giới hạn |
|---|---|---|---|---|---|---|
| pap-01 | Đọc paper theo thứ tự có hệ thống | classic, 1917 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ thứ tự đọc; cách đọc một bảng kết quả |  | Chưa sửa |  |
| pap-02 | Ablation, baseline và giới hạn cho biết kết quả đáng tin đến đâu | classic, 1944 âm tiết đọc chính (10 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Bảng ablation mẫu có chú thích; biểu đồ cột có thanh sai số |  | Chưa sửa |  |
| pap-03 | Tìm code chính thức và tái lập kết quả | classic, 1811 âm tiết đọc chính (9 phút), hình 1, mô phỏng 0, sơ đồ 0, tự kiểm tra 0 | Sơ đồ quy trình tái lập; bảng số của paper so với số chạy lại |  | Chưa sửa |  |
