---
id: pap-01
slug: reading-papers-systematically
course: paper-repro
order: 1
title: Đọc paper có hệ thống: Abstract, Method, Bảng và Biểu đồ
englishTitle: Systematic AI Paper Reading
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [dl-15, ml-17]
tags: [paper-reading, research-question, tables, figures]
sources: [d2l, cs231n]
libraries: [python, pandas]
objectives:
  - Áp dụng quy trình 3 lượt đọc: lượt 1 (Abstract, hình chính, kết luận) -> lượt 2 (Method, bảng) -> lượt 3 (chi tiết & giới hạn).
  - Xác định chính xác Research Question, giả thiết, đầu vào/ra của kiến trúc và ý nghĩa từng cột bảng kết quả.
  - Đọc biểu đồ trung thực để phát hiện trục tọa độ cắt xén hoặc thanh sai số bị thiếu.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Mỗi tuần có hàng trăm bài báo AI mới xuất hiện trên arXiv với những biểu đồ tăng trưởng ấn tượng và hàng chữ in đậm nổi bật trong bảng kết quả. Nếu đọc từng trang tuần tự từ đầu đến cuối như đọc sách giáo khoa, bạn rất dễ mất cả buổi chiều chỉ để nhận ra phương pháp đó giả định có `8 GPU A100` hoặc mức cải thiện `+0.3%` trong bảng thực chất nằm gọn trong nhiễu ngẫu nhiên giữa các seed. Ngược lại, nếu chỉ lướt `Abstract`, bạn dễ bị thuyết phục bởi các biểu đồ cắt trục tung hay bảng thiếu độ lệch chuẩn (`std`). Bài học này hệ thống hóa phương pháp **đọc paper 3 lượt (Three-Pass Method)** kèm công cụ Python thẩm định bảng số liệu, độ biến thiên đa seed và méo mó thị giác trên biểu đồ.

## Lý thuyết đủ dùng

Phương pháp đọc bài báo khoa học hiệu quả gồm 3 lượt có mục tiêu rõ ràng và 2 nguyên tắc soi bằng chứng định lượng:

1. **Quy trình 3 lượt đọc (Three-Pass Method):**
   - **Lượt 1 (10 phút - Sàng lọc nhanh):** Chỉ đọc `Title`, `Abstract`, tiêu đề các mục, xem `Hình 1` (kiến trúc tổng quan) và `Conclusion`. Trả lời 3 câu hỏi: (a) Bài toán giải quyết là gì? (b) Ý tưởng cốt lõi có gì mới? (c) Có phù hợp với dữ liệu và tài nguyên của mình để đọc tiếp không?
   - **Lượt 2 (45 phút - Nắm Method và Bảng kết quả):** Đọc phần `Method` để theo dõi chính xác kích thước Tensor đầu vào/ra (như `(B, D) -> (B, 1)`), liệt kê các giả thiết ngầm định, và đọc `Bảng kết quả chính` + `Biểu đồ`.
   - **Lượt 3 (Thẩm định sâu & Khoảng trống):** Phân tích độ phức tạp tính toán (`O(...)`), tìm điều kiện thất bại, đối chiếu xem kết quả có phụ thuộc vào mẹo tiền xử lý hay chọn seed đẹp nhất không.
2. **Thẩm định Bảng kết quả bằng tỷ số Tín hiệu trên Nhiễu (SNR):**
   - Một phương pháp đề xuất `Method` in đậm thắng Baseline tốt nhất với biên độ $\Delta = \mu_{\text{prop}} - \mu_{\text{base}}$ chỉ đáng tin khi bảng báo cáo đầy đủ **trung bình $\pm$ độ lệch chuẩn (`mean +- std`)** qua nhiều seed/fold và tỷ số:

$$
\mathrm{SNR} = \frac{\mu_{\text{prop}} - \mu_{\text{base}}}{\sqrt{\sigma_{\text{prop}}^2 + \sigma_{\text{base}}^2}} \ge 1.0
$$

   - Nếu bảng **thiếu hoàn toàn `std`** (dù in đậm), hoặc tăng gấp `3 - 5` lần số tham số (`params_m`) mà chỉ thắng `+0.3%` trong khi $\sigma \approx 0.7\%$ (`SNR < 1.0`), mức tăng đó nằm trong vùng nhiễu ngẫu nhiên.
3. **Phát hiện Biểu đồ cắt trục tung (Truncated Y-axis):**
   - Nếu Baseline đạt `84.2%` và Proposed đạt `85.4%`, mức tăng tương đối thực tế chỉ là `(85.4 - 84.2) / 84.2 = +1.43%`. Nhưng nếu tác giả cắt trục tung từ `y_min = 83.0%`, chiều cao cột Proposed sẽ thành `(85.4 - 83.0) = 2.4` đơn vị, trông cao **gấp đôi (`2.0x`)** cột Baseline (`1.2` đơn vị), tạo ảo giác thị giác lệch hoàn toàn bản chất số liệu.

![Sơ đồ đọc Paper có hệ thống 3 lượt và thẩm định Bảng kết quả, Biểu đồ trung thực](/diagrams/pap-01.svg)

**Quan sát hình:** Khối 1 tóm tắt luồng 3 lượt đọc từ sàng lọc 10 phút đến kiểm tra hình dạng Tensor và độ phức tạp. Khối 2 minh họa công thức kiểm định bảng kết quả `Method-X` (cảnh báo thiếu `std`), `Method-Y` (`WITHIN_NOISE` vì `SNR = 0.35`) và `Method-Z` (`SIGNIFICANT_GAIN` với `SNR = 3.75`), đồng thời chỉ ra độ dao động thực trên `telecom_churn.csv` qua 5 seed. Khối 3 đối chiếu trực quan biểu đồ cắt trục `y_min = 83%` (phóng đại `2.0x`) với biểu đồ trục gốc từ `0%` kèm thanh sai số `std`.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Trước khi đầu tư thời gian code lại bất kỳ bài báo mới nào, hoặc khi đánh giá các báo cáo thí nghiệm nội bộ của đồng nghiệp và AI coding agent.
- **Hạn chế:** Ngay cả khi `SNR >= 1.0` trên một bộ dữ liệu benchmark chuẩn, kết quả vẫn có thể do chọn bộ siêu tham số thiên vị hoặc baseline yếu; bước kiểm tra tính công bằng của baseline và Ablation sẽ được xử lý ở bài `pap-02`.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `python` (`dataclasses`) | Chuẩn hóa phiếu đọc paper 3 lượt thành cấu trúc dữ liệu rõ ràng | `@dataclass` | Văn bản tóm tắt -> `PaperCard` có cấu trúc | Đọc paper không ghi phiếu khiến sau 1 tuần quên sạch giả thiết và tensor shape | Markdown template trong Git/Notion |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Nhập số liệu bảng kết quả từ paper để tính biên độ, SNR và hiệu suất tham số | `DataFrame`, `iterrows`, `loc` | Bảng số liệu thô -> bảng kèm cột `audit_verdict` | Tin vào chữ in đậm trong PDF mà không kiểm tra cột `std` và `params_m` | Bảng tính Excel / Google Sheets |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/)) | Chạy thí nghiệm đối chứng đa seed trên dữ liệu thật để đo khoảng dao động `max - min` | `StratifiedKFold`, `roc_auc_score` | Dataset CSV -> phân bố AUC theo seed | Chạy duy nhất `random_state=42` rồi coi con số đó là hiệu năng bất biến | `scipy.stats.ttest_rel` giữa hai danh sách điểm fold |
| `matplotlib` ([tài liệu](https://matplotlib.pydata.org/stable/)) | Vẽ biểu đồ đối chứng trục cắt xén vs trục từ 0 kèm thanh sai số `yerr` | `ax.bar(..., yerr=...)`, `ax.set_ylim` | Giá trị & `std` -> biểu đồ trung thực | Dùng `set_ylim` quá hẹp che khuất sự thật hoặc quên truyền `yerr` | `seaborn.barplot` (tự vẽ thanh sai số tin cậy) |

## Workflow thực tế

1. **Đọc Lượt 1 và điền khung `PaperCard`:** Ghi gọn `Problem`, `Core Idea` trong 1 đến 2 câu để xác nhận paper có giải đúng nút thắt mình đang gặp không.
2. **Đọc Lượt 2 (Method & I/O Shape):** Chép lại chính xác kích thước tensor đầu vào/đầu ra qua từng khối chính và liệt kê các giả thiết ngầm định (ví dụ dữ liệu số đã scale, thiếu missing).
3. **Số hóa Bảng kết quả để tính `margin` và `SNR`:** Nhập trung bình, độ lệch chuẩn và số lượng tham số (`params_m`) vào bảng kiểm toán; gắn cờ `RED_FLAG_NO_STD` nếu thiếu độ lệch chuẩn và `WITHIN_NOISE` nếu `SNR < 1.0`.
4. **Kiểm tra mọi Biểu đồ theo 3 câu hỏi:** Trục tung có bắt đầu từ `0` không (hoặc có ghi chú rõ thay đổi thang đo)? Có thanh sai số (`error bar`) hoặc dải tô bóng (`shaded std`) không? Hai đường so sánh có cùng điều kiện tính toán không?
5. **Đối chứng thực nghiệm đa seed (`mean +- std`):** Khi thử nghiệm ý tưởng mới trên dữ liệu của mình, luôn chạy tối thiểu `5` seed hoặc `5` fold thay vì báo cáo seed may mắn nhất.

## Tổng kết nhanh

- Áp dụng **quy trình 3 lượt đọc**: Lượt 1 (10 phút sàng lọc Abstract/Hình 1/Kết luận) -> Lượt 2 (nắm Method, I/O shape, Bảng/Biểu đồ) -> Lượt 3 (chi phí tính toán & giới hạn).
- Luôn kiểm tra **độ lệch chuẩn (`std`)** và tính tỷ số **`SNR`** khi đọc bảng kết quả; mức thắng `+0.3%` trong khi `std = 0.7%` chỉ là nhiễu ngẫu nhiên, không phải cải tiến thật.
- Kiểm tra gốc trục tung của biểu đồ cột: cắt trục (`y_min = 83%`) có thể biến một mức tăng `+1.43%` thành ảo giác cao gấp `2.0x`.
- Không bao giờ đánh giá mô hình bằng một seed đẹp nhất (`cherry-pick`); ngay trên dữ liệu đơn giản cũng có dao động tự nhiên giữa các seed.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/paper-repro/pap-01.py` biến quy trình đọc và thẩm định bài báo thành các hàm kiểm toán định lượng chạy trực tiếp:

1. **Khối phiếu đọc 3 lượt (`PaperCard`, `create_sample_paper_card`):** Dùng `@dataclass` lưu gọn mục tiêu Lượt 1 (`pass1_problem`, `pass1_core_idea`), cấu trúc I/O và giả thiết Lượt 2 (`pass2_input_output_shape`, `pass2_assumptions`) và điểm cần kiểm chứng Lượt 3 (`pass3_compute_and_gaps`).
2. **Khối kiểm toán bảng kết quả (`audit_paper_benchmark_table`):** Đối chiếu từng phương pháp đề xuất (`is_proposed=True`) với Baseline mạnh nhất (`Baseline-B = 84.5 +- 0.5`), tính `margin_vs_best_base`, `snr_ratio` và tự động gắn nhãn `RED_FLAG_NO_STD`, `WITHIN_NOISE`, `HEAVY_SMALL_GAIN`, hoặc `SIGNIFICANT_GAIN`.
3. **Khối kiểm toán biểu đồ (`analyze_axis_truncation`, `plot_chart_audit_demo`):** Tính toán chính xác độ lệch tương đối thật (`+1.43%`) so với tỷ lệ chiều cao cột bị phóng đại (`2.0x`) khi cắt trục tung tại `83.0`, đồng thời tạo biểu đồ đối chứng hai bên bằng `matplotlib` (`yerr=stds`).
4. **Khối kiểm chứng đa seed trên dữ liệu thật (`measure_multiseed_variance`):** Chạy 5 hạt giống ngẫu nhiên liên tiếp (`seed = 42..46`) cho `LogisticRegression` và `RandomForestClassifier` qua `5-fold StratifiedKFold` trên `datasets/telecom_churn.csv` để in ra `mean_auc`, `std_auc`, `best_seed_cherrypick` và `worst_seed`.

## Đọc kết quả thực tế

Khi chạy `examples/paper-repro/pap-01.py`, các kết quả đầu ra cho thấy ranh giới rõ ràng giữa bằng chứng thật và ảo giác số liệu:

1. **Bảng kiểm toán `audit_paper_benchmark_table` (so với `Baseline-B = 84.5 +- 0.5, 18M params`):**
   - `Method-X (No std)`: đạt `85.1` (`+0.6` điểm) nhưng `acc_std = 0.0` (không báo cáo độ lệch chuẩn) dù tăng lên `45M` tham số -> bị gắn cờ **`RED_FLAG_NO_STD`**.
   - `Method-Y (Noise)`: đạt `84.8 +- 0.7` (`55M` tham số), chỉ nhỉnh hơn `+0.3` nhưng độ lệch chuẩn gộp tới $\sqrt{0.7^2 + 0.5^2} = 0.86$ -> **`snr_ratio = 0.35`** -> **`WITHIN_NOISE`** (hoàn toàn có thể do hên xui).
   - `Method-Z (Strong)`: đạt `86.9 +- 0.4` (`20M` tham số, tăng nhẹ `2M`), chênh lệch `+2.4` điểm -> **`snr_ratio = 3.75`** -> **`SIGNIFICANT_GAIN`** (đáng tin cậy để tái lập).
2. **Độ phóng đại của biểu đồ cắt trục:** Khi so `84.2%` và `85.4%`, mức tăng thực chất là `true_diff_pp = 1.2` điểm phần trăm (`true_relative_gain_pct = 1.43%`), nhưng cắt trục tại `y_min = 83.0` làm thanhProposed cao bằng `truncated_visual_bar_ratio = 2.0x` thanh Baseline.
3. **Dao động đa seed trên `datasets/telecom_churn.csv`:**
   - `LogisticRegression`: `mean_auc = 0.8416`, `std_auc = 0.0019`, dao động từ `0.8388` đến `0.8446` (`+0.0058`).
   - `RandomForest(d=6)`: `mean_auc = 0.8261`, `std_auc = 0.0036`, dao động từ `0.8205` đến **`0.8311`** (chênh `0.0106` giữa seed may mắn nhất và seed xui nhất!). Nếu chỉ chọn seed đẹp nhất, người viết có thể thổi phồng thêm hẳn `0.005` điểm AUC so với trung bình thật.

## AI Coding Practice

Khi nhờ AI tóm tắt một bài báo hoặc kiểm tra bảng/biểu đồ kết quả trước khi cài đặt lại, hãy yêu cầu xuất đúng phiếu đọc 3 lượt và kiểm định SNR:

```text
Hãy đóng vai chuyên gia thẩm định bài báo AI và đọc bản nháp/tóm tắt paper sau theo quy trình 3 lượt:
1. Tóm tắt thành PaperCard gồm: Bài toán (1 câu), Ý tưởng cốt lõi (1 câu), Kích thước Input/Output từng khối chính, Giả thiết ngầm định, và Rủi ro tái lập.
2. Viết hàm Python audit_paper_benchmark_table(df) nhận các cột [method, acc_mean, acc_std, params_m, is_proposed] để tính biên độ thắng so với baseline mạnh nhất và tỷ số SNR = margin / sqrt(std_1^2 + std_2^2). Gắn cờ RED_FLAG_NO_STD nếu thiếu std, WITHIN_NOISE nếu SNR < 1.0.
3. Kiểm tra các biểu đồ trong bài xem có cắt trục tung hay thiếu thanh sai số không.
```

**Checklist kiểm chứng phân tích/code AI tạo ra:**
- [ ] AI có trích xuất chính xác hình dạng Tensor đầu vào/ra (như `(B, D) -> (B, 1)`) thay vì chỉ diễn giải chung chung từ Abstract không?
- [ ] Bảng thẩm định có tính công thức SNR kết hợp phương sai $\sqrt{\sigma_{\text{prop}}^2 + \sigma_{\text{base}}^2}$ thay vì so sánh cứng mỗi điểm trung bình không?
- [ ] Có tách riêng phần kiểm tra chi phí tham số (`params_m`) / thời gian suy luận đi kèm mức tăng độ chính xác không?
- [ ] Khi thử nghiệm lại bằng code, kết quả có chạy trên tối thiểu `5` seed hoặc `5` fold để xuất `mean +- std` không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Ngoài việc kiểm tra `SNR` và gốc trục tung, một nhà nghiên cứu hoặc kỹ sư AI dày dạn kinh nghiệm còn soi hai lỗi thống kê tinh vi trong các bảng kết quả học máy:

1. **Vấn đề đa kiểm định (Multiple Comparisons / Winner's Curse):** Nếu một nhóm thử `30` biến thể kiến trúc hoặc `50` cấu hình siêu tham số khác nhau trực tiếp trên cùng tập kiểm thử chuẩn (ví dụ `CIFAR-10` hay tập `Test` cố định) rồi chỉ báo cáo kết quả tốt nhất trong bảng chính, xác suất tìm được một mô hình thắng `+0.5%` hoàn toàn do may mắn tăng lên rất cao. Khi gặp mô hình thắng sát nút trên một tập test nhỏ ($N < 1,000$), nên kiểm tra bằng **Paired Bootstrap Test** hoặc **5x2cv Paired t-test** (so sánh từng cặp fold trên cùng cách chia dữ liệu) thay vì chỉ nhìn `mean +- std` độc lập.
2. **Thiên lệch đơn vị của Baseline cũ:** Nhiều bảng kết quả chép lại con số của các Baseline từ bài báo xuất bản cách đó `3 - 5` năm (vốn train với optimizer cũ, không có Cosine LR schedule, không có regularization hiện đại hoặc tiền xử lý khác), rồi tự chạy phương pháp mới trên thiết lập hiện đại. Khoảng cách thắng lợi trong bảng lúc đó phản ánh tiến bộ của **quy trình huấn luyện (training recipe)** chứ chưa chắc đến từ kiến trúc mới của bài báo. Đây chính là cầu nối trực tiếp sang bài `pap-02` về phân tích Ablation Study và Baseline công bằng.

## Tài liệu chính thức và tham khảo

- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (`d2l`), *Dive into Deep Learning* (Đọc hiểu kiến trúc, sơ đồ tensor và thiết lập thực nghiệm chuẩn).
- Stanford CS231n (`cs231n`), *Convolutional Neural Networks for Visual Recognition* (Phân tích kiến trúc, kích thước tensor, chi phí tham số và kiểm tra huấn luyện).
