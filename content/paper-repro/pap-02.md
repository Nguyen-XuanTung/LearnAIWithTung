---
id: pap-02
slug: ablation-baselines-limitations
course: paper-repro
order: 2
title: Phân tích Ablation Study, Baseline và Limitations
englishTitle: Ablation Study, Baselines & Limitations
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [pap-01, ev-03]
tags: [ablation-study, baseline, limitations]
sources: [d2l, islp]
libraries: [pandas, scikit-learn, matplotlib]
objectives:
  - Đọc bảng Ablation Study để xác định thành phần nào thực sự tạo cải thiện và thành phần nào chỉ làm phức tạp thêm.
  - Kiếm tra tính công bằng của Baseline (cùng dataset split, cùng ngân sách tuning, không cherry-pick metric).
  - Đánh giá Limitations và chi phí tính toán trước khi quyết định đưa ý tưởng paper vào dự án thật.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Một đề xuất kiến trúc hoặc pipeline mới thường đi kèm hai bảng cốt lõi: **Bảng so sánh với Baseline** (khẳng định mô hình đề xuất vượt trội các phương pháp cũ) và **Bảng Ablation Study** (bóc tách từng mô-đun để chứng minh thành phần nào cũng hữu ích). Tuy nhiên, một cái bẫy rất phổ biến trong nghiên cứu và dự án thực tế là **Baseline chưa được tinh chỉnh (under-tuned baseline)** hoặc các mô-đun phức tạp ghép thêm thực chất không tạo cải thiện vượt độ lệch chuẩn khi đem so với một Baseline đơn giản được tinh chỉnh công bằng. Nếu không kiểm tra kỹ Ablation và **Limitations** theo từng phân khúc dữ liệu, đội ngũ kỹ thuật dễ đưa một hệ thống cồng kềnh, chậm gấp đôi vào sản xuất nhưng lại kém hơn cả mô hình tuyến tính chuẩn. Bài học này trình bày phương pháp thẩm định Ablation Study, kiểm chứng Baseline công bằng và soi Limitations trên dữ liệu thật.

## Lý thuyết đủ dùng

Khi đọc và kiểm nghiệm phần thực nghiệm của một paper, ta cần rà soát ba trụ cột sau:

1. **5 Dấu hiệu của Baseline thiếu công bằng (Unfair Baseline Red Flags):**
   - **Bất đối xứng siêu tham số (Hyperparameter Asymmetry):** Mô hình đề xuất được quét tinh chỉnh kỹ lưỡng (Optuna/GridSearch), trong khi Baseline để mặc định yếu (ví dụ `LogisticRegression(C=0.002)` điều chuẩn quá mạnh gây underfitting, hoặc `LGBM(max_depth=1)`).
   - **Khác biệt Feature / Augmentation:** Mô hình mới dùng thêm bộ đặc trưng nâng cao hoặc augmentation mạnh rồi gán toàn bộ mức tăng điểm cho kiến trúc mới.
   - **Lệch cách chia tập hoặc rò rỉ dữ liệu:** Mô hình mới có OOF/Validation rò rỉ hoặc dùng khác tập chia so với con số Baseline chép từ bài cũ.
   - **Chọn lọc hạt giống (Seed cherry-picking)** và **chọn metric có lợi** mà bỏ qua `LogLoss` hay độ trễ suy luận.
2. **Đọc và kiểm chứng Bảng Ablation Study (Leave-One-Out / Incremental):**
   - Một bảng Ablation trung thực giữ nguyên **cùng CV split, cùng ngân sách tuning, cùng hạt giống**, rồi lần lượt tắt từng thành phần (`w/o Component A`, `w/o Component B`) để đo đóng góp biên $\Delta_{\text{abl}} = \text{Score}(\text{w/o } A) - \text{Score}(\text{Full})$ kèm thời gian chạy `cv_time_ms`.
   - **Nguyên tắc Occam:** Nếu tắt một thành phần mà điểm `CV` không giảm (hoặc thậm chí **tăng** lên) trong khi thời gian chạy giảm đi đáng kể, thành phần đó là gánh nặng dư thừa cần cắt bỏ.
3. **Phân tích Limitations định lượng:**
   - Mọi mô hình chỉ được hiểu rõ giới hạn khi cắt lát kết quả OOF theo từng phân khúc nghiệp vụ (`subgroup_auc`, `subgroup_logloss`), đo độ nhạy theo cỡ mẫu và cân đối chi phí tính toán. Một mô hình có `AUC` toàn cục `0.836` hoàn toàn có thể chỉ đạt `AUC ~0.75` bên trong từng nhóm hợp đồng riêng lẻ nếu phần lớn khả năng phân biệt đến từ việc phân tách giữa các nhóm.

![Sơ đồ thẩm định Ablation Study, Baseline công bằng và Limitations](/diagrams/pap-02.svg)

**Quan sát hình:** Khối 1 minh họa thực nghiệm trên `telecom_churn.csv`: so với `Weak_Baseline (LogReg C=0.002)` (`0.8248`), `Proposed Hybrid` (`0.8365`) tạo ra khoảng cách ảo `+0.0117`; nhưng khi tinh chỉnh công bằng `Fair_Tuned_Baseline (LogReg C=0.5)` (`0.8393`), khoảng cách đảo chiều thành **`-0.0028`**. Khối 2 hiển thị bảng Ablation Leave-One-Out cho thấy bỏ từng thành phần (`Domain Ratios`, `OOF_TE`, `LGBM Branch`) đều cải thiện nhẹ cả `AUC` lẫn `LogLoss` và chạy nhanh gần gấp đôi (`115.6 ms` so với `215.6 ms`). Khối 3 thể hiện kiểm tra Limitations theo từng phân khúc `contract_type`.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Bắt buộc áp dụng mỗi khi đọc phần Experiments/Ablation của paper AI hoặc trước khi phê duyệt đưa một pipeline phức tạp từ PoC vào hệ thống chính thức.
- **Hạn chế:** Trên tập dữ liệu nhỏ (`800` dòng), phương sai giữa các fold ($\sigma \approx 0.024$) lớn hơn các chênh lệch nhỏ (`0.002`), nên cần nhìn đồng thời cả `LogLoss`, thời gian suy luận và tính ổn định qua nhiều fold thay vì đuổi theo từng phần nghìn `ROC-AUC`.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html)) | Dựng `Pipeline` bật/tắt thành phần Ablation, `VotingClassifier` và chạy `StratifiedKFold` | `StratifiedKFold`, `VotingClassifier`, `LogisticRegression`, `roc_auc_score`, `log_loss` | `(X, y)` -> `cv_auc_mean`, `cv_auc_std`, `oof_logloss` | Truyền danh sách fold khác nhau giữa các dòng Ablation làm sai lệch `delta_vs_full` | `StackingClassifier` |
| `lightgbm` ([tài liệu](https://lightgbm.readthedocs.io/)) | Đóng vai nhánh phi tuyến trong mô hình đề xuất phức hợp | `LGBMClassifier` | Ma trận đặc trưng -> xác suất | Để mặc định `max_depth=-1, num_leaves=31` trên `640` mẫu train dễ overfit nặng | `XGBClassifier`, `HistGradientBoostingClassifier` |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Tổng hợp bảng Ablation (`delta_vs_full`, `cv_time_ms`) và cắt lát Limitations theo `groupby` | `DataFrame`, `groupby` | Dự đoán OOF + nhãn -> bảng phân tích từng nhóm | So sánh tốc độ `time.perf_counter()` trên từng fold mà không tắt log của LightGBM (`verbose=-1`) | `Polars` |
| `matplotlib` ([tài liệu](https://matplotlib.pydata.org/stable/)) | Trực quan hóa thanh sai số `cv_auc_mean +- cv_auc_std` của Ablation | `ax.barh`, `ax.errorbar` | Bảng Ablation -> biểu đồ đối chứng | Quên sắp xếp các thanh theo mức độ phức tạp hoặc bỏ qua thanh `std` | `seaborn.pointplot` |

## Workflow thực tế

1. **Tái lập Baseline dưới cùng điều kiện dữ liệu và CV:** Đặt `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cố định chung cho mọi mô hình.
2. **Kiểm tra giả thuyết Baseline công bằng:** So sánh `Proposed_Complex` lần lượt với `Weak_Baseline` (thiếu tuning) và `Fair_Tuned_Baseline` (tune hợp lý trên cùng không gian dữ liệu) để xem khoảng cách công bố còn giữ được hay biến mất.
3. **Thiết kế bảng Ablation Leave-One-Out đầy đủ:** Chạy phiên bản `Full_Proposed`, rồi tắt riêng từng khối (`w/o_Domain_Ratios`, `w/o_OOF_TE`, `w/o_LGBM_Branch`), ghi lại cả `cv_auc_mean`, `cv_auc_std`, `oof_logloss`, `delta_vs_full` và `cv_time_ms`.
4. **Áp dụng quy tắc cắt tỉa (Pruning):** Mọi khối không chứng minh được đóng góp dương rõ rệt đều bị loại bỏ để quay về cấu trúc gọn nhẹ nhất.
5. **Chạy Limitations Audit trên phân khúc con:** Nhóm dự đoán OOF theo thuộc tính nghiệp vụ (`contract_type`), kiểm tra `subgroup_auc` và `subgroup_logloss` để nhận diện vùng yếu trước khi báo cáo.

## Tổng kết nhanh

- Khoảng cách ấn tượng trong bài báo có thể chỉ đến từ **Baseline chưa được tune**; luôn kiểm chứng với **Fair Tuned Baseline** trên cùng split và cùng ngân sách tuning trước khi tin kết quả.
- Một **Ablation Study** chuẩn phải đo đóng góp biên khi bật/tắt từng thành phần đơn lẻ kèm độ lệch chuẩn (`std`) và chi phí thời gian (`cv_time_ms`).
- Khi thực nghiệm trên `telecom_churn.csv` cho thấy bỏ từng mô-đun phức tạp (`Domain Ratios`, `OOF_TE`, `LGBM Branch`) lại cho `CV AUC` cao hơn (`0.8393` vs `0.8365`), `LogLoss` thấp hơn (`0.4266` vs `0.4302`) và nhanh gấp đôi, ta phải dũng cảm chọn **Baseline tinh gọn**.
- Phân tích **Limitations** bằng cách cắt lát OOF theo từng phân khúc (`Month-to-month`, `One year`, `Two year`) giúp phát hiện hiện tượng điểm toàn cục cao (`0.836`) nhưng khả năng phân biệt nội nhóm khiêm tốn hơn (`0.755 - 0.773`).

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/paper-repro/pap-02.py` thiết kế một thí nghiệm đối chứng thực tế trên `datasets/telecom_churn.csv` qua ba khối:

1. **Khối Pipeline có công tắc Ablation (`DomainFeatureAdder`, `build_ablation_pipeline`):** Sử dụng hai tham số `use_ratios: bool` và `use_te: bool` để bật/tắt sạch sẽ cặp tỷ lệ `fee_per_gb`, `tickets_per_month` và biến `contract_te` (chạy 5-fold OOF nội bộ chống leakage) mà không làm thay đổi cấu trúc CV bên ngoài.
2. **Khối kiểm chứng Baseline công bằng (`compare_unfair_vs_fair_baseline`):** Đối chiếu `Proposed_Complex (FE+TE+Hybrid)` (kết hợp `LogisticRegression` và `LGBMClassifier` qua `VotingClassifier(weights=[0.7, 0.3])`) với hai Baseline: `Weak_Baseline (LogReg C=0.002)` và `Fair_Tuned_Baseline (LogReg C=0.5)`.
3. **Khối chạy Ablation Study & Limitations (`run_ablation_study`, `audit_subgroup_limitations`):** Chạy 5 biến thể tuần tự trên cùng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, đo `cv_auc_mean`, `cv_auc_std`, `oof_logloss`, `delta_vs_full`, `cv_time_ms`, sau đó cắt lát dự đoán OOF theo từng `contract_type`.

## Đọc kết quả thực tế

Khi chạy `examples/paper-repro/pap-02.py` trên `datasets/telecom_churn.csv` (`800` mẫu), kết quả thực nghiệm minh họa sắc nét một trường hợp "paper phức tạp thua baseline được tune đúng":

1. **Đối chứng Baseline yếu vs Baseline tune công bằng:**
   - `Weak_Baseline (LogReg C=0.002)`: `cv_auc_mean = 0.8248 +- 0.0211`. Nếu tác giả chỉ báo cáo dòng này, `Proposed_Complex` (`0.8365 +- 0.0237`) sẽ công bố mức thắng **`+0.0117`** (`+1.17%` AUC).
   - `Fair_Tuned_Baseline (LogReg C=0.5)`: đạt ngay **`0.8393 +- 0.0242`** (`claimed_gap_vs_this = -0.0028`). Chỉ bằng việc chỉnh đúng hằng số điều chuẩn `C = 0.5` của Logistic Regression, Baseline đơn giản đã xóa sạch hoàn toàn khoảng cách mà hệ thống phức tạp tuyên bố!
2. **Đọc bảng Ablation Study (5-Fold CV):**
   - `Full_Proposed (FE+TE+Hybrid)`: `AUC = 0.8365 +- 0.0237`, `LogLoss = 0.4302`, `cv_time = 215.6 ms`.
   - `w/o_Domain_Ratios`: `AUC = 0.8389`, `LogLoss = 0.4280` (`delta = +0.0024`).
   - `w/o_OOF_TE`: `AUC = 0.8383`, `LogLoss = 0.4281` (`delta = +0.0018`).
   - `w/o_LGBM_Branch (Only LogReg+FE)`: `AUC = 0.8383`, `LogLoss = 0.4284` (`delta = +0.0017`).
   - `Fair_Tuned_Baseline (Raw LogReg)`: **`AUC = 0.8393`**, **`LogLoss = 0.4266`** (`delta = +0.0027`), thời gian chạy chỉ **`115.6 ms`** (gần gấp đôi tốc độ của `Full_Proposed`).
   - Kết luận kỹ thuật: trên bảng nhỏ `800` dòng có quan hệ chủ đạo gần tuyến tính theo `tenure_months`, `contract_type` và `support_tickets`, cả 3 thành phần thêm vào đều không tạo giá trị ròng vượt qua độ lệch chuẩn `0.024`.
3. **Phát hiện Limitations theo phân khúc hợp đồng:**
   - `Month-to-month` (`408` khách, `churn_rate = 42.40%`): `subgroup_auc = 0.7551`, `subgroup_logloss = 0.5855`.
   - `One year` (`214` khách, `churn_rate = 14.95%`): `subgroup_auc = 0.7727`, `subgroup_logloss = 0.3624`.
   - `Two year` (`178` khách, `churn_rate = 3.93%`): `subgroup_auc = 0.7652`, `subgroup_logloss = 0.1559`.
   - Dù AUC toàn bộ tập là `0.8365`, nhưng bên trong từng loại hợp đồng riêng lẻ AUC chỉ đạt `0.755 - 0.773`. Điều này chỉ ra một giới hạn rõ ràng: mô hình học rất tốt sự khác biệt rủi ro giữa các loại hợp đồng, nhưng vẫn thiếu tín hiệu hành vi chi tiết (như lịch sử khiếu nại theo tuần hay biến động lưu lượng sử dụng) để phân tách sâu các khách hàng trong cùng nhóm `Month-to-month`.

## AI Coding Practice

Khi nhờ AI xây dựng thí nghiệm kiểm chứng Ablation Study và tính công bằng của Baseline, hãy yêu cầu khóa chung CV split và đo đồng thời thời gian chạy:

```text
Trên datasets/telecom_churn.csv, hãy viết script Python bằng scikit-learn và lightgbm để kiểm chứng một mô hình đề xuất (FE + OOF TE + Voting LogReg/LGBM):
1. Dùng chung một StratifiedKFold(n_splits=5, shuffle=True, random_state=42) cho toàn bộ thử nghiệm.
2. Đối chứng Proposed_Complex với Weak_Baseline (LogReg C=0.002) và Fair_Tuned_Baseline (LogReg C=0.5).
3. Chạy bảng Ablation Study dạng Leave-One-Out tắt lần lượt từng thành phần (w/o_Domain_Ratios, w/o_OOF_TE, w/o_LGBM_Branch), in ra cv_auc_mean, cv_auc_std, oof_logloss, delta_vs_full và cv_time_ms.
4. Viết hàm audit_subgroup_limitations phân tích subgroup_auc theo từng contract_type trên dự đoán OOF.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] Mọi hàng trong bảng Baseline và Ablation có dùng chung một đối tượng `StratifiedKFold(random_state=42)` để không lẫn nhiễu chia tập không?
- [ ] Bảng Ablation có tắt **mỗi lần một thành phần** (thay vì tắt 2-3 thứ cùng lúc làm rối nguyên nhân) và có đo thời gian chạy không?
- [ ] Baseline đối chứng có được tinh chỉnh hợp lý thay vì cố tình đặt tham số tệ (`C=0.001` hay `max_iter=10`) không?
- [ ] Phần Limitations có kiểm tra hiệu năng nội bộ trên từng phân khúc (`groupby`) thay vì chỉ nhìn điểm tổng toàn tập không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Hiện tượng **"Simplicity Beats Complexity on Small Tabular Data"** thường xuyên xảy ra khi tái lập các paper học sâu hoặc pipeline phức tạp trên tập dữ liệu thực tế có số dòng khiêm tốn ($N < 2,000$): một bài báo công bố chiến thắng trên bộ dữ liệu 500,000 dòng, nhưng khi đem về bài toán doanh nghiệp chỉ có `800` dòng, các khối `Target Encoding` nhiều chiều hay `Gradient Boosted Trees` phân tầng sâu làm tăng phương sai ước lượng nhanh hơn độ giảm bias. Do đó, kiểm chứng **Fair Tuned Baseline** ngay trên đúng tập dữ liệu mục tiêu luôn là bước bắt buộc trước khi quyết định triển khai kiến trúc từ bài báo khoa học.

Một khía cạnh sâu khác trong Ablation Study là phân biệt **Ablation tương tác** và **Ablation cộng dồn**: khi hai mô-đun $A$ và $B$ bổ trợ lẫn nhau (ví dụ `LayerNorm` và `Residual Skip Connection` trong mạng sâu), tắt riêng $A$ hoặc $B$ có thể sụt mạnh trong khi bật cả hai lại ổn định; ngược lại, khi hai đặc trưng $F_1$ và $F_2$ mang thông tin trùng lặp cao (đa cộng tuyến), tắt riêng $F_1$ chỉ giảm rất ít vì $F_2$ gánh thay, dẫn đến ngộ nhận cả hai đều vô ích nếu không chạy thêm dòng tắt cả hai (`w/o_Both_FE`). Thiết kế cả dòng tắt đơn lẻ lẫn dòng tắt nhóm cho ta bức tranh nhân quả chính xác nhất.

## Tài liệu chính thức và tham khảo

- Aston Zhang et al. (`d2l`), *Dive into Deep Learning* (Thiết kế thực nghiệm có đối chứng và kiểm tra đóng góp thành phần).
- Gareth James et al. (`islp`), *An Introduction to Statistical Learning: with Applications in Python*, Chương 5 (*Resampling Methods*) và Chương 6 (*Model Selection & Bias-Variance Trade-Off*).
