---
id: fnd-03
slug: pandas-data-handling
course: foundations
order: 3
title: Pandas và xử lý dữ liệu bảng
englishTitle: Pandas and Data Handling
difficulty: beginner
estimatedMinutes: 25
prerequisites: [fnd-01, fnd-02]
tags: [pandas, dataframe, eda]
sources: [pandas-docs, d2l]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững quy trình làm việc chuẩn với dữ liệu dạng bảng trong Python bằng thư viện Pandas:

1. Phân biệt cấu trúc `Series` (một chiều) và `DataFrame` (hai chiều) kèm chỉ số hàng và tên cột.
2. Truy xuất dữ liệu chính xác theo nhãn với `.loc` và theo vị trí số nguyên với `.iloc`, tránh lỗi gán dây chuyền.
3. Thực hiện phân tích khám phá dữ liệu, gọi tắt là EDA, gồm kiểm tra giá trị thiếu, thống kê mô tả, gom nhóm với `groupby` và ghép bảng bằng `pd.merge`.
4. Chuyển đổi dữ liệu bảng đã làm sạch sang ma trận NumPy $X \in \mathbb{R}^{n \times d}$ và vector mục tiêu $y \in \mathbb{R}^n$ để đưa vào mô hình học máy.

## Kiến thức cần biết

Bài học này kế thừa kiến thức từ bài `fnd-01` (cấu trúc `list`, `dict`, hàm Python) và bài `fnd-02` (mảng nhiều chiều `ndarray`, trục tính toán `axis`, kiểu dữ liệu số trong NumPy). Nếu bạn đã hiểu cách truy cập phần tử và tính trung bình trên mảng NumPy, việc chuyển sang Pandas sẽ rất tự nhiên.

## Bài toán cần giải quyết

NumPy rất mạnh khi toàn bộ dữ liệu là một ma trận số đồng nhất về kiểu dữ liệu. Tuy nhiên, dữ liệu thực tế lưu trong file CSV hoặc cơ sở dữ liệu thường ở dạng bảng hỗn hợp: cột mã sinh viên là chuỗi, cột nhóm lớp là biến phân loại, còn cột giờ tự học, điểm thi và tỷ lệ chuyên cần lại là số thực kèm theo các ô bị bỏ trống (`NaN`).

Nếu bạn nạp thẳng dữ liệu thô đó vào NumPy hay mô hình hồi quy, chương trình sẽ báo lỗi kiểu dữ liệu hoặc sinh ra kết quả `NaN` lan truyền toàn bộ phép tính. Bạn cần một công cụ trung gian cho phép đặt tên từng cột, lọc hàng theo điều kiện, điền khuyết hợp lý theo nhóm, nối thêm thông tin từ bảng khác, rồi mới trích xuất phần đặc trưng số học sạch sang NumPy. Pandas sinh ra để giải quyết đúng bước cầu nối này.

## Ý tưởng cốt lõi

Kiến trúc của Pandas xoay quanh hai đối tượng gắn nhãn là `Series` và `DataFrame`, trong đó phần lưu trữ dữ liệu bên dưới vẫn tận dụng mảng NumPy hiệu năng cao:

- **Series**: Là một mảng một chiều có gắn nhãn chỉ số (`index`) cho từng phần tử, tương ứng với một cột trong bảng. Mỗi `Series` có một kiểu dữ liệu thống nhất (`dtype`), ví dụ `float64` cho điểm số hoặc kiểu chuỗi cho mã sinh viên.
- **DataFrame**: Là một bảng hai chiều gồm $n$ hàng và $p$ cột, có thể hình dung như một từ điển các `Series` dùng chung một bộ chỉ số hàng. Mỗi cột trong `DataFrame` có thể mang kiểu dữ liệu khác nhau.
- **Truy xuất theo nhãn và theo vị trí**: Thuộc tính `.loc[row_label, col_label]` làm việc dựa trên tên nhãn và lấy cả hai đầu khi cắt lát (`slice`), còn `.iloc[row_pos, col_pos]` làm việc dựa trên chỉ số nguyên từ `0` và bỏ qua đầu bên phải giống quy ước của Python và NumPy.
- **Tư duy Split-Apply-Combine với `groupby`**: Chia bảng thành các nhóm rời nhau theo khóa phân loại, áp dụng phép tính trên từng nhóm (như `mean`, `sum` hoặc `transform`), rồi gộp kết quả lại theo đúng chỉ số hàng hoặc theo từng nhóm.

## Công thức toán học

### Biểu diễn bảng hỗn hợp và trích xuất ma trận đặc trưng

Giả sử bảng dữ liệu $D$ gồm $n$ mẫu (hàng) và $p$ cột hỗn hợp kiểu dữ liệu. Sau khi làm sạch và chọn ra $d$ cột đặc trưng số học ($1 \le d \le p$), ta ánh xạ phần số học sang ma trận đặc trưng $X$ và vector biến mục tiêu $y$:

$$
X = \begin{bmatrix} x_{1,1} & x_{1,2} & \dots & x_{1,d} \\ x_{2,1} & x_{2,2} & \dots & x_{2,d} \\ \vdots & \vdots & \ddots & \vdots \\ x_{n,1} & x_{n,2} & \dots & x_{n,d} \end{bmatrix} \in \mathbb{R}^{n \times d}, \qquad y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix} \in \mathbb{R}^{n}
$$

Trong đó:
- $n \ge 1$ là số lượng hàng (mẫu dữ liệu) sau bước lọc hoặc ghép bảng.
- $d \ge 1$ là số lượng cột đặc trưng số được chọn đưa vào mô hình.
- $x_{i,j} \in \mathbb{R}$ là giá trị của đặc trưng thứ $j$ tại mẫu thứ $i$ sau khi đã xử lý toàn bộ giá trị thiếu.
- $y_i \in \mathbb{R}$ là giá trị mục tiêu của mẫu thứ $i$ (hoặc nhãn rời rạc với bài toán phân loại).
- Đầu vào là `DataFrame` đã làm sạch; đầu ra là cặp mảng NumPy `X` có kích thước `(n, d)` và `y` có kích thước `(n,)`, với giả định không còn phần tử `NaN` hay chuỗi ký tự trong các cột được chọn.

### Điền khuyết theo trung bình nhóm

Khi một cột số $c$ bị thiếu vài giá trị nhưng các nhóm phân loại khác nhau có phân phối nền khác nhau, việc điền khuyết theo từng nhóm thường giữ cấu trúc dữ liệu tốt hơn so với lấy trung bình toàn bảng. Gọi $I_g$ là tập chỉ số các hàng thuộc nhóm $g$, và $I_g^{\text{obs}} \subseteq I_g$ là tập các hàng trong nhóm $g$ có giá trị quan sát hợp lệ khác `NaN`. Giá trị sau khi điền khuyết $\hat{x}_{i,c}$ tại hàng $i \in I_g$ được tính như sau:

$$
\hat{x}_{i,c} = \begin{cases} x_{i,c}, & i \in I_g^{\text{obs}} \\ \mu_{g,c} = \dfrac{1}{\lvert I_g^{\text{obs}} \rvert} \sum_{k \in I_g^{\text{obs}}} x_{k,c}, & i \in I_g \setminus I_g^{\text{obs}} \end{cases}
$$

Trong đó:
- $\mu_{g,c} \in \mathbb{R}$ là giá trị trung bình của cột $c$ tính riêng trên các mẫu hợp lệ thuộc nhóm $g$.
- $\lvert I_g^{\text{obs}} \rvert \ge 1$ là số lượng phần tử không bị thiếu trong nhóm $g$ (giả định mỗi nhóm có ít nhất một giá trị quan sát; nếu cả nhóm đều thiếu, cần có phương án dự phòng bằng trung vị toàn cục).
- Đầu vào là cột số có `NaN` và cột khóa nhóm; đầu ra là cột số hoàn chỉnh cùng độ dài $n$.

### Thống kê mô tả và quy ước bậc tự do

Khi gọi `.mean()`, `.var()` và `.std()` trên một cột số có $n \ge 2$ phần tử hợp lệ $x_1, \dots, x_n$:

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2, \qquad s = \sqrt{s^2}
$$

Trong đó:
- $\bar{x} \in \mathbb{R}$ là trung bình mẫu.
- $s^2 \ge 0$ là phương sai mẫu hiệu chỉnh với bậc tự do `ddof=1` (mặc định của Pandas), chia cho $n - 1$ thay vì $n$ như mặc định `ddof=0` của NumPy.
- $s \ge 0$ là độ lệch chuẩn mẫu, có cùng đơn vị đo với $x_i$.

## Ví dụ tính bằng tay

Xét bảng dữ liệu $n = 6$ sinh viên trước khi làm sạch:

| `student_id` | `group` | `study_hours` | `score` | `attendance` |
| --- | --- | --- | --- | --- |
| `SV01` | `A` | `4.0` | `6.0` | `0.80` |
| `SV02` | `A` | `6.0` | `NaN` | `0.85` |
| `SV03` | `A` | `8.0` | `8.0` | `0.90` |
| `SV04` | `B` | `6.0` | `7.0` | `0.85` |
| `SV05` | `B` | `NaN` | `9.0` | `0.95` |
| `SV06` | `B` | `10.0` | `8.0` | `0.90` |

Trong bài toán học có giám sát dự đoán `score`, ta phải giữ nguyên tắc tách biệt đặc trưng đầu vào và biến mục tiêu `y = score`:

1. **Loại bỏ hàng thiếu biến mục tiêu `score`**:
   - Hàng `SV02` bị thiếu nhãn `score = NaN`. Ta **không** điền khuyết `score` bằng trung bình vì như vậy sẽ tạo ra nhãn giả tự bịa làm sai lệch hàm mất mát khi huấn luyện. Thay vào đó, ta loại bỏ `SV02` bằng `dropna(subset=["score"])`, còn lại $n = 5$ mẫu hợp lệ (`SV01`, `SV03`, `SV04`, `SV05`, `SV06`).
2. **Điền khuyết cột đặc trưng `study_hours` theo nhóm**:
   - Nhóm `A` (gồm `SV01`, `SV03`) có đầy đủ giá trị $[4.0, 8.0]$, trung bình nhóm $\mu_{A,\text{hours}} = \frac{4.0 + 8.0}{2} = 6.0$.
   - Nhóm `B` (gồm `SV04`, `SV06`) có các giá trị hợp lệ $[6.0, 10.0]$, trung bình là $\mu_{B,\text{hours}} = \frac{6.0 + 10.0}{2} = 8.0$. Do đó ô thiếu tại `SV05` được điền thành `8.0`.
3. **Tạo đặc trưng mới `effective_hours = study_hours * attendance`** (số giờ học có chuyên cần thực chất; tuyệt đối không dùng cột mục tiêu `score` để tạo đặc trưng đầu vào nhằm tránh rò rỉ biến mục tiêu):
   - Với `SV01`: $4.0 \times 0.80 = 3.2$.
   - Với `SV03`: $8.0 \times 0.90 = 7.2$.
   - Với `SV04`: $6.0 \times 0.85 = 5.1$.
   - Với `SV05` (sau khi điền `study_hours = 8.0`): $8.0 \times 0.95 = 7.6$.
   - Với `SV06`: $10.0 \times 0.90 = 9.0$.
4. **Tính trung bình và phương sai mẫu của cột `study_hours` sau khi làm sạch**:
   - Dãy đầy đủ gồm $n = 5$ mẫu hợp lệ là $[4.0, 8.0, 6.0, 8.0, 10.0]$.
   - Trung bình toàn bảng: $\bar{x} = \frac{4 + 8 + 6 + 8 + 10}{5} = \frac{36}{5} = 7.2$.
   - Độ lệch so với trung bình: $[-3.2, 0.8, -1.2, 0.8, 2.8]$.
   - Tổng bình phương độ lệch: $(-3.2)^2 + 0.8^2 + (-1.2)^2 + 0.8^2 + 2.8^2 = 10.24 + 0.64 + 1.44 + 0.64 + 7.84 = 20.8$.
   - Phương sai theo Pandas (`ddof=1`): $s^2 = \frac{20.8}{5 - 1} = \frac{20.8}{4} = 5.2$, suy ra độ lệch chuẩn $s = \sqrt{5.2} \approx 2.2804$.
   - Phương sai theo mặc định NumPy (`ddof=0`): $\sigma^2 = \frac{20.8}{5} = 4.16$.

Tất cả các con số này khớp hoàn toàn với kết quả chạy từ script `fnd-03.py`.

## Các bước hoạt động

Một pipeline xử lý dữ liệu bảng tiêu chuẩn bằng Pandas thường đi qua năm bước tuần tự:

1. **Đọc và kiểm tra cấu trúc ban đầu**: Gọi `.shape`, `.info()`, `.head()` và `.isna().sum()` để biết số hàng, số cột, kiểu dữ liệu hiện tại và vị trí giá trị thiếu.
2. **Làm sạch và sao chép an toàn**: Tạo bản sao bằng `.copy()`, chuẩn hóa kiểu dữ liệu và xử lý giá trị thiếu (`fillna` theo nhóm bằng `transform` hoặc loại bỏ hàng lỗi bằng `dropna`).
3. **Biến đổi đặc trưng và tổng hợp**: Dùng toán tử vector hóa trên cột để tạo đặc trưng mới, hoặc dùng `groupby` kết hợp `agg` để tóm tắt chỉ số theo từng nhóm.
4. **Ghép bảng liên quan**: Dùng `pd.merge(left, right, on=..., how="left")` khi cần bổ sung thuộc tính từ bảng phụ mà không làm mất bản ghi chính.
5. **Xuất ma trận cho mô hình học máy**: Chọn danh sách cột số đầu vào và biến mục tiêu, chuyển sang mảng `ndarray` qua `.to_numpy(dtype=np.float64)` để truyền vào `scikit-learn` hoặc PyTorch.

## Đọc hiểu code mẫu

File `examples/foundations/fnd-03.py` cài đặt đầy đủ quy trình trên với ba hàm chính:

- **`build_sample_tables()`**: Khởi tạo `students` (kích thước `(6, 5)`) chứa hai giá trị `np.nan` và bảng phụ `groups` chứa tên giảng viên hướng dẫn (`mentor`) cùng chuyên ngành (`track`) cho hai nhóm `A`, `B`.
- **`clean_and_enrich(df_students, df_groups)`**: Đầu tiên kiểm tra `df_students.empty`, loại bỏ các hàng thiếu biến mục tiêu `score` bằng `df_students.dropna(subset=["score"]).copy()` (tránh tạo nhãn giả và tránh làm biến đổi dữ liệu gốc), rồi kiểm tra bảng sau lọc không rỗng. Sau đó, hàm chỉ điền khuyết các cột đặc trưng (`study_hours`) bằng `df.groupby("group")[col].transform("mean")` (kèm dự phòng trung vị toàn cột nếu cả nhóm đều thiếu). Tiếp theo, đặc trưng `effective_hours` được tính bằng phép nhân vector hóa giữa `study_hours` và `attendance` (chỉ dùng các cột đầu vào, không chạm tới cột mục tiêu `score`), rồi ghép thêm thông tin nhóm qua `pd.merge(..., how="left")`.
- **`extract_ml_arrays(df_clean)`**: Chọn ba cột số đầu vào `["study_hours", "attendance", "effective_hours"]` đưa vào ma trận `X` có kích thước `(5, 3)` và lấy cột `score` làm vector mục tiêu `y` có kích thước `(5,)`. Trong hàm `main()`, chương trình cũng in song song phương sai Pandas (`5.2`) và NumPy (`4.16`) để bạn thấy rõ sự khác biệt của tham số `ddof`.

## Khi nào nên sử dụng?

Bạn nên sử dụng Pandas ở giai đoạn đọc dữ liệu từ CSV, Parquet, SQL, kiểm tra chất lượng dữ liệu (EDA), xử lý giá trị thiếu, mã hóa hoặc gom nhóm theo khóa phân loại và ghép nhiều bảng quan hệ.

Ngược lại, khi đã trích xuất xong ma trận số đồng nhất và bước vào vòng lặp huấn luyện mạng neural, nhân ma trận cỡ lớn hoặc xử lý ảnh và âm thanh nhiều chiều, bạn nên chuyển sang NumPy hoặc PyTorch Tensor vì chúng tiêu tốn ít bộ nhớ phụ cho nhãn chỉ số hơn và hỗ trợ tăng tốc GPU. Ngoài ra, nếu bảng dữ liệu lớn vượt quá dung lượng RAM của một máy, bạn cần cân nhắc đọc theo lô (`chunksize`) hoặc chuyển sang công cụ xử lý ngoài bộ nhớ.

## Lỗi thường gặp

- **Điền khuyết biến mục tiêu `y` bằng trung bình hoặc trung vị**: Trong bài toán học có giám sát, việc điền khuyết `y` tự tạo ra các nhãn giả nhân tạo không có trong thực tế, khiến hàm mất mát bị bóp méo và mô hình học theo giá trị nội suy sai lệch. Đối với các hàng thiếu nhãn `y`, cần loại bỏ bằng `dropna(subset=[target_col])` trước khi huấn luyện.
- **Gán dây chuyền (chained assignment)**: Viết `df[df["group"] == "A"]["score"] = 7.0` sẽ kích hoạt lỗi hoặc cảnh báo trong cơ chế Copy-on-Write của Pandas 3.0 vì bạn đang gán trên một bản sao tạm thời. Luôn dùng cú pháp một bước `df.loc[df["group"] == "A", "score"] = 7.0`.
- **Nhầm ranh giới khi cắt lát bằng `.loc` và `.iloc`**: Cú pháp `df.iloc[1:3]` chỉ lấy hai hàng ở vị trí `1` và `2` (không lấy `3`), trong khi `df.loc[1:3]` lại bao gồm cả nhãn `3`. Cần kiểm tra kỹ loại chỉ số đang dùng trước khi cắt dữ liệu.
- **Nhầm `ddof=1` giữa Pandas và NumPy**: Hàm `df["col"].std()` chia cho $n - 1$, còn `np.std(arr)` chia cho $n$. Nếu viết kiểm thử so sánh hai kết quả mà quên đồng bộ `ddof`, giá trị kiểm tra sẽ lệch nhau.
- **Rò rỉ dữ liệu khi điền khuyết trước khi chia tập train/test**: Nếu bạn tính trung bình điền khuyết trên toàn bộ bảng trước khi tách tập kiểm thử, thông tin phân phối của tập test đã lọt sang tập train. Trong bài toán học máy thực tế, cần tính giá trị điền khuyết chỉ từ tập huấn luyện rồi áp dụng sang tập validation và test.
- **Rò rỉ biến mục tiêu (target leakage) khi tạo đặc trưng**: Nếu bạn tạo một đặc trưng trong `X` có sử dụng biến mục tiêu `y` (ví dụ tính `score / study_hours` rồi đưa vào `X` trong khi mô hình đang dự đoán `score`), mô hình sẽ học gian lận trên tập huấn luyện và thất bại ở bước suy luận vì lúc dự đoán chưa biết `score`.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình viết hàm `prepare_housing_features(df_listings, df_districts)` ở phần tương tác bên dưới. Bài tập yêu cầu bạn tự triển khai bước loại bỏ bản ghi thiếu biến mục tiêu `price_billion` trên bản sao an toàn, điền khuyết cột đặc trưng `area_m2` theo trung vị từng quận, tạo đặc trưng dẫn xuất `area_per_room`, ghép bảng phụ và trả về đúng bộ `(merged, X, y)` với kích thước chuẩn của NumPy.

## Tóm tắt

- `Series` là mảng một chiều có nhãn; `DataFrame` là bảng hai chiều gồm nhiều cột có thể khác kiểu dữ liệu.
- Dùng `.loc` khi truy xuất theo tên nhãn (lấy cả hai đầu) và `.iloc` khi truy xuất theo vị trí nguyên (bỏ đầu phải).
- Kết hợp `groupby(...).transform("mean")` với `fillna(...)` để điền khuyết theo từng phân nhóm, và dùng `pd.merge` để ghép bảng theo khóa chung.
- Luôn kiểm tra giá trị thiếu và chuyển cột số sạch sang `ndarray` bằng `.to_numpy(dtype=np.float64)` trước khi huấn luyện mô hình.

## Tài liệu tham khảo

- Tài liệu chính thức Pandas (nguồn `pandas-docs`): User Guide mục 10 minutes to pandas, Indexing and selecting data, Group by, Merge và Working with missing data.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`), Chương 2, Mục 2.2: Data Preprocessing.
