---
id: fnd-03
slug: pandas-data-handling
course: foundations
order: 3
title: Pandas và xử lý dữ liệu bảng
englishTitle: Pandas and Data Handling
difficulty: beginner
estimatedMinutes: 12
prerequisites: [fnd-01, fnd-02]
tags: [pandas, dataframe, eda]
sources: [pandas-docs, d2l]
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** Pandas là thư viện xử lý dữ liệu bảng có gắn nhãn, cung cấp hai cấu trúc cốt lõi là `Series` (một cột 1 chiều gắn chỉ số `index`) và `DataFrame` (bảng 2 chiều gồm nhiều cột có thể mang kiểu dữ liệu khác nhau).

**Dùng để làm gì?** Dữ liệu bảng thực tế từ CSV hay SQL thường chứa lẫn chuỗi, nhãn phân loại và các ô trống `NaN`. Nếu nạp thẳng vào NumPy, các cột khác kiểu sẽ gây lỗi hoặc làm `NaN` lan sang mọi phép tính. Pandas đóng vai trò cầu nối làm sạch bảng thô trước khi trích xuất thành ma trận số cho mô hình học máy.

**Bản chất hoạt động:** `DataFrame` giữ tên cột và chỉ số hàng thống nhất để bạn kiểm tra nhanh ô trống (`.isna().sum()`), truy xuất theo nhãn (`.loc`) hoặc vị trí (`.iloc`), tách bản sao độc lập (`.copy()`) để loại hàng thiếu biến mục tiêu, điền khuyết các cột đặc trưng theo từng nhóm (`groupby().transform()`), ghép thêm bảng phụ (`pd.merge`), rồi xuất ra ma trận số đồng nhất qua `.to_numpy(dtype=np.float64)`.

![Sơ đồ luồng xử lý dữ liệu bảng trong Pandas](/diagrams/fnd-03.svg)

**Quan sát hình:** Quy trình đi từ trái sang phải qua ba giai đoạn: khối 1 nhận `DataFrame` thô `(6, 5)` có kiểu hỗn hợp và ô `NaN`; khối 2 sao chép độc lập với `.copy()`, điền khuyết đặc trưng theo nhóm bằng `groupby("group").transform()`, tạo đặc trưng mới `effective_hours` và ghép bảng qua `pd.merge(..., how="left")`; khối 3 xuất ma trận `X` và vector `y` sạch `NaN` qua `.to_numpy(float64)` sẵn sàng cho `model.fit(X, y)`.

**Khi nào nên sử dụng?** Dùng Pandas khi đọc file bảng, phân tích khám phá (EDA), lọc dữ liệu, tính tổng hợp theo nhóm và nối bảng. Khi mọi đặc trưng đã thành số sạch để đưa vào tính toán ma trận dày đặc hay huấn luyện mạng neural, hãy chuyển sang NumPy `ndarray` hoặc PyTorch Tensor; nếu bảng lớn hơn RAM, hãy đọc theo lô với `chunksize`.

**Ví dụ đơn giản nhất:** Từ bảng 6 sinh viên có `SV02` thiếu nhãn `score` và `SV05` thiếu `study_hours`, ta gọi `dropna(subset=["score"]).copy()` để loại `SV02` (tránh bịa nhãn giả), giữ lại 5 mẫu hợp lệ. Sau đó `groupby("group")["study_hours"].transform("mean")` lấy trung bình nhóm B từ `SV04` (`6.0`) và `SV06` (`10.0`) là `8.0` để điền cho `SV05`, tạo thêm cột `effective_hours = study_hours * attendance`, rồi xuất ra ma trận `X` shape `(5, 3)` và vector `y` shape `(5,)`.

<!-- tier:core -->

## Cơ chế hoạt động

Mỗi cột của `DataFrame` là một `Series` có kiểu dữ liệu riêng (`dtype`), còn toàn bảng dùng chung bộ chỉ số hàng (`index`). Khi truy xuất và chỉnh sửa bảng, bạn phải phân biệt rõ `.loc` và `.iloc`:

| Thuộc tính | Cách đánh chỉ số | Cắt lát `[a:b]` | Gán giá trị an toàn |
| --- | --- | --- | --- |
| `.loc[row, col]` | Theo tên nhãn | Lấy cả hai đầu `a` và `b` | `df.loc[df["group"] == "A", "score"] = 7.0` |
| `.iloc[row, col]` | Theo vị trí nguyên từ `0` | Bỏ qua vị trí cuối `b` | `df.iloc[1:3, 0]` lấy hàng vị trí `1` và `2` |

Một pipeline EDA và làm sạch chuẩn trên Pandas gồm năm bước: kiểm tra kích thước và ô trống (`.shape`, `.info()`, `.isna().sum()`), sao chép độc lập với `.copy()` và loại bỏ hàng thiếu nhãn mục tiêu (`dropna(subset=[target_col])`), điền khuyết các cột đặc trưng theo nhóm (`groupby().transform()`), tạo đặc trưng mới chỉ từ các cột đầu vào và ghép bảng phụ (`pd.merge(..., how="left")` giữ nguyên mọi bản ghi chính, hay `groupby().agg()` để tóm tắt chỉ số từng nhóm), rồi cuối cùng xuất mảng `ndarray` qua `.to_numpy(dtype=np.float64)` sẵn sàng cho `scikit-learn` hoặc PyTorch.

## Công thức cần nhớ

Sau khi làm sạch và chọn `d` cột đặc trưng số từ bảng gồm `n` mẫu hợp lệ (`n >= 1`, `d >= 1`, không còn `NaN` hay chuỗi), ta thu được ma trận đầu vào và vector mục tiêu:

$$
X \in \mathbb{R}^{n \times d}, \qquad y \in \mathbb{R}^{n}
$$

Khi cột đặc trưng số `c` bị thiếu dữ liệu ở một số hàng thuộc nhóm `g`, điền khuyết theo trung bình nhóm tính trên tập các hàng quan sát hợp lệ $I_g^{\text{obs}} \subseteq I_g$ theo quy tắc:

$$
\hat{x}_{i,c} = \begin{cases} x_{i,c}, & i \in I_g^{\text{obs}} \\ \mu_{g,c} = \dfrac{1}{\lvert I_g^{\text{obs}} \rvert} \sum_{k \in I_g^{\text{obs}}} x_{k,c}, & i \in I_g \setminus I_g^{\text{obs}} \end{cases}
$$

Công thức giả định mỗi nhóm có ít nhất một giá trị khác `NaN` ($\lvert I_g^{\text{obs}} \rvert \ge 1$); nếu cả nhóm đều trống, cần dự phòng bằng trung vị toàn cột.

Khi gọi `.mean()`, `.var()` và `.std()` trên cột số có `n >= 2` phần tử hợp lệ, Pandas áp dụng quy ước mẫu hiệu chỉnh với bậc tự do `ddof=1`:

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad s^2 = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})^2
$$

Mẫu số `n - 1` khiến phương sai `s^2` của Pandas lớn hơn một chút so với mặc định `ddof=0` (chia cho `n`) của NumPy, đặc biệt đáng kể khi cỡ mẫu `n` nhỏ.

## Ví dụ cụ thể

Xét bảng 6 sinh viên với `SV02` thiếu `score` và `SV05` thiếu `study_hours`:

1. **Loại hàng thiếu biến mục tiêu**: Không bao giờ điền khuyết `score` vì sẽ tạo nhãn giả; gọi `dropna(subset=["score"])` loại `SV02`, còn lại `n = 5` mẫu hợp lệ.
2. **Điền khuyết đặc trưng theo nhóm**: Nhóm `A` (`SV01`, `SV03`) có `study_hours` là `[4.0, 8.0]`, nhóm `B` (`SV04`, `SV06`) có `[6.0, 10.0]` nên trung bình nhóm `B` là `(6.0 + 10.0)/2 = 8.0`. Ô thiếu của `SV05` được điền thành `8.0`.
3. **Tạo đặc trưng mới**: `effective_hours = study_hours * attendance` cho `SV01` là `3.2`, `SV03` là `7.2`, `SV04` là `5.1`, `SV05` là `7.6`, `SV06` là `9.0`.
4. **Đối chiếu bậc tự do trên `study_hours` (`[4, 8, 6, 8, 10]`)**: Trung bình $\bar{x} = 7.2$, tổng bình phương độ lệch bằng `20.8`. Phương sai Pandas (`ddof=1`) là `20.8 / 4 = 5.2` ($s \approx 2.2804$), còn mặc định NumPy (`ddof=0`) là `20.8 / 5 = 4.16`.

## Code minh họa

Đoạn trích từ `examples/foundations/fnd-03.py` cài đặt quy trình làm sạch, điền khuyết theo nhóm và trích xuất ma trận NumPy:

```python
def clean_and_enrich(df_students: pd.DataFrame, df_groups: pd.DataFrame) -> pd.DataFrame:
    df = df_students.dropna(subset=["score"]).copy()
    for col in ("study_hours", "attendance"):
        group_means = df.groupby("group")[col].transform("mean")
        df[col] = df[col].fillna(group_means)
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    df["effective_hours"] = (df["study_hours"] * df["attendance"]).round(4)
    return pd.merge(df, df_groups, on="group", how="left")

def extract_ml_arrays(df_clean: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    feature_cols = ["study_hours", "attendance", "effective_hours"]
    X = df_clean[feature_cols].to_numpy(dtype=np.float64)
    y = df_clean["score"].to_numpy(dtype=np.float64)
    return X, y
```

- `dropna(subset=["score"]).copy()` loại mẫu thiếu nhãn mà không làm thay đổi bảng gốc.
- `groupby("group")[col].transform("mean")` trả về `Series` cùng độ dài để `fillna` khớp đúng từng hàng, kèm dự phòng trung vị toàn cột.
- `effective_hours` chỉ kết hợp các cột đầu vào, tuyệt đối không chạm vào cột mục tiêu `score`.

Xem toàn bộ mã nguồn đã kiểm chứng (gồm kiểm tra `.loc`/`.iloc` và đối chiếu `ddof`) cùng notebook thực hành ở thẻ Code / Notebook bên dưới.

## Khi nào nên dùng và sai lầm thường gặp

Dùng Pandas khi đọc dữ liệu CSV/Parquet/SQL, khám phá dữ liệu (EDA), điền khuyết theo phân nhóm và ghép nhiều bảng. Khi đã có ma trận số đồng nhất để huấn luyện mạng neural hoặc xử lý ảnh, hãy chuyển sang NumPy hoặc PyTorch Tensor; nếu bảng lớn hơn RAM, hãy đọc theo lô (`chunksize`).

- **Điền khuyết biến mục tiêu `y`**: Tuyệt đối không điền trung bình cho `score` thiếu, vì mô hình sẽ học theo nhãn giả tự bịa.
- **Gán dây chuyền (chained assignment)**: Tránh `df[cond]["col"] = val`; hãy dùng một bước `df.loc[cond, "col"] = val`.
- **Nhầm ranh giới `.loc` và `.iloc`**: `.loc[1:3]` lấy 3 hàng (`1, 2, 3`), còn `.iloc[1:3]` chỉ lấy 2 hàng (`1, 2`).
- **Nhầm `ddof` giữa Pandas và NumPy**: Đồng bộ tham số `ddof` khi kiểm thử chéo giữa hai thư viện.

## Kiến thức cần nhớ

- `Series` là cột 1D gắn nhãn chỉ số; `DataFrame` là bảng 2D gồm các cột có thể khác `dtype`.
- `.loc` truy xuất theo nhãn (lấy cả hai đầu), còn `.iloc` truy xuất theo vị trí nguyên (bỏ đầu phải).
- Dùng `groupby(...).transform(...)` để điền khuyết đặc trưng theo nhóm, `pd.merge` để ghép bảng và `.to_numpy(dtype=np.float64)` để xuất `(X, y)` sạch `NaN`.

<!-- tier:deep -->

## Đào sâu: Copy-on-Write, rò rỉ dữ liệu và rò rỉ biến mục tiêu

Từ Pandas 3.0 trở đi, cơ chế Copy-on-Write (CoW) đảm bảo mọi phép cắt lát hoặc lọc bảng đều hoạt động như bản sao logic tách biệt với bảng gốc khi có thao tác ghi. Chính vì vậy, lối viết gán dây chuyền dạng `df[df["group"] == "A"]["score"] = 7.0` sẽ gán vào một đối tượng tạm thời rồi bị hủy ngay sau đó, không cập nhật được vào `df` và phát sinh cảnh báo hoặc lỗi. Truy cập một bước bằng `df.loc[df["group"] == "A", "score"] = 7.0` là chuẩn bắt buộc để sửa dữ liệu an toàn.

Trong quy trình học máy thực tế, có hai dạng rò rỉ thông tin cực kỳ nguy hiểm liên quan đến tiền xử lý bảng:
- **Rò rỉ dữ liệu (data leakage) khi điền khuyết trước khi tách tập**: Nếu bạn tính trung bình nhóm `groupby("group")[col].transform("mean")` trên toàn bộ bảng rồi mới chia `train`/`test`, thống kê phân phối của tập `test` đã lọt vào tập `train`. Quy trình đúng là tách tập `train`/`test` trước, chỉ tính giá trị điền khuyết từ tập `train`, rồi dùng bảng tra cứu đó áp sang `validation` và `test`.
- **Rò rỉ biến mục tiêu (target leakage)**: Nếu bạn tạo cột đặc trưng mới có sử dụng cột mục tiêu (ví dụ `score / study_hours` trong khi đang dự đoán `score`), mô hình sẽ đạt sai số gần `0` khi huấn luyện nhưng hoàn toàn thất bại lúc suy luận thực tế vì lúc đó chưa hề có `score`.

## Tài liệu tham khảo

- Tài liệu chính thức Pandas (nguồn `pandas-docs`): User Guide mục 10 minutes to pandas, Indexing and selecting data, Group by, Merge và Working with missing data.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`), Chương 2, Mục 2.2: Data Preprocessing.
