---
id: fnd-03
slug: pandas-data-handling
course: python-practical
order: 3
title: pandas và đọc ghi CSV, JSON, Parquet
englishTitle: pandas & Tabular I/O
difficulty: beginner
estimatedMinutes: 12
prerequisites: [fnd-01, fnd-02]
tags: [pandas, csv, json, parquet, dataframe]
sources: [pandas-docs, polars-docs]
libraries: [pandas, pyarrow]
objectives:
  - Đọc, kiểm tra và lưu dữ liệu bảng qua CSV, JSON và Parquet bằng pandas.
  - Thực hiện lọc, groupby, merge và kiểm tra kiểu dữ liệu không bị cảnh báo chained assignment.
  - Biết khi nào chuyển sang Polars khi bảng lớn vượt vài triệu dòng.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Dữ liệu thực tế trong doanh nghiệp hiếm khi là một ma trận số sạch sẽ. Bảng `datasets/housing_prices.csv` gồm `600` căn nhà có lẫn số thực (`area_m2`), số nguyên (`bedrooms`, `floor`), chuỗi chữ (`district`, `condition`) và cả các ô bị thiếu dữ liệu (`NaN` ở `distance_km`, `house_age`, `condition`). Ngoài file CSV, dữ liệu còn thường được lưu dưới dạng JSON (khi lấy từ REST API) hoặc Parquet (trong kho dữ liệu hiện đại). Bạn cần dùng `pandas` để đọc ghi đúng định dạng, kiểm tra kiểu dữ liệu, gộp nhóm thống kê, nối bảng phụ và xuất ra ma trận NumPy sạch sẽ cho mô hình ML.

## Lý thuyết đủ dùng

**`DataFrame` và `Series`:** `Series` là một cột dữ liệu 1 chiều có gắn nhãn chỉ số (`index`), còn `DataFrame` là bảng 2 chiều ghép nhiều cột có thể mang `dtype` khác nhau (`int64`, `float64`, `str`/`object`).

**Đọc ghi ba định dạng bảng phổ biến (`CSV`, `JSON`, `Parquet`):**
- **CSV (`pd.read_csv`, `.to_csv(..., index=False)`):** Phổ biến nhất, mở xem trực tiếp bằng trình soạn thảo văn bản nhưng không lưu chặt `dtype` (ngày tháng bị biến thành chuỗi) và tốn dung lượng ổ cứng.
- **JSON / JSON Lines (`pd.read_json`, `.to_json(orient="records", lines=True)`):** Dễ trao đổi qua web API, nhưng lặp lại tên khóa ở mọi dòng nên kích thước file phình to gấp nhiều lần CSV.
- **Parquet (`pd.read_parquet`, `.to_parquet(..., engine="pyarrow")`):** Định dạng lưu trữ theo cột có nén của hệ sinh thái `pyarrow`, bảo toàn nguyên vẹn `dtype`, đọc cực nhanh theo từng cột được chọn và dung lượng nhỏ hơn rõ rệt so với CSV và JSON.

**Truy xuất an toàn, `groupby`, `merge` và xuất NumPy:**
- **`.loc` vs `.iloc`:** `.loc[a:b, col]` truy xuất theo **tên nhãn** và lấy **cả hai đầu** `a` và `b`; còn `.iloc[a:b, j]` truy xuất theo **vị trí số nguyên** từ `0` và **bỏ qua** vị trí cuối `b`. Khi sửa giá trị theo điều kiện, luôn viết một bước `df.loc[cond, "col"] = val` và tạo bản sao bằng `.copy()` để tránh lỗi gán dây chuyền (chained assignment).
- **`groupby` & `merge`:** Dùng `groupby("col").agg(...)` để tổng hợp bảng tóm tắt theo nhóm; dùng `groupby("col")[target].transform(...)` để giữ nguyên số dòng khi tạo cột hoặc điền khuyết theo nhóm (trong EDA hoặc sau khi đã tách `train`/`test`); dùng `pd.merge(left, right, on="key", how="left")` để ghép bảng tra cứu mà không làm mất bản ghi chính.
- **Chuyển sang NumPy và lưu ý `ddof`:** Khi mọi cột đặc trưng đã sạch `NaN`, gọi `df[num_cols].to_numpy(dtype=np.float64)` để lấy ma trận `(n, d)`. Lưu ý `.std()` của `pandas` mặc định chia cho `n - 1` (`ddof=1`), khác với mặc định `ddof=0` của NumPy.

![Sơ đồ luồng xử lý dữ liệu bảng trong Pandas](/diagrams/fnd-03.svg)

**Quan sát hình:** Hình minh họa quy trình biến bảng `DataFrame` thô có `NaN` thành ma trận số sạch: khối 1 kiểm tra bảng thô bằng `.isna().sum()`; khối 2 sao chép bằng `.copy()`, sửa an toàn qua `.loc`, điền khuyết theo nhóm bằng `groupby().transform()`, tạo đặc trưng mới và ghép bảng qua `pd.merge(..., how="left")`; khối 3 xuất mảng `X` và `y` sạch `NaN` bằng `.to_numpy(float64)`.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng `pandas`:** Đọc ghi CSV/JSON/Parquet, khám phá bảng kích thước nhỏ đến vài trăm nghìn dòng (vừa RAM), tổng hợp `groupby`, nối bảng `merge` và chuẩn bị đầu vào cho `scikit-learn`.
- **Nên chuyển sang `Polars` hoặc `chunksize`:** Khi bảng dữ liệu vượt vài triệu dòng hoặc lớn hơn RAM, `pandas` xử lý đơn luồng khá tốn bộ nhớ; hãy chuyển sang **Polars** (viết bằng Rust, chạy đa luồng và lazy evaluation trên Arrow/Parquet) hoặc dùng `pd.read_csv(..., chunksize=...)` để đọc từng lô.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Đọc ghi bảng, kiểm tra `NaN`, lọc `.loc`/`.iloc`, `groupby`, `merge` | `read_csv`, `read_json`, `read_parquet`, `groupby`, `merge`, `to_numpy` | File hoặc URL -> `DataFrame` | Quên `index=False` khi `to_csv` tạo cột `Unnamed: 0`; viết gán dây chuyền `df[cond][col] = val` không lưu được thay đổi | `Polars` khi dữ liệu vài triệu dòng trở lên |
| `pyarrow` ([tài liệu](https://arrow.apache.org/docs/python/)) | Engine đọc ghi định dạng cột nén Parquet cho `pandas` | `engine="pyarrow"` trong `to_parquet` / `read_parquet` | `DataFrame` <-> file `.parquet` | Thiếu gói `pyarrow` gây `ImportError` khi lưu/đọc Parquet | `fastparquet` hoặc `Polars` tích hợp sẵn Arrow |

## Workflow thực tế

Quy trình 6 bước chuẩn khi đọc ghi và xử lý bảng bằng `pandas`:

1. **Đọc dữ liệu có fallback an toàn:** Dùng đường dẫn tương đối cục bộ `Path(...)` nếu tồn tại, ngược lại dùng URL dữ liệu thô để notebook chạy mượt trên Colab.
2. **Kiểm tra schema ngay sau khi đọc:** Gọi `.shape`, `.dtypes`, `.isna().sum()` và `.duplicated().sum()` để phát hiện sớm cột bị ép nhầm sang chuỗi hoặc thiếu dữ liệu.
3. **Chọn định dạng lưu trữ trung gian hợp lý:** Lưu bảng trung gian bằng Parquet (`engine="pyarrow"`) thay cho CSV hoặc JSON để giảm dung lượng và giữ nguyên `dtype`.
4. **Sao chép và sửa đổi không chained assignment:** Gọi `.copy()` trước khi biến đổi, dùng `.loc[mask, col] = ...` để cập nhật giá trị một bước.
5. **Tổng hợp và làm giàu bảng:** Dùng `groupby().agg()` để báo cáo theo nhóm, `pd.merge(..., how="left")` để ghép metadata vùng/danh mục.
6. **Kiểm tra `NaN` trước khi xuất NumPy:** Xác nhận không còn giá trị thiếu rồi mới xuất `.to_numpy(dtype=np.float64)` đưa vào bước mô hình hóa.

## Tổng kết nhanh

- Dùng `pandas` cho bảng từ nhỏ đến vừa (dưới vài trăm nghìn dòng); khi bảng vượt vài triệu dòng hoặc sát ngưỡng RAM, hãy chuyển sang `Polars` để tận dụng đa luồng và lazy execution.
- Parquet (với `pyarrow`) nén dữ liệu nhỏ hơn CSV và JSON nhiều lần, đồng thời bảo toàn nguyên vẹn `dtype` khi đọc lại.
- Phân biệt `.loc` (theo nhãn, lấy cả hai đầu) với `.iloc` (theo vị trí nguyên, bỏ đầu phải), và luôn sửa bảng qua `.loc[cond, col] = val` trên bản sao `.copy()`.
- Luôn nhớ `.std()` của `pandas` dùng `ddof=1`, khác với `ddof=0` mặc định của NumPy và `StandardScaler`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Mã nguồn đầy đủ nằm tại `examples/python-practical/fnd-03.py`, tổ chức thành ba khối chính:

1. **Khối `io_formats` (`load_housing_dataframe`, `benchmark_io_roundtrip`):** Đọc `datasets/housing_prices.csv` (fallback sang GitHub raw nếu thiếu file cục bộ), rồi ghi vào thư mục tạm `tempfile.TemporaryDirectory()` dưới 3 định dạng CSV, JSON Lines (`lines=True`) và Parquet (`engine="pyarrow"`), đọc lại cả 3 để đo dung lượng byte và kiểm tra `dtype` của cột `floor`.
2. **Khối `clean_merge` (`enrich_housing_with_districts`):** Tạo bản sao bằng `.copy()`, điền khuyết phục vụ bước tổng hợp EDA trên bảng sạch bằng `groupby("district")[col].transform("median")` và `df.loc[df["condition"].isna(), "condition"] = "Trung binh"`, tạo đặc trưng `price_per_m2_million` và ghép bảng tra cứu vùng `zone` bằng `pd.merge(..., on="district", how="left")`.
3. **Khối `to_numpy` (`extract_numeric_arrays`):** Xuất 6 cột số sang ma trận `X` `(600, 6)` và vector `y` `(600,)` kiểu `float64`, kèm kiểm tra chặn lỗi nếu vẫn còn `NaN`, đồng thời đối chiếu trực tiếp `std(ddof=1)` của `pandas` với `np.std(..., ddof=0)`.

## Đọc kết quả thực tế

Khi chạy `examples/python-practical/fnd-03.py` trong `.venv` trên `datasets/housing_prices.csv`, output thực tế thu được như sau:

1. **Tổng quan bảng dữ liệu:** `Shape: (600, 9)` với 3 cột thiếu dữ liệu là `distance_km` (`12` ô), `house_age` (`18` ô) và `condition` (`10` ô).
2. **So sánh kích thước 3 định dạng I/O:**
   - `parquet` (`pyarrow`): chỉ tốn `16774 bytes` (nhỏ nhất).
   - `csv`: tốn `25103 bytes` (lớn hơn Parquet ~50%).
   - `json` (JSON Lines): phình lên `91754 bytes` (gấp `5.47` lần Parquet do lặp lại tên cột ở cả 600 dòng).
   - Cả ba định dạng đều giữ được `shape = (600, 9)` và `floor_dtype = int64` khi đọc lại.
3. **Đối chiếu `.iloc` vs `.loc`:** `df_raw.iloc[0:2]` trả về `2` dòng (chỉ số 0 và 1), trong khi `df_raw.loc[0:2]` trả về `3` dòng (nhãn 0, 1 và 2).
4. **Thống kê theo vùng (`groupby` + `merge`):** Khu vực `Trung tam` (`Quan 1`, `Quan 3`, `159` căn) đạt giá trung bình `9.25 tỷ` (`119.99 triệu/m2`), vượt xa `Khu Dong` (`144` căn, `5.43 tỷ`, `66.44 triệu/m2`) và `Khu Bac` (`70` căn, `5.27 tỷ`, `66.82 triệu/m2`).
5. **Xuất NumPy và `ddof`:** Thu được `X shape: (600, 6), dtype: float64` và `y shape: (600,), dtype: float64`. Độ lệch chuẩn `area_m2` của `pandas` (`ddof=1`) là `28.3748` nhỉnh hơn một chút so với `28.3512` của NumPy (`ddof=0`).

## AI Coding Practice

```text
Tôi có file CSV datasets/housing_prices.csv và muốn chuyển đổi định dạng sang Parquet để đọc nhanh hơn, đồng thời tổng hợp thống kê theo quận bằng pandas.
Hãy viết script Python dùng pandas và pyarrow:
1. Đọc datasets/housing_prices.csv (có URL GitHub dự phòng) và kiểm tra shape, dtypes, số lượng NaN mỗi cột.
2. Lưu dữ liệu ra file Parquet (engine="pyarrow", index=False) trong thư mục tạm và so sánh dung lượng byte với CSV.
3. Tạo cột price_per_m2 = (price_billion * 1000) / area_m2 trên bản sao .copy() (không sửa bảng gốc), dùng groupby("district") tính count, mean và median của price_per_m2.
4. Nếu có ô condition thiếu, dùng df.loc[df["condition"].isna(), "condition"] = "Trung binh" (không dùng chained assignment).
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có truyền `index=False` khi gọi `to_csv` và `to_parquet` để không sinh thêm cột chỉ số rác không?
- [ ] Khi lọc hoặc sửa dữ liệu, AI có gọi `.copy()` và dùng `.loc[cond, col] = val` thay vì viết gán dây chuyền `df[cond][col] = val` hay `inplace=True` trên slice không?
- [ ] AI có kiểm tra tên thư viện `pyarrow` khi xuất Parquet và không hardcode đường dẫn máy cá nhân không?
- [ ] Lưu ý chống rò rỉ dữ liệu: nếu chuẩn bị huấn luyện mô hình ML (`ml-02`), AI có nhớ phải `train_test_split` trước khi tính trung vị điền khuyết không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Từ **pandas 3.0** trở đi, cơ chế **Copy-on-Write (CoW)** trở thành mặc định nhằm loại bỏ hành vi mơ hồ giữa `view` và `copy` ở các phiên bản cũ. Mọi `DataFrame` hay `Series` sinh ra từ phép cắt lát hoặc lọc đều cư xử như bản sao độc lập ở mức logic, nghĩa là sửa một biến con sẽ không bao giờ âm thầm làm thay đổi bảng gốc, đồng thời những cú pháp gán dây chuyền như `df[df["district"] == "Quan 1"]["floor"] = 5` sẽ thất bại vì gán vào một đối tượng tạm thời bị hủy ngay sau câu lệnh. Viết gán một bước bằng `df.loc[df["district"] == "Quan 1", "floor"] = 5` là quy chuẩn bắt buộc.

Về hiệu năng lưu trữ và mở rộng sang **Polars**: CSV và JSON lưu theo hàng (row-oriented), nên dù bạn chỉ cần đọc 2 cột `area_m2` và `price_billion` từ một bảng 200 cột, hệ thống vẫn phải giải mã toàn bộ văn bản của cả 200 cột. Ngược lại, **Parquet** lưu theo từng cột (columnar storage) kết hợp nén theo kiểu dữ liệu đồng nhất (dictionary encoding cho chuỗi lặp như `district`, bit-packing cho số nguyên), giúp bạn chỉ đọc đúng các cột cần dùng (column pruning) và tiết kiệm 2 đến 6 lần dung lượng đĩa. Khi kích thước bảng thực tế vượt quá vài triệu dòng hoặc chạm ngưỡng RAM khả dụng, `pandas` xử lý từng thao tác theo kiểu eager trên đơn luồng có thể trở thành nút cổ chai; lúc này **Polars** (xây dựng trên định dạng bộ nhớ Apache Arrow, hỗ trợ lazy query planner tối ưu hóa truy vấn và chạy song song trên mọi nhân CPU) là phương án thay thế trực tiếp hiệu quả nhất.

## Tài liệu chính thức và tham khảo

- pandas Developers (`pandas-docs`), *10 minutes to pandas*, *IO tools (CSV, JSON, Parquet)*, *Indexing and selecting data*, *Copy-on-Write (CoW)*.
- Polars Developers (`polars-docs`), *Polars User Guide*: Lazy API, Parquet scanning và so sánh kiến trúc với pandas.
- Apache Arrow Developers, *PyArrow Documentation*: `pyarrow.parquet` và chuẩn bộ nhớ cột.
