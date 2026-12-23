---
id: fnd-03
title: pandas và đọc ghi CSV, JSON, Parquet
format: lecture
---

Bảng có cột `ma_can` giữ mã căn hộ `"007"`, `"012"` và cột `ngay_ban` kiểu ngày. Lưu ra CSV, đọc lại bằng `pd.read_csv`: mã căn thành số 7 và 12, ngày bán thành chuỗi chữ. Không có lỗi nào, chỉ là dữ liệu đã khác.

```figure
/images/fig/py/py-csv.png | Cùng một bảng, hai đường đi. CSV chỉ chứa chữ, nên khi đọc pandas phải đoán kiểu: 007 trông như số. Parquet lưu cả kiểu từng cột, nên đọc lại đúng như lúc ghi.
```

Bài này đi qua bốn việc hay làm với bảng trong pandas: đọc ghi đúng kiểu, chọn dòng, gom nhóm, và chuyển sang NumPy.

## CSV chỉ lưu chữ

File CSV là văn bản: mỗi dòng một bản ghi, các ô cách nhau bằng dấu phẩy. Kiểu cột không được ghi lại, nên `read_csv` đoán từ nội dung. Muốn giữ kiểu thì nói rõ khi đọc:

```python
pd.read_csv(path, dtype={"ma_can": str},
            parse_dates=["ngay_ban"])
```

Ba định dạng hay gặp:

- **CSV**: đọc được bằng mắt, mở được bằng Excel, nhưng không giữ kiểu.
- **JSON Lines**: mỗi dòng một đối tượng JSON, cũng là chữ, dài hơn vì lặp tên cột ở mọi dòng.
- **Parquet**: lưu theo cột, nén, kèm kiểu từng cột.

Với bảng giá nhà 600 dòng trên máy viết bài, CSV khoảng 25 KB, JSON Lines khoảng 92 KB, Parquet khoảng 17 KB. Kích thước đổi theo phiên bản thư viện; thứ tự thì ổn định hơn.

## Chọn dòng: iloc và loc

`.iloc` chọn theo vị trí, giống cắt danh sách Python: `iloc[0:2]` lấy vị trí 0 và 1, **không** lấy 2. `.loc` chọn theo nhãn và lấy **cả hai đầu**: `loc[0:2]` lấy nhãn 0, 1 và 2.

Trên bảng giá nhà, hai lệnh cho 2 dòng và 3 dòng. Sau khi lọc hay sắp xếp, nhãn không còn trùng vị trí, nên hai lệnh có thể lấy những dòng khác hẳn nhau.

## Gom nhóm: điền chỗ thiếu theo quận

Cột `distance_km` thiếu 12 ô, hai trong số đó ở Quận 1. Điền bằng trung vị cả bảng, 5,835 km, thì hai căn này nằm xa hơn mọi căn Quận 1 có số liệu (xa nhất 3,42 km). Điền bằng trung vị **của quận đó** hợp lý hơn.

Tính tay trên bảy căn ví dụ:

| Quận | distance_km | Sau khi điền |
| --- | --- | --- |
| Quận 7 | 6, trống, 9, 8 | trống thành 8 |
| Gò Vấp | 4, 5, trống | trống thành 4,5 |

Trung vị Quận 7 của (6, 8, 9) là 8; của Gò Vấp (4, 5) là 4,5. Trong pandas:

```python
med = df.groupby("district")["distance_km"]
df["distance_km"] = df["distance_km"].fillna(
    med.transform("median"))
```

`transform` trả về một giá trị cho **mỗi dòng**, cùng độ dài với bảng, nên điền thẳng được. `agg` trả về một dòng cho **mỗi nhóm**, dùng để tóm tắt:

```figure
/images/fig/py/py-zone.png | Mỗi chấm là một căn, vạch cam là trung vị giá mỗi m² của vùng, đúng bảng groupby của ví dụ. Trung vị không cho thấy độ trải: ở Trung tam, giá mỗi m² chạy từ khoảng 90 đến hơn 160 triệu.
```

## Sang NumPy: cẩn thận ddof

Cột `area_m2` cho độ lệch chuẩn 27,3602 qua pandas và 27,3374 qua NumPy. Cả hai đúng, chỉ khác mẫu số:

$$
s = \sqrt{\frac{\sum (x_i - \bar x)^2}{n - \mathrm{ddof}}}
$$

pandas mặc định `ddof=1` (chia $n - 1$), NumPy mặc định `ddof=0` (chia $n$). Kiểm tra: $27{,}3374 \cdot \sqrt{600/599} \approx 27{,}3602$, khớp tới chữ số làm tròn.

## Khi nào dùng

- Lưu bảng giữa các bước xử lý của chính mình: Parquet.
- Trao đổi với người khác hay công cụ khác: CSV, kèm `dtype=` và `parse_dates=` khi đọc.
- Điền thiếu theo nhóm: `groupby(...).transform(...)`; tóm tắt theo nhóm: `agg`.
- So sánh thống kê giữa pandas và NumPy: ghi rõ `ddof`.

## Tự kiểm tra

**1.** Bảng `d` có nhãn dòng 10, 11, 12, 13. `d.loc[10:12]` có mấy dòng, và `d.iloc[0:2]` lấy những nhãn nào?

> [!solution] Lời giải
> `d.loc[10:12]` lấy nhãn 10, 11, 12: 3 dòng. `d.iloc[0:2]` lấy vị trí 0 và 1, tức nhãn 10 và 11.

**2.** Bảng `district_zone` quên dòng Bình Thạnh. Sau `pd.merge(df, district_zone, on="district", how="left")`, số dòng có đổi không, và các căn Bình Thạnh nhận `zone` gì?

> [!solution] Lời giải
> Số dòng vẫn bằng `df` vì `how="left"` giữ mọi dòng bên trái và mỗi quận chỉ có một dòng bên phải. Các căn Bình Thạnh nhận `zone` trống (`NaN`). Kiểm tra bằng `df["zone"].isna().sum()` ngay sau khi ghép.

**3.** Với dãy 2, 4, 6, pandas và NumPy cho độ lệch chuẩn bao nhiêu?

> [!solution] Lời giải
> Trung bình 4, tổng bình phương độ lệch $4 + 0 + 4 = 8$. pandas chia $n - 1 = 2$: $\sqrt{4} = 2$. NumPy chia $n = 3$: $\sqrt{8/3} \approx 1{,}633$.

## Thực hành với code

CSV đoán lại kiểu, Parquet giữ kiểu:

```snippet
csv_types
```

```output
ma_can sau CSV: [7, 12]
ma_can sau Parquet: ['007', '012']
ma_can sau CSV có dtype=str: ['007', '012']
ngay_ban còn là ngày? CSV: False | Parquet: True
ngay_ban với parse_dates: True
```

Đọc bảng giá nhà và so `iloc` với `loc`:

```snippet
io_formats
```

```output
Shape: (600, 9) | Số ô thiếu theo cột: {'distance_km': 12, 'house_age': 18, 'condition': 10}
iloc[0:2] số dòng: 2 | loc[0:2] số dòng: 3
```

Điền thiếu theo quận rồi ghép bảng vùng:

```snippet
clean_merge
```

Chuyển sang NumPy và so `ddof`:

```snippet
to_numpy
```

```output
X shape: (600, 6), dtype: float64 | y shape: (600,), dtype: float64
area_m2 std: pandas(ddof=1) = 27.3602 vs numpy(ddof=0) = 27.3374
```

Chạy file để xem bảng tóm tắt theo vùng và kích thước ba file.

> [!deep] Đào sâu: vì sao Parquet nhỏ và đọc nhanh
> CSV và JSON lưu theo dòng: muốn lấy 2 cột trong 200 cột vẫn phải đọc hết văn bản. Parquet lưu từng cột liền nhau, nên `pd.read_parquet(path, columns=["area_m2", "price_billion"])` chỉ đọc hai cột đó.
>
> Một cột có cùng kiểu và nhiều giá trị lặp (như `district`) cũng nén tốt hơn nhiều so với văn bản trộn lẫn.

> [!deep] Đào sâu: bảng lớn hơn bộ nhớ
> pandas nạp cả bảng vào RAM. Khi bảng lớn hơn bộ nhớ, có hai hướng: đọc từng phần bằng `pd.read_csv(path, chunksize=...)`, hoặc dùng Polars, thư viện bảng đọc được Parquet và CSV theo kiểu lười (`scan_parquet`, `scan_csv`), chỉ tính khi cần kết quả.

> [!sources]
> - pandas 3.0, [IO tools](https://pandas.pydata.org/docs/user_guide/io.html), [Indexing and selecting data](https://pandas.pydata.org/docs/user_guide/indexing.html), [Group by](https://pandas.pydata.org/docs/user_guide/groupby.html) và [Series.std](https://pandas.pydata.org/docs/reference/api/pandas.Series.std.html).
> - Polars, [User guide](https://docs.pola.rs/), phần Lazy API.
