---
id: fnd-08
slug: data-visualization
course: data-science
order: 1
title: Exploratory Data Analysis và trực quan hóa
englishTitle: EDA and Data Visualization
difficulty: beginner
estimatedMinutes: 12
prerequisites: [fnd-03]
tags: [eda, matplotlib, seaborn, visualization]
sources: [matplotlib-docs, seaborn-docs, islp]
libraries: [pandas, matplotlib, seaborn]
objectives:
  - Đặt câu hỏi EDA đúng trên dữ liệu thực tế trước khi huấn luyện mô hình.
  - Vẽ biểu đồ phân phối, boxplot phát hiện ngoại lai, heatmap tương quan bằng matplotlib và seaborn.
  - Đọc biểu đồ để nhận diện phân phối lệch, ngoại lai và mất cân bằng lớp.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Trước khi đưa bảng dữ liệu `datasets/housing_prices.csv` (600 căn nhà, 9 cột) vào bất kỳ mô hình hồi quy nào, bạn cần trả lời các câu hỏi chẩn đoán cốt lõi: biến mục tiêu `price_billion` có bị lệch phải hay chứa căn biệt thự giá đột biến không, giá nhà giữa các quận chênh lệch ra sao, có cột nào bị thiếu dữ liệu hay thừa thông tin (đa cộng tuyến) với nhau không. Chỉ nhìn bảng `.describe()` dễ bỏ sót hình dạng phân phối, các cụm tách biệt hay đường cong phi tuyến. Phân tích khám phá dữ liệu (**EDA**) kết hợp trực quan hóa bằng `matplotlib` và `seaborn` giúp bạn đọc thấu dữ liệu chỉ trong vài phút.

## Lý thuyết đủ dùng

**Bốn câu hỏi EDA cốt lõi và bốn biểu đồ tương ứng:**
- **Phân phối 1 biến có lệch hay nhiều đỉnh không (`Histogram`):** Chia miền giá trị liên tục thành các khoảng `bins` đều nhau để quan sát đỉnh phân phối, độ lệch (`skewness`) và so sánh vị trí trung bình (`mean`) với trung vị (`median`). Khi phân phối lệch phải mạnh (nhiều căn giá vừa, vài căn siêu đắt), `mean` sẽ bị kéo lớn hơn `median`.
- **So sánh nhiều nhóm và bắt điểm ngoại lai (`Boxplot`):** Dựng hộp từ tứ phân vị thứ 25 (`Q1`) đến thứ 75 (`Q3`), vạch giữa là trung vị (`Q2`), và tính khoảng tứ phân vị $\text{IQR} = Q_3 - Q_1$. Hai ngưỡng Tukey $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ tự động đánh dấu mọi điểm vượt biên thành chấm ngoại lai rời biệt.
- **Hai biến số liên hệ tuyến tính hay phi tuyến (`Scatter Plot`):** Vẽ từng cặp `(x, y)` để nhận ra xu hướng tăng/giảm, độ phân tán và các căn ngoại lai nằm tách khỏi đám mây chính (kèm hệ số tương quan Pearson $r \in [-1, 1]$).
- **Ma trận nhiều biến và đa cộng tuyến (`Heatmap`):** Tô màu ma trận tương quan `d x d` giúp nhìn nhanh biến nào kéo giá nhà mạnh nhất và cặp đặc trưng đầu vào nào trùng thông tin nhau (ví dụ `area_m2` và `bedrooms`).

**`matplotlib` vs `seaborn` trong thực hành:** `matplotlib` dùng giao diện hướng đối tượng `fig, axes = plt.subplots(...)` để kiểm soát chi tiết từng ô đồ thị (`Axes`), đặt đường tham chiếu `axvline`, nhãn trục và lưu ảnh headless với backend `Agg` kèm `plt.close(fig)`. `seaborn` xây dựng trên nền `matplotlib`, hỗ trợ truyền thẳng `DataFrame` qua tham số `data=df, x=..., y=...`, vẽ cực nhanh `sns.boxplot` theo danh mục và `sns.heatmap(..., annot=True)` có sẵn thang màu và số trên từng ô.

![Sơ đồ 4 loại biểu đồ cốt lõi trong EDA với Matplotlib](/diagrams/fnd-08.svg)

**Quan sát hình:** Bốn thẻ đại diện cho bốn biểu đồ nền tảng trong EDA: `1. Histogram` chia khoảng đếm tần suất xem độ lệch 1 biến; `2. Boxplot` hiển thị `Q1, Q2, Q3` và bắt điểm đỏ `Outlier` ngoài `1.5 x IQR`; `3. Scatter Plot` vẽ cặp `(x, y)` kèm đường xu hướng `r`; `4. Heatmap` tô màu ma trận `d x d` để phát hiện đa cộng tuyến.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng:** Luôn chạy EDA trước khi thiết kế `Pipeline` tiền xử lý (nhưng chỉ xem phân phối tổng thể và lưu ý đánh giá tách tập ở bước mô hình hóa). Dùng `matplotlib` khi cần tùy biến bố cục dashboard tinh vi; dùng `seaborn` khi muốn vẽ thống kê trực tiếp từ `DataFrame` nhanh gọn.
- **Không nên dùng:** Vẽ Heatmap ma trận tương quan cho bảng có hơn `30` cột (chữ bị chồng chéo không đọc được; lúc đó hãy lọc top-15 cột tương quan cao nhất với nhãn mục tiêu), hoặc quên gọi `plt.close(fig)` trong vòng lặp khiến RAM tăng vọt.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Đọc CSV, tính `skew()`, `corr()`, `groupby().agg()` cho báo cáo EDA | `pd.read_csv`, `.skew()`, `.corr(numeric_only=True)`, `.groupby()` | CSV / URL -> `DataFrame` & bảng tổng hợp | Quên `numeric_only=True` trong `corr()` gây lỗi khi bảng có cột chuỗi như `district` | `Polars` khi dữ liệu hàng triệu dòng |
| `matplotlib` ([tài liệu](https://matplotlib.org/stable/)) | Vẽ Histogram, Scatter Plot và quản lý lưới `Figure`/`Axes` | `plt.subplots`, `ax.hist`, `ax.scatter`, `ax.axvline`, `plt.close` | Mảng NumPy / Series -> `Figure` | Gọi `plt.show()` trên server không màn hình bị treo (cần `MPLBACKEND="Agg"` và `plt.close(fig)`); thiếu `fig.tight_layout()` làm chữ đè nhau | `Plotly` khi cần đồ thị tương tác trên web |
| `seaborn` ([tài liệu](https://seaborn.pydata.org/)) | Vẽ Boxplot phân nhóm và Heatmap ma trận tương quan có chú thích số | `sns.boxplot`, `sns.heatmap`, `sns.set_theme` | `DataFrame` / ma trận tương quan -> `Axes` | Truyền thiếu `hue="district", legend=False` kèm `palette` gây cảnh báo deprecation ở `seaborn >= 0.13` | `matplotlib` thuần khi muốn giảm dependency |

## Workflow thực tế

Quy trình EDA tiêu chuẩn 6 bước trước khi bước vào tiền xử lý dữ liệu:

1. **Kiểm tra cấu trúc tổng quan:** Đọc dữ liệu, kiểm tra `.shape`, `.dtypes`, tỷ lệ thiếu `.isna().sum()` và số dòng trùng lặp `.duplicated().sum()`.
2. **Định lượng độ lệch và ngoại lai đơn biến:** Tính `.skew()` và các ngưỡng Tukey `Q1 - 1.5*IQR`, `Q3 + 1.5*IQR` trên biến mục tiêu và các đặc trưng số chính.
3. **Vẽ Histogram và đường Mean/Median:** Quan sát hình dạng phân phối 1 biến, nhận diện phân phối lệch phải cần cân nhắc biến đổi $\log(1+x)$ ở bước Feature Engineering.
4. **Vẽ Boxplot theo nhóm phân loại:** Dùng `sns.boxplot` so sánh biến mục tiêu theo `district` để kiểm tra sự phân tầng giữa các quận và xác định điểm ngoại lai trong từng nhóm.
5. **Vẽ Scatter Plot và Heatmap tương quan:** Đo mức độ liên hệ giữa từng đặc trưng với mục tiêu và kiểm tra đa cộng tuyến giữa các cột đầu vào (`bedrooms` vs `area_m2`).
6. **Chốt danh sách hành động trước khi chia tập:** Ghi nhận cột cần `SimpleImputer`, cột có ngoại lai lớn cần kiểm tra lại khi đánh giá phần dư, và giải phóng bộ nhớ bằng `plt.close(fig)`.

## Tổng kết nhanh

- Không bao giờ bỏ qua EDA: hai tập dữ liệu có cùng `mean` và `r` vẫn có thể mang hình dạng hoàn toàn khác nhau (như bộ tứ Anscombe).
- Bộ bốn biểu đồ cốt lõi gồm Histogram để xem hình dạng phân phối 1 biến, Boxplot để so sánh nhóm và bắt ngoại lai theo `1.5 * IQR`, Scatter Plot để soi quan hệ cặp biến và Heatmap cho ma trận tương quan đa biến.
- Dùng `seaborn` (`boxplot`, `heatmap`) trực tiếp trên `DataFrame` để tăng tốc EDA, kết hợp `matplotlib` OO API (`fig, axes = plt.subplots(...)`) để tùy biến chi tiết.
- Luôn đặt `MPLBACKEND="Agg"` trong script không màn hình, gọi `fig.tight_layout()` và kết thúc bằng `plt.close(fig)` để chống rò rỉ bộ nhớ.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Mã nguồn đầy đủ tại `examples/data-science/fnd-08.py` thực hiện EDA hoàn chỉnh trên `datasets/housing_prices.csv` qua ba khối:

1. **Khối `eda_summary` (`load_housing_data`, `compute_iqr_outliers`, `summarize_housing_eda`):** Đọc bảng 600 căn nhà (có URL dự phòng cho Colab), tính tứ phân vị `[25%, 50%, 75%]`, hai ngưỡng Tukey `lower_fence`/`upper_fence` để đếm số lượng và giá trị ngoại lai lớn nhất, tính độ lệch `skew()` và bảng tổng hợp `count`, `mean`, `median` theo từng quận.
2. **Khối `matplotlib_plots` (`create_matplotlib_eda_figure`):** Dựng khung `1 x 2` bằng `plt.subplots(1, 2, figsize=(11, 4.2))`; ô trái vẽ Histogram `price_billion` kèm đường trung bình (nét đứt đỏ) và trung vị (nét chấm xanh); ô phải vẽ Scatter `area_m2` vs `price_billion` kèm đường xu hướng bậc 1 từ `np.polyfit` và hệ số `r`.
3. **Khối `seaborn_plots` (`create_seaborn_eda_figure`):** Sắp xếp quận theo trung vị giảm dần để vẽ `sns.boxplot` rõ xu hướng phân tầng, sau đó vẽ `sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1.0, vmax=1.0)` trên 7 cột số. Cuối hàm `main()` đóng cả hai Figure bằng `plt.close()`.

## Đọc kết quả thực tế

Khi chạy `examples/data-science/fnd-08.py` trên `datasets/housing_prices.csv`, output thực tế thu được như sau:

1. **Phân phối lệch phải và ngoại lai (`price_billion` và `area_m2`):**
   - `price_billion` có `skewness = 1.0339` (lệch phải rõ): `Q1 = 5.057`, `Median = 6.792`, `Q3 = 8.797` tỷ (`IQR = 3.74`). Với ngưỡng trên `14.408` tỷ, Boxplot phát hiện `7` căn ngoại lai có giá lên tới `23.0` tỷ.
   - `area_m2` có `skewness = 1.6944` (lệch phải mạnh): `Q1 = 62.175`, `Median = 78.25`, `Q3 = 93.05 m2` (`IQR = 30.875`). Với ngưỡng trên `139.363 m2`, phát hiện `8` căn ngoại lai rộng tới `260.0 m2`. Đây chính là nhóm nhà cao cấp từng gây sai số ngoại suy lớn khi dùng cây quyết định.
2. **Tương quan tuyến tính với `price_billion`:** `area_m2` có tương quan dương mạnh nhất với `r = +0.8255`, tiếp theo là `bedrooms` đạt `+0.6002`, `bathrooms` đạt `+0.5238`, còn `distance_km` có tương quan âm rõ `r = -0.4954` do càng xa trung tâm giá càng giảm. Hai cột `house_age` (`-0.1324`) và `floor` (`+0.0732`) có liên hệ tuyến tính yếu hơn.
3. **Phân tầng giá nhà theo quận:** Xếp theo trung vị giảm dần gồm `Quan 1` đạt `9.696` tỷ qua `74` căn, `Quan 3` đạt `8.516` tỷ qua `85` căn, `Binh Thanh` đạt `7.588` tỷ qua `112` căn, `Quan 7` đạt `6.615` tỷ qua `115` căn, `Thu Duc` đạt `5.348` tỷ qua `144` căn và `Go Vap` đạt `5.134` tỷ qua `70` căn.
4. **Đối tượng đồ thị hợp lệ:** `Matplotlib Axes = 2`, còn `Seaborn Axes = 3` (gồm 2 ô biểu đồ chính và 1 thanh thang màu colorbar tự sinh bởi `sns.heatmap`).

## AI Coding Practice

```text
Tôi có file CSV datasets/housing_prices.csv gồm các cột số [area_m2, bedrooms, bathrooms, distance_km, house_age, floor, price_billion] và cột phân loại [district, condition].
Hãy viết script Python dùng pandas, matplotlib và seaborn:
1. Viết hàm tính Q1, Median, Q3, IQR và đếm số ngoại lai vượt ngoài [Q1 - 1.5*IQR, Q3 + 1.5*IQR] cho cột số.
2. Vẽ dashboard 2x2 lưu thành file PNG (không gọi plt.show() để chạy headless): Histogram price_billion có đường mean/median, Boxplot price_billion theo district đã sắp xếp theo median, Scatter area_m2 vs price_billion tô màu theo district, và Heatmap tương quan các cột số.
3. Nhớ gọi fig.tight_layout() và plt.close(fig) sau khi lưu ảnh.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có truyền `numeric_only=True` vào `df.corr()` để không bị lỗi khi gặp cột chuỗi `district` / `condition` không?
- [ ] AI có xử lý backend `Agg`, lưu file qua `fig.savefig(...)` và gọi `plt.close(fig)` thay vì treo ở `plt.show()` không?
- [ ] Khi vẽ `sns.boxplot` kèm `palette`, AI có truyền `hue="district", legend=False` theo chuẩn `seaborn 0.13+` để tránh cảnh báo deprecation không?
- [ ] Biểu đồ có đủ tiêu đề, nhãn trục có đơn vị rõ ràng (`m2`, `tỷ đồng`) và `fig.tight_layout()` chống đè chữ không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Tại sao không bao giờ được bỏ qua biểu đồ Scatter dù chỉ số thống kê trông rất rõ ràng? Hiện tượng kinh điển **bộ tứ Anscombe** gồm bốn tập dữ liệu có hành vi hình học trái ngược hoàn toàn (tuyến tính sạch, đường cong parabol, đường thẳng kèm 1 điểm ngoại lai kéo lệch, và cột thẳng đứng kèm 1 điểm dị biệt) nhưng lại cho cùng giá trị trung bình, phương sai và hệ số tương quan Pearson $r = 0.816$. Nếu chỉ nhìn bảng số mà không vẽ biểu đồ, bạn sẽ chọn sai mô hình ngay từ bước đầu.

Về chi tiết kỹ thuật khi tính phân vị và dựng biểu đồ: `np.percentile(arr, [25, 50, 75])` sử dụng chỉ số nội suy $m = \frac{p}{100}(n - 1)$ trên mảng đã sắp xếp; nếu bảng chứa `NaN`, bắt buộc lọc `.dropna()` trước khi tính nếu không `np.percentile` sẽ trả về toàn `NaN` (hoặc dùng `np.nanpercentile`). Trong `seaborn.heatmap`, việc gắn `vmin=-1.0, vmax=1.0` kết hợp bảng màu phân kỳ như `coolwarm` cố định màu trắng trung tính tại đúng mốc tương quan `0`, giúp mắt người không bị đánh lừa khi so sánh ma trận giữa các tập dữ liệu khác nhau.

## Tài liệu chính thức và tham khảo

- Matplotlib Developers (`matplotlib-docs`), *Object-Oriented API, Histograms, Boxplots và Scatter plots*.
- Seaborn Developers (`seaborn-docs`), *Statistical data visualization*: `sns.boxplot`, `sns.heatmap`, `sns.histplot`.
- Gareth James et al. (`islp`), *An Introduction to Statistical Learning: with Applications in Python*, Chương 2, Mục 2.3: Graphics and EDA.
