---
id: fnd-08
slug: data-visualization
course: foundations
order: 8
title: Trực quan hóa dữ liệu
englishTitle: Data Visualization
difficulty: beginner
estimatedMinutes: 12
prerequisites: [fnd-02, fnd-03, fnd-06]
tags: [matplotlib, visualization, eda]
sources: [matplotlib-docs, islp]
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** Trực quan hóa dữ liệu trong giai đoạn phân tích khám phá (EDA) là cách biến bảng số thô thành biểu đồ bằng Matplotlib để quan sát trực tiếp phân phối, xu hướng và bất thường.

**Dùng để làm gì?** Hai tập dữ liệu có cùng trung bình, độ lệch chuẩn và hệ số tương quan `r` vẫn có thể mang hình dạng trái ngược: đường thẳng gọn gàng, đường cong parabol, hoặc bị kéo lệch bởi một điểm ngoại lai. Biểu đồ giúp phát hiện lệch phân phối, ngoại lai và đa cộng tuyến trước khi huấn luyện mô hình.

**Bản chất hoạt động:** Giao diện hướng đối tượng `fig, axes = plt.subplots(...)` tách khung tổng thể (`Figure`) khỏi từng ô đồ thị (`Axes`), giúp xếp nhiều góc nhìn trên một bảng kiểm tra từ một biến đơn lẻ đến ma trận nhiều biến.

![Sơ đồ 4 loại biểu đồ cốt lõi trong EDA với Matplotlib](/diagrams/fnd-08.svg)

**Quan sát hình:** Bốn thẻ là bốn biểu đồ nền tảng trong EDA: `1. Histogram` chia cột đếm tần suất xem độ lệch 1 biến; `2. Boxplot` hiển thị tứ phân vị `Q1, Q2, Q3` và chấm đỏ `Outlier` ngoài `1.5 x IQR`; `3. Scatter Plot` vẽ cặp `(x, y)` kèm đường xu hướng; `4. Heatmap` tô màu ma trận `d x d` để nhận diện đa cộng tuyến.

**Khi nào nên sử dụng?** Chọn biểu đồ theo câu hỏi phân tích (đặt `MPLBACKEND="Agg"` và gọi `plt.close(fig)` khi chạy không màn hình):

| Câu hỏi cần kiểm tra | Biểu đồ nên chọn | Lưu ý nhanh |
| --- | --- | --- |
| Phân phối 1 biến lệch hay nhiều đỉnh? | `Histogram` | Chọn `bins` vừa phải |
| So sánh nhóm hoặc bắt điểm ngoại lai? | `Boxplot` | Bắt điểm ngoài `1.5 * IQR` |
| Hai biến liên hệ tuyến tính hay phi tuyến? | `Scatter plot` | Giảm `alpha` khi điểm dày |
| Cặp đặc trưng nào tương quan mạnh? | `Heatmap` | Hợp khoảng `3` đến `25` cột |

**Ví dụ đơn giản nhất:** Với 9 giá trị giờ tự học `[2, 4, 5, 6, 7, 8, 9, 11, 20]`, `analyze_1d_distribution(..., bins=3)` chia thành 3 khoảng biên `[2.0, 8.0, 14.0, 20.0]` với tần suất `[5, 3, 1]`, còn Boxplot tính `Q1 = 5.0`, `Q3 = 9.0`, `IQR = 4.0`, ngưỡng trên `15.0` và bắt đúng điểm ngoại lai `20.0`.

<!-- tier:core -->

## Cơ chế hoạt động

Giao diện hướng đối tượng `fig, axes = plt.subplots(rows, cols)` tách biệt khung tổng thể `Figure` (nơi đặt kích thước, `suptitle` và lưu ảnh) khỏi từng ô đồ thị `Axes` (nơi đặt dữ liệu, nhãn trục và `legend`). Bốn biểu đồ cốt lõi trả lời bốn câu hỏi phân tích khác nhau:

| Biểu đồ | Lệnh Matplotlib | Đối tượng phân tích | Mục tiêu kiểm tra |
| --- | --- | --- | --- |
| Histogram | `ax.hist(x, bins)` | 1 biến số liên tục | Độ lệch, nhiều đỉnh, quyết định biến đổi log hoặc chuẩn hóa |
| Boxplot | `ax.boxplot(x)` | 1 biến theo các nhóm | Tứ phân vị `Q1, Q2, Q3`, so sánh nhóm và bắt ngoại lai |
| Scatter plot | `ax.scatter(x, y)` | 2 biến số liên tục | Quan hệ tuyến tính, phi tuyến, cụm và điểm dị biệt |
| Heatmap | `ax.imshow(R)` | Ma trận tương quan `(d, d)` | Đặc trưng dự báo mạnh và đa cộng tuyến giữa các cột đầu vào |

Một quy trình vẽ EDA chuẩn gồm năm bước: lọc `NaN` cục bộ trước khi vẽ, khởi tạo `subplots` (kèm backend `Agg` khi chạy không màn hình), khảo sát đơn biến (Histogram, Boxplot), khảo sát đa biến (Scatter, Heatmap), rồi gọi `fig.tight_layout()` và `plt.close(fig)` để giải phóng RAM.

## Công thức cần nhớ

Với vector đặc trưng liên tục $x \in \mathbb{R}^n$ (`n >= 1`, $\max(x) > \min(x)$) chia làm `B >= 1` khoảng đều nhau trong **Histogram**, độ rộng khoảng $w_{\text{bin}}$, các biên $b_k$ và tần suất $c_k$ đếm theo hàm chỉ báo $\mathbf{1}(\cdot)$ được xác định bởi:

$$
w_{\text{bin}} = \frac{\max(x) - \min(x)}{B}, \qquad b_k = \min(x) + k \cdot w_{\text{bin}}, \qquad c_k = \sum_{i=1}^{n} \mathbf{1}(x_i \in I_k)
$$

Khoảng thứ $k < B$ lấy nửa mở $[b_{k-1}, b_k)$, riêng khoảng cuối $I_B = [b_{B-1}, b_B]$ đóng cả hai đầu để không sót giá trị $\max(x)$, bảo đảm $\sum_{k=1}^B c_k = n$.

Trong **Boxplot**, gọi $Q_1, Q_2, Q_3$ lần lượt là phân vị thứ 25, 50 (trung vị) và 75. Khoảng tứ phân vị $\text{IQR}$ và hai ngưỡng Tukey phát hiện điểm ngoại lai là:

$$
\text{IQR} = Q_3 - Q_1, \qquad L_{\text{lower}} = Q_1 - 1.5 \cdot \text{IQR}, \qquad L_{\text{upper}} = Q_3 + 1.5 \cdot \text{IQR}
$$

`IQR` đo độ trải của `50%` dữ liệu trung tâm nên ít bị méo bởi giá trị cực đoan hơn độ lệch chuẩn. Mọi điểm thỏa mãn $x_i < L_{\text{lower}}$ hoặc $x_i > L_{\text{upper}}$ được vẽ thành điểm ngoại lai rời biệt, còn hai đầu râu của Boxplot kéo tới giá trị nhỏ nhất và lớn nhất nằm gọn trong đoạn $[L_{\text{lower}}, L_{\text{upper}}]$.

Đối với **Scatter plot** và **Heatmap**, hệ số tương quan Pearson $r_{uv} \in [-1, 1]$ giữa hai đặc trưng có phương sai dương $u, v \in \mathbb{R}^n$ (`n >= 2`) được tính bởi:

$$
r_{uv} = \frac{\sum_{i=1}^{n} (u_i - \bar{u})(v_i - \bar{v})}{\sqrt{\sum_{i=1}^{n} (u_i - \bar{u})^2} \sqrt{\sum_{i=1}^{n} (v_i - \bar{v})^2}}
$$

Ghép `d` cột đặc trưng tạo thành ma trận đối xứng $R \in \mathbb{R}^{d \times d}$ có đường chéo chính `R_{jj} = 1`. Nếu thấy cặp đặc trưng đầu vào có giá trị ngoài đường chéo quá cao gần `1` hoặc `-1`, đó là dấu hiệu đa cộng tuyến; ngược lại $r_{uv}$ bằng `0` chỉ nói không có liên hệ *tuyến tính*, không loại trừ đường cong phi tuyến.

## Ví dụ cụ thể

1. **Histogram và Boxplot**: Cho dãy đã sắp xếp `x = [2, 4, 5, 6, 7, 8, 9, 11, 20]` (`n = 9`). Với `B = 3`, độ rộng khoảng `w_bin = (20 - 2) / 3 = 6.0` cho các biên `[2.0, 8.0, 14.0, 20.0]` và tần suất `[5, 3, 1]`. Theo `np.percentile`, chỉ số $m = \frac{p}{100}(n - 1)$ cho `Q1 = x[2] = 5.0`, `Q2 = x[4] = 7.0`, `Q3 = x[6] = 9.0`. Suy ra `IQR = 4.0`, `L_lower = -1.0`, `L_upper = 15.0`, bắt đúng điểm ngoại lai `20.0` (hai râu dừng tại `2.0` và `11.0`).
2. **Tương quan Pearson**: Với `u = [2, 4, 6, 8, 10]` ($\bar{u} = 6.0$) và `v = [5, 3, 7, 9, 11]` ($\bar{v} = 7.0$), tổng bình phương độ lệch mỗi biến đều bằng `40`, tích chéo bằng `36`, cho `r_uv = 36 / 40 = 0.9000`.

## Code minh họa

Đoạn trích từ `examples/foundations/fnd-08.py` tính Histogram, tứ phân vị và lọc điểm ngoại lai theo ngưỡng Tukey:

```python
def analyze_1d_distribution(values: np.ndarray, bins: int = 3) -> dict[str, object]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or bins < 1:
        raise ValueError("Đầu vào phải là vector 1D khác rỗng và bins >= 1.")
    counts, edges = np.histogram(arr, bins=bins)
    q1, median, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    iqr = float(q3 - q1)
    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)
    outliers = arr[(arr < lower_fence) | (arr > upper_fence)]
    return {
        "counts": counts.tolist(),
        "edges": [round(float(e), 4) for e in edges],
        "iqr": round(iqr, 4),
        "outliers": [round(float(v), 4) for v in outliers],
    }
```

- `np.histogram` trả về mảng tần suất `counts` dài `B` và mảng biên `edges` dài `B + 1`.
- `np.percentile(arr, [25.0, 50.0, 75.0])` tính đồng thời cả ba tứ phân vị trên một lượt sắp xếp.
- Mặt nạ logic `(arr < lower_fence) | (arr > upper_fence)` trích xuất toàn bộ điểm ngoại lai mà không dùng vòng lặp.

Xem toàn bộ mã nguồn đã kiểm chứng (gồm `pearson_correlation` và dashboard 4 biểu đồ 120 mẫu dùng `Agg` và `plt.close`) cùng notebook thực hành ở thẻ Code / Notebook bên dưới.

## Khi nào nên dùng và sai lầm thường gặp

Dùng Histogram (kết hợp Boxplot nếu dưới 20 mẫu) để soi phân phối một biến, dùng Boxplot so sánh phân phối cùng đơn vị giữa nhiều nhóm, dùng Scatter plot (giảm `alpha` khi dữ liệu dày) để soi xu hướng hay phần dư hồi quy, và dùng Heatmap khi có khoảng 3 đến 25 cột số.

- **Gọi `plt.show()` trên server không màn hình**: Dễ treo tiến trình; luôn đặt `MPLBACKEND="Agg"`, lưu ảnh qua `fig.savefig` và gọi `plt.close(fig)` chống rò rỉ RAM.
- **Chọn `bins` quá ít hoặc quá nhiều**: Quá ít làm mất đỉnh phân phối, quá nhiều tạo biểu đồ răng cưa nhiễu loạn.
- **Đồng nhất tương quan cao với nhân quả**: Hai biến có thể tương quan vì cùng chịu ảnh hưởng của biến thứ ba, và `r ≈ 0` vẫn có thể là đường parabol rõ rệt.
- **Thiếu `fig.tight_layout()`**: Khiến nhãn trục biểu đồ dưới đè lên tiêu đề biểu đồ trên.

## Kiến thức cần nhớ

- Giao diện hướng đối tượng `fig, axes = plt.subplots(...)` giúp kiểm soát độc lập từng vùng đồ thị `Axes` khi ghép nhiều biểu đồ.
- Histogram kiểm tra hình dạng phân phối qua khoảng đều; Boxplot dùng `Q1, Q2, Q3` và ngưỡng `1.5 * IQR` để bắt điểm ngoại lai.
- Scatter plot và Heatmap tương quan Pearson phơi bày xu hướng phi tuyến, ngoại lai đa biến và đa cộng tuyến trước khi huấn luyện.

<!-- tier:deep -->

## Đào sâu: Bộ tứ Anscombe, nội suy phân vị và chi tiết kỹ thuật Matplotlib

Hiện tượng kinh điển mang tên **bộ tứ Anscombe** gồm bốn tập dữ liệu khác hẳn nhau (một tập tuyến tính sạch, một đường cong parabol, một đường thẳng kèm một điểm ngoại lai cực đoan, và một cột thẳng đứng kèm một điểm lệch) nhưng lại có trung bình, phương sai, đường hồi quy và hệ số tương quan Pearson `r = 0.816` giống nhau đến hai chữ số thập phân. Đây là bằng chứng mạnh mẽ nhất giải thích vì sao bước vẽ Scatter plot không bao giờ được phép bỏ qua trong EDA.

Về mặt tính toán, `np.percentile` của NumPy tính phân vị thứ `p` bằng chỉ số thực $m = \frac{p}{100}(n - 1)$ trên mảng đã sắp xếp: nếu `m` không nguyên, hàm nội suy tuyến tính giữa hai phần tử liền kề `x[floor(m)]` và `x[ceil(m)]`. Tương tự, `np.histogram` dùng nửa khoảng mở bên phải cho mọi bin đầu nhưng bắt buộc dùng đoạn đóng $[b_{B-1}, b_B]$ ở bin cuối cùng để phần tử lớn nhất `max(x)` không bị rơi ra ngoài.

Khi dựng dashboard đa biểu đồ trong Matplotlib, lưu ý rằng lời gọi `fig.colorbar(im, ax=ax_heat)` thực chất tạo thêm một đối tượng `Axes` phụ cho thanh thang màu; do đó một lưới `2 x 2` có colorbar sẽ có `len(fig.axes) == 5`. Trên hệ thống CI hoặc Docker không có GUI, đặt `MPLBACKEND="Agg"` trước khi import `pyplot` và kết thúc bằng `plt.close(fig)` giúp giải phóng bộ nhớ an toàn qua hàng loạt vòng lặp trực quan hóa.

## Tài liệu tham khảo

- Tài liệu chính thức Matplotlib (nguồn `matplotlib-docs`): Pyplot, Histograms, Scatter, Boxplot, Heatmaps và Object-Oriented API (`https://matplotlib.org/stable/`).
- Giáo trình *An Introduction to Statistical Learning: with Applications in Python* (nguồn `islp`), Chương 2, Mục 2.3: Lab Introduction to Python (mục đồ họa với Matplotlib và phân tích khám phá dữ liệu).
