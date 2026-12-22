---
id: fnd-08
title: Exploratory Data Analysis và trực quan hóa
format: lecture
---

Trong 600 căn nhà của `housing_prices.csv`, số phòng ngủ có hệ số tương quan 0,60 với giá. Một người kết luận: ngăn thêm một phòng ngủ là nhà đắt lên. Hình dưới cho thấy vì sao kết luận đó vội.

```figure
/images/fig/ds/eda-bedrooms.png | Giá trung vị và diện tích trung vị theo số phòng ngủ. Hai dãy cột tăng gần như cùng nhịp. Nhóm 6 phòng chỉ có 4 căn.
```

Nhà nhiều phòng ngủ đắt hơn chủ yếu vì nó rộng hơn. So những căn cùng diện tích, tương quan giữa số phòng ngủ và giá chỉ còn 0,12.

Phân tích khám phá (EDA, exploratory data analysis) là bước nhìn dữ liệu trước khi xây mô hình: phân phối, ngoại lai, quan hệ giữa các cột, khác biệt giữa các nhóm. Mỗi bước có một loại hình đi kèm.

> [!note] Dữ liệu trong bài
> `housing_prices.csv` là bộ dữ liệu luyện tập của khóa học. Repo chưa ghi nguồn gốc của nó, nên đừng đọc các con số như giá thị trường thật.

## Phân phối: trung bình hay trung vị

```figure
/images/fig/ds/eda-hist.png | Lược đồ giá (histogram). Đa số căn dưới 14 tỷ; vài căn rất đắt kéo đuôi bên phải.
```

Trung bình là 7,05 tỷ, trung vị 6,79 tỷ. Vài căn từ 17 đến 23 tỷ kéo trung bình lên, còn trung vị (căn đứng giữa khi xếp theo giá) gần như không đổi. Phân phối như vậy gọi là **lệch phải**; độ lệch (skewness) của giá là 1,03.

Với phân phối lệch, "giá điển hình" nên báo bằng trung vị.

## Ngoại lai: đánh dấu trước, xóa sau

Quy tắc Tukey dựng hai rào quanh khoảng tứ phân vị $\text{IQR} = Q_3 - Q_1$. Rào dưới là $Q_1 - 1{,}5\,\text{IQR}$, rào trên là $Q_3 + 1{,}5\,\text{IQR}$; điểm nằm ngoài hai rào được đánh dấu là ngoại lai.

Tính tay với giá nhà: $Q_1 = 5{,}06$ và $Q_3 = 8{,}80$, nên $\text{IQR} = 3{,}74$ và rào trên là $8{,}80 + 1{,}5 \cdot 3{,}74 \approx 14{,}41$ tỷ. Có 7 căn vượt rào, cao nhất 23 tỷ.

```figure
/images/fig/ds/eda-scatter.png | Diện tích và giá. Bảy căn vượt rào (ô vuông cam) nằm ngay trên đường xu hướng của các căn còn lại.
```

Bảy căn đó không phải lỗi nhập liệu: sáu căn rộng 210 đến 260 m², căn còn lại 154 m² ở Quận 1. Tính theo giá mỗi m², chúng ở mức 83 đến 110 triệu, quanh trung vị chung 86,6 triệu. Xóa chúng đi là xóa đúng những căn lớn mà mô hình cần học. Rào Tukey chỉ đánh dấu chỗ cần nhìn kỹ.

## Tương quan và cái bẫy của nó

Hệ số tương quan Pearson đo mức hai cột cùng tăng giảm theo đường thẳng:

$$
r = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sqrt{\sum_i (x_i - \bar x)^2}\,\sqrt{\sum_i (y_i - \bar y)^2}}
$$

| Cột | $r$ với giá |
| --- | --- |
| Diện tích | 0,83 |
| Phòng ngủ | 0,60 |
| Phòng tắm | 0,52 |
| Khoảng cách tới trung tâm | −0,50 |
| Tuổi nhà | −0,13 |
| Tầng | 0,07 |

$r$ chỉ nói hai cột đi cùng nhau, không nói cột nào gây ra cột nào. Phòng ngủ và phòng tắm đi cùng diện tích ($r$ với diện tích là 0,67 và 0,56), nên phần lớn tương quan của chúng với giá là của diện tích.

## So các nhóm

```figure
/images/fig/ds/eda-district.png | Giá mỗi m² theo quận. Hộp là khoảng Q1 đến Q3, vạch đậm là trung vị, chấm là căn ngoài rào của từng quận.
```

Diện tích trung vị của sáu quận rất gần nhau, từ 75 đến 81 m². Vì vậy chênh lệch giá giữa các quận đến từ giá mỗi m²: trung vị 124 triệu ở Quận 1, 66 triệu ở Thủ Đức. Hộp thể hiện cả độ trải trong từng quận, điều mà một bảng trung bình che mất.

## Khi nào dùng

- Trước mọi mô hình: kích thước bảng, cột thiếu, phân phối mục tiêu, ngoại lai, tương quan, so nhóm.
- Mỗi ngoại lai cần một lý do trước khi sửa hay xóa: lỗi nhập liệu thì sửa, trường hợp hiếm nhưng thật thì giữ.
- Mỗi tương quan mạnh cần câu hỏi: có cột thứ ba nào đi cùng cả hai không?
- Nếu sau đó tách tập học và tập kiểm tra, mọi con số dùng để biến đổi dữ liệu phải tính lại trên tập học.

## Tự kiểm tra

**1.** Một khu có $Q_1 = 4$ tỷ, $Q_3 = 10$ tỷ. Căn giá 20 tỷ có vượt rào trên không?

> [!solution] Lời giải
> $\text{IQR} = 6$, rào trên $= 10 + 1{,}5 \cdot 6 = 19$. Căn 20 tỷ vượt rào, nên được đánh dấu để xem kỹ: diện tích, vị trí, có nhập sai số không mới quyết định giữ hay sửa.

**2.** Năm căn có giá 3, 4, 5, 6 và 22 tỷ. Trung bình và trung vị là bao nhiêu? Con số nào mô tả "giá điển hình" tốt hơn?

> [!solution] Lời giải
> Trung bình $= 40/5 = 8$ tỷ, trung vị là 5 tỷ. Bốn trong năm căn rẻ hơn trung bình, nên trung vị mô tả căn điển hình tốt hơn. Căn 22 tỷ kéo trung bình lên mà không thay đổi trung vị.

**3.** Khoảng cách tới trung tâm có $r = -0{,}50$ với giá. Khi so những căn cùng diện tích, tương quan mạnh lên thành $-0{,}84$. Vì sao có thể như vậy, khi khoảng cách gần như không liên quan đến diện tích ($r = -0{,}02$)?

> [!solution] Lời giải
> Diện tích giải thích phần lớn chênh lệch giá. Trong tương quan thô, phần đó là nhiễu đối với khoảng cách. Khi bỏ phần do diện tích, phần giá còn lại chủ yếu do vị trí, nên khoảng cách giải thích được nhiều hơn.
>
> Cố định một cột thứ ba có thể làm tương quan yếu đi (phòng ngủ) hoặc mạnh lên (khoảng cách). Chỉ nhìn $r$ thô thì không biết được.

## Thực hành với code

Đọc dữ liệu, độ lệch, rào Tukey và tương quan:

```snippet
eda_summary
```

```output
Shape: (600, 9) | Cột thiếu dữ liệu: {'distance_km': 12, 'house_age': 18, 'condition': 10}
Độ lệch (skewness): price_billion = 1.0339, area_m2 = 1.6944
Ngoại lai price_billion (1.5*IQR): {'q1': 5.057, 'median': 6.792, 'q3': 8.797, 'iqr': 3.74, 'lower_fence': -0.554, 'upper_fence': 14.408, 'outlier_count': 7, 'outlier_max': 23.0}
  area_m2       : r = +0.8255
  bedrooms      : r = +0.6002
  distance_km   : r = -0.4954
```

Lược đồ và biểu đồ tán xạ bằng matplotlib:

```snippet
matplotlib_plots
```

Boxplot theo quận và ma trận tương quan bằng seaborn:

```snippet
seaborn_plots
```

```output
            count   mean  median
district                        
Quan 1         74  9.857   9.696
Quan 3         85  8.718   8.516
Binh Thanh    112  7.714   7.588
Quan 7        115  6.480   6.615
Thu Duc       144  5.427   5.348
Go Vap         70  5.271   5.134
```

> [!deep] Đào sâu: "so những căn cùng diện tích" tính thế nào
> Đó là tương quan riêng phần (partial correlation). Hồi quy giá theo diện tích, lấy phần dư; hồi quy số phòng ngủ theo diện tích, lấy phần dư; rồi tính $r$ giữa hai phần dư. Phần dư là phần không giải thích được bằng đường thẳng theo diện tích.
>
> | Cột | $r$ thô | $r$ khi cố định diện tích |
> | --- | --- | --- |
> | Phòng ngủ | 0,60 | 0,12 |
> | Phòng tắm | 0,52 | 0,13 |
> | Khoảng cách | −0,50 | −0,84 |
> | Tuổi nhà | −0,13 | −0,13 |
>
> Cách này chỉ bỏ quan hệ đường thẳng với diện tích. Lọc những căn 70 đến 90 m² cho tương quan 0,27, vì trong khoảng đó diện tích vẫn còn chênh nhau.

> [!deep] Đào sâu: lấy log có luôn làm phân phối cân đối không
> Với dữ liệu lệch phải, người ta hay dùng $\log(\text{giá})$. Ở bộ dữ liệu này, độ lệch đổi từ 1,03 thành −0,80: lệch sang trái, vì log kéo giãn phía giá thấp (căn rẻ nhất 1,5 tỷ).
>
> Biến đổi nào cũng cần vẽ lại lược đồ để kiểm tra, thay vì áp dụng theo thói quen.

> [!sources]
> - Matplotlib, [Plot types](https://matplotlib.org/stable/plot_types/index.html), bản 3.10.
> - seaborn, [API reference](https://seaborn.pydata.org/api.html) (`boxplot`, `heatmap`), bản 0.13.
> - James, Witten, Hastie, Tibshirani, Taylor, [An Introduction to Statistical Learning](https://www.statlearning.com/), bản Python 2023, chương 3.
