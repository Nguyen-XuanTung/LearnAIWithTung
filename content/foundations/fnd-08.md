---
id: fnd-08
slug: data-visualization
course: foundations
order: 8
title: Trực quan hóa dữ liệu
englishTitle: Data Visualization
difficulty: beginner
estimatedMinutes: 25
prerequisites: [fnd-02, fnd-03, fnd-06]
tags: [matplotlib, visualization, eda]
sources: [matplotlib-docs, islp]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững quy trình trực quan hóa dữ liệu trong giai đoạn phân tích khám phá dữ liệu, gọi tắt là EDA, bằng thư viện Matplotlib:

1. Hiểu kiến trúc hướng đối tượng gồm `Figure` và `Axes` trong Matplotlib để kiểm soát chính xác bố cục nhiều biểu đồ con.
2. Chọn và đọc đúng bốn biểu đồ nền tảng trong học máy: Histogram, Boxplot, Scatter plot và Correlation Heatmap.
3. Nắm rõ cơ sở toán học phía sau cách chia khoảng Histogram, quy tắc phát hiện ngoại lai `1.5 * IQR` của Boxplot và hệ số tương quan Pearson.
4. Tránh được các lỗi phổ biến khi vẽ biểu đồ trong môi trường không có giao diện đồ họa, chọn sai số lượng khoảng chia hoặc bỏ qua kiểm tra trực quan trước khi huấn luyện mô hình.

## Kiến thức cần biết

Bài học này sử dụng trực tiếp kiến thức từ `fnd-02` (mảng một chiều, hai chiều `ndarray`, tính trung bình, phương sai và chuẩn hóa trong NumPy), `fnd-03` (lọc giá trị thiếu trên `DataFrame` Pandas, gọi `.corr()` và trích xuất mảng sang NumPy) và `fnd-06` (định nghĩa và ý nghĩa hệ số tương quan Pearson). Bạn cần biết cách tạo mảng NumPy và hiểu ý nghĩa của trung bình mẫu cũng như trung vị.

## Bài toán cần giải quyết

Trước khi đưa một bảng dữ liệu từ Pandas vào mô hình hồi quy hoặc phân loại, kỹ sư AI thường tính nhanh vài con số thống kê mô tả như trung bình, độ lệch chuẩn hay hệ số tương quan. Tuy nhiên, việc chỉ nhìn bảng số rất dễ đánh lừa cảm nhận về dữ liệu. Một cột đặc trưng có trung bình `7.0` có thể phân bố đều quanh tâm, nhưng cũng có thể bị lệch nặng về một phía hoặc chứa vài điểm ngoại lai bất thường làm sai lệch trọng số mô hình tuyến tính.

Tương tự, hai đặc trưng có hệ số tương quan giống hệt nhau có thể tạo thành một đường thẳng đẹp, một đường cong parabol, hoặc chỉ là một đám mây điểm đi kèm một điểm ngoại lai kéo lệch toàn bộ đường xu hướng. Trực quan hóa dữ liệu giải quyết trực tiếp điểm mù này bằng cách phơi bày hình dạng phân phối, khoảng cách giữa các cụm, điểm bất thường và cấu trúc tương quan đa biến trước khi bạn chọn thuật toán hay bước tiền xử lý tiếp theo.

## Ý tưởng cốt lõi

### Kiến trúc hướng đối tượng Figure và Axes

Matplotlib cung cấp hai cách sử dụng chính: giao diện hàm toàn cục `plt.plot(...)` và giao diện hướng đối tượng `fig, ax = plt.subplots(...)`. Trong các script xử lý dữ liệu và notebook chuyên nghiệp, bạn nên ưu tiên giao diện hướng đối tượng:

- **`Figure` (`fig`)**: Là khung chứa tổng thể, có thể xem như toàn bộ trang giấy nơi bạn thiết lập kích thước, tiêu đề chung `suptitle` và xuất file ảnh.
- **`Axes` (`ax`)**: Là từng vùng đồ thị riêng biệt nằm bên trong `Figure`, sở hữu hệ trục tọa độ, nhãn trục, chú thích `legend` và dữ liệu vẽ riêng. Khi gọi `fig, axes = plt.subplots(2, 2)`, bạn nhận về một mảng `axes` có kích thước `(2, 2)`, cho phép điều khiển độc lập từng ô biểu đồ mà không lo vẽ nhầm sang ô khác.

### Bốn biểu đồ cốt lõi trong EDA

Mỗi loại biểu đồ trả lời một câu hỏi phân tích cụ thể trên ma trận dữ liệu $X \in \mathbb{R}^{n \times d}$:

1. **Histogram (`ax.hist`)**: Dùng cho một đặc trưng liên tục $x \in \mathbb{R}^n$ để kiểm tra hình dạng phân phối (đối xứng, lệch trái, lệch phải hay có nhiều đỉnh), từ đó quyết định có cần biến đổi logarit hoặc chuẩn hóa hay không.
2. **Boxplot (`ax.boxplot`)**: Tóm tắt vị trí trung tâm và độ phân tán qua các tứ phân vị, đồng thời đánh dấu rõ các điểm ngoại lai vượt quá ngưỡng râu (whiskers).
3. **Scatter plot (`ax.scatter`)**: Vẽ từng cặp quan sát $(x_i, y_i)$ để kiểm tra mối quan hệ tuyến tính, phi tuyến, sự phân tách giữa các lớp hoặc cụm dữ liệu bất thường.
4. **Correlation Heatmap (`ax.imshow`)**: Hiển thị toàn bộ ma trận tương quan $R \in \mathbb{R}^{d \times d}$ bằng thang màu, giúp phát hiện nhanh đặc trưng dự báo mạnh cho biến mục tiêu và các cặp đặc trưng đầu vào bị dư thừa thông tin do tương quan quá cao.

## Công thức toán học

### Chia khoảng và tần suất trong Histogram

Cho một vector đặc trưng liên tục $x = [x_1, x_2, \dots, x_n]^\top \in \mathbb{R}^n$ với $n \ge 1$ và số khoảng chia mong muốn là số nguyên $B \ge 1$. Giả sử $\max(x) > \min(x)$, độ rộng mỗi khoảng đều nhau $w_{\text{bin}} \in \mathbb{R}_{>0}$ và dãy biên khoảng $b_0 < b_1 < \dots < b_B$ được xác định bởi:

$$
w_{\text{bin}} = \frac{\max(x) - \min(x)}{B}, \qquad b_k = \min(x) + k \cdot w_{\text{bin}} \quad (k = 0, 1, \dots, B)
$$

Tần suất $c_k \in \mathbb{Z}_{\ge 0}$ của khoảng thứ $k$ ($k = 1, \dots, B$) đếm số phần tử rơi vào khoảng $I_k$:

$$
c_k = \sum_{i=1}^{n} \mathbf{1}(x_i \in I_k), \qquad I_k = \begin{cases} [b_{k-1}, b_k) & \text{nếu } k < B \\ [b_{B-1}, b_B] & \text{nếu } k = B \end{cases}
$$

Trong đó:
- $x \in \mathbb{R}^n$ là vector đầu vào một chiều của một đặc trưng số.
- $\mathbf{1}(\cdot)$ là hàm chỉ báo, nhận giá trị $1$ nếu điều kiện bên trong đúng và $0$ nếu sai.
- Đầu ra là vector tần suất $c \in \mathbb{Z}_{\ge 0}^B$ thỏa mãn $\sum_{k=1}^B c_k = n$, cùng vector biên $b \in \mathbb{R}^{B+1}$. Khoảng cuối cùng $I_B$ đóng cả hai đầu để giá trị $\max(x)$ không bị sót.

### Khoảng tứ phân vị và ngưỡng ngoại lai trong Boxplot

Sắp xếp $n$ giá trị đầu vào theo thứ tự không giảm $x_{(0)} \le x_{(1)} \le \dots \le x_{(n-1)}$. Theo quy tắc nội suy tuyến tính chuẩn của NumPy (`np.percentile`), phân vị thứ $p \in [0, 100]$ tương ứng với chỉ số thực $m = \frac{p}{100}(n - 1)$. Gọi $Q_1, Q_2, Q_3 \in \mathbb{R}$ lần lượt là phân vị thứ $25$, $50$ (trung vị) và $75$. Khoảng tứ phân vị $\text{IQR}$ và hai ngưỡng Tukey được tính như sau:

$$
\text{IQR} = Q_3 - Q_1, \qquad L_{\text{lower}} = Q_1 - 1.5 \cdot \text{IQR}, \qquad L_{\text{upper}} = Q_3 + 1.5 \cdot \text{IQR}
$$

Trong đó:
- $Q_1, Q_2, Q_3$ là các đại lượng vô hướng có cùng đơn vị với đặc trưng $x$, dùng $n \ge 1$ mẫu.
- $\text{IQR} \ge 0$ đo độ trải của $50\%$ dữ liệu nằm ở vùng trung tâm, ít nhạy cảm với các giá trị cực đoan hơn độ lệch chuẩn.
- Mọi mẫu thỏa mãn $x_i < L_{\text{lower}}$ hoặc $x_i > L_{\text{upper}}$ được vẽ thành điểm rời biệt (outlier) trên Boxplot. Hai đầu râu của Boxplot chỉ kéo tới giá trị nhỏ nhất và lớn nhất trong tập các mẫu nằm gọn trong đoạn $[L_{\text{lower}}, L_{\text{upper}}]$.

### Hệ số tương quan Pearson cho Scatter plot và Heatmap

Xét hai đặc trưng số $u, v \in \mathbb{R}^n$ với $n \ge 2$ mẫu có giá trị trung bình mẫu lần lượt là $\bar{u}$ và $\bar{v}$. Hệ số tương quan tuyến tính Pearson $r_{uv}$ được định nghĩa:

$$
r_{uv} = \frac{\sum_{i=1}^{n} (u_i - \bar{u})(v_i - \bar{v})}{\sqrt{\sum_{i=1}^{n} (u_i - \bar{u})^2} \sqrt{\sum_{i=1}^{n} (v_i - \bar{v})^2}} \in [-1, 1]
$$

Khi có $d$ đặc trưng ghép thành ma trận $X \in \mathbb{R}^{n \times d}$, Heatmap trực quan hóa ma trận tương quan đối xứng $R \in \mathbb{R}^{d \times d}$ với phần tử $R_{jk} = r_{X_{:,j}, X_{:,k}}$ và các phần tử trên đường chéo chính $R_{jj} = 1$. Công thức giả định cả hai đặc trưng đều có phương sai dương ($\sum_{i=1}^n (u_i - \bar{u})^2 > 0$ và $\sum_{i=1}^n (v_i - \bar{v})^2 > 0$) và lưu ý rằng $r_{uv}$ chỉ đo mức độ quan hệ tuyến tính, không phản ánh quan hệ phi tuyến mạnh như hình parabol.

## Ví dụ tính bằng tay

### Phần 1: Chia khoảng Histogram và bắt ngoại lai Boxplot

Cho dữ liệu số giờ tự học trong tuần của $n = 9$ sinh viên đã sắp xếp tăng dần:

$$
x = [2, 4, 5, 6, 7, 8, 9, 11, 20]
$$

Ta chọn số khoảng chia $B = 3$ cho Histogram:
1. Tìm cực trị: $\min(x) = 2$, $\max(x) = 20$.
2. Tính độ rộng khoảng: $w_{\text{bin}} = \frac{20 - 2}{3} = 6.0$.
3. Xác định các biên: $b = [2.0, 8.0, 14.0, 20.0]$.
4. Đếm tần suất từng khoảng:
   - Khoảng $[2.0, 8.0)$ chứa $\{2, 4, 5, 6, 7\}$ nên $c_1 = 5$.
   - Khoảng $[8.0, 14.0)$ chứa $\{8, 9, 11\}$ nên $c_2 = 3$.
   - Khoảng $[14.0, 20.0]$ chứa $\{20\}$ nên $c_3 = 1$.
   - Vector tần suất là $[5, 3, 1]$, tổng bằng $9$.

Tiếp theo, ta tính tứ phân vị và ngưỡng ngoại lai của dãy $9$ phần tử (chỉ số từ $0$ đến $8$):
1. $Q_1$ ($p = 25$): chỉ số $m = 0.25 \times 8 = 2 \implies Q_1 = x_{(2)} = 5.0$.
2. Trung vị $Q_2$ ($p = 50$): chỉ số $m = 0.50 \times 8 = 4 \implies Q_2 = x_{(4)} = 7.0$.
3. $Q_3$ ($p = 75$): chỉ số $m = 0.75 \times 8 = 6 \implies Q_3 = x_{(6)} = 9.0$.
4. Tính $\text{IQR} = 9.0 - 5.0 = 4.0$.
5. Ngưỡng dưới: $L_{\text{lower}} = 5.0 - 1.5 \times 4.0 = -1.0$.
6. Ngưỡng trên: $L_{\text{upper}} = 9.0 + 1.5 \times 4.0 = 15.0$.
7. So sánh với từng mẫu: giá trị $20.0 > 15.0$ nên `20.0` là điểm ngoại lai duy nhất, còn hai râu của Boxplot sẽ kết thúc tại `2.0` và `11.0`.

### Phần 2: Tính hệ số tương quan Pearson

Cho $n = 5$ cặp dữ liệu $(u_i, v_i)$ với $u = [2, 4, 6, 8, 10]$ (số giờ ôn tập) và $v = [5, 3, 7, 9, 11]$ (điểm kiểm tra):
1. Tính trung bình: $\bar{u} = \frac{2 + 4 + 6 + 8 + 10}{5} = 6.0$ và $\bar{v} = \frac{5 + 3 + 7 + 9 + 11}{5} = 7.0$.
2. Tính độ lệch quanh trung bình:
   - $u - \bar{u} = [-4, -2, 0, 2, 4] \implies \sum_{i=1}^5 (u_i - \bar{u})^2 = 16 + 4 + 0 + 4 + 16 = 40$.
   - $v - \bar{v} = [-2, -4, 0, 2, 4] \implies \sum_{i=1}^5 (v_i - \bar{v})^2 = 4 + 16 + 0 + 4 + 16 = 40$.
3. Tính tích chéo độ lệch:
   - $\sum_{i=1}^5 (u_i - \bar{u})(v_i - \bar{v}) = (-4)(-2) + (-2)(-4) + (0)(0) + (2)(2) + (4)(4) = 8 + 8 + 0 + 4 + 16 = 36$.
4. Suy ra hệ số tương quan: $r_{uv} = \frac{36}{\sqrt{40 \times 40}} = \frac{36}{40} = 0.9000$.

Các giá trị này khớp hoàn toàn với kết quả chạy từ hàm Python ở phần sau.

## Các bước hoạt động

Quy trình trực quan hóa một bảng dữ liệu trong dự án học máy thường đi qua năm bước tuần tự:

1. **Làm sạch cơ bản và tách kiểu biến**: Tách rõ các cột số liên tục với cột phân loại, kiểm tra kích thước bảng `(n, d)` và xử lý hoặc loại bỏ `NaN` cục bộ trước khi truyền vào hàm vẽ của Matplotlib.
2. **Thiết lập lưới Figure và Axes**: Khởi tạo `fig, axes = plt.subplots(rows, cols, figsize=...)` với backend phù hợp (`Agg` khi chạy trên máy chủ hoặc pipeline tự động).
3. **Khảo sát đơn biến bằng Histogram và Boxplot**: Kiểm tra xem phân phối có bị lệch mạnh không, có nhiều đỉnh hay tồn tại điểm ngoại lai vượt ngưỡng `1.5 * IQR` cần xử lý trước khi chuẩn hóa không.
4. **Khảo sát đa biến bằng Scatter plot và Heatmap**: Vẽ các cặp đặc trưng quan trọng đối với biến mục tiêu để phát hiện xu hướng phi tuyến hoặc hiện tượng đa cộng tuyến giữa các đặc trưng đầu vào.
5. **Hoàn thiện nhãn đọc và giải phóng bộ nhớ**: Đặt rõ tiêu đề, đơn vị trên hai trục, thang đo màu `colorbar` cho Heatmap, gọi `fig.tight_layout()` để tránh chồng chữ và gọi `plt.close(fig)` sau khi lưu hoặc hoàn tất kiểm tra.

## Đọc hiểu code mẫu

File ví dụ `fnd-08.py` được tổ chức thành ba khối chính nhằm kết nối lý thuyết tính tay với thực hành EDA đa biến:

- **Khối 1 (`analyze_1d_distribution`)**: Nhận mảng NumPy một chiều và số khoảng `bins`. Hàm kiểm tra tính hợp lệ của mảng đầu vào, gọi `np.histogram` để lấy tần suất và biên khoảng, sau đó dùng `np.percentile(arr, [25.0, 50.0, 75.0])` để tính `Q1`, trung vị, `Q3`, khoảng `IQR` và lọc các giá trị nằm ngoài đoạn `[lower_fence, upper_fence]`. Với dãy `9` phần tử ở ví dụ tay, hàm in ra đúng tần suất `[5, 3, 1]`, biên `[2.0, 8.0, 14.0, 20.0]` và ngoại lai `[20.0]`.
- **Khối 2 (`pearson_correlation`)**: Cài đặt trực tiếp công thức Pearson bằng phép trừ trung bình và chuẩn hóa tích độ lệch chuẩn. Hàm kiểm tra hai vector có cùng kích thước một chiều với tối thiểu hai phần tử và chặn trường hợp mẫu số bằng `0` để tránh sinh `NaN`. Với cặp `(u_hand, v_hand)`, kết quả đạt chính xác `0.9000`.
- **Khối 3 (`build_eda_dataset` và `create_eda_dashboard`)**: Sinh bộ dữ liệu học tập mô phỏng gồm $120$ mẫu và $4$ cột số (`study_hours`, `practice_tasks`, `screen_distraction`, `exam_score`) với `SEED = 42`, trong đó cố ý chèn hai điểm ngoại lai `17.5` và `19.0` vào cột `study_hours`. Hàm `create_eda_dashboard` tạo lưới `2 x 2` gồm Histogram (kèm đường trung bình và trung vị), Boxplot so sánh phân bố `study_hours` trên cùng một đơn vị giờ theo hai nhóm mức xao nhãng (`Ít xao nhãng` và `Xao nhãng cao` chia theo trung vị của `screen_distraction`), Scatter plot (mã hóa thêm chiều thứ ba `screen_distraction` qua tham số màu `c=` kèm đường hồi quy bậc một khớp bằng `np.polyfit(..., deg=1)`) và Heatmap tương quan. Lưu ý khi gọi `fig.colorbar(im, ax=ax_heat, ...)` để thêm thanh thang màu cho Heatmap, Matplotlib tạo thêm một đối tượng `Axes` thứ 5 nên `len(fig.axes)` bằng `5`. Khi chạy trên tập $120$ mẫu, `analyze_1d_distribution` tự động bắt đúng hai điểm ngoại lai `[17.5, 19.0]` vượt ngưỡng trên `10.82`, đồng thời ma trận tương quan cho thấy `study_hours` tương quan thuận với `exam_score` (`0.7775`) và `practice_tasks` (`0.8265`), còn `screen_distraction` tương quan nghịch với `exam_score` (`-0.7539`).

Để script chạy an toàn trong môi trường không có màn hình đồ họa như CI hoặc container Docker, đầu file đặt biến môi trường `MPLBACKEND = "Agg"` và kết thúc bằng `plt.close(fig)` thay vì gọi `plt.show()`.

## Khi nào nên sử dụng?

Bạn nên ưu tiên dùng từng loại biểu đồ theo đúng bản chất dữ liệu và câu hỏi đang đặt ra:

- **Dùng Histogram** khi muốn thấy toàn cảnh mật độ phân phối của một biến số liên tục. Nếu tập dữ liệu nhỏ (dưới `20` mẫu), Histogram có thể bị nhạy với cách chọn `bins`, lúc đó bạn nên kết hợp thêm Boxplot hoặc dải điểm thực tế.
- **Dùng Boxplot** khi muốn so sánh phân bố của cùng một đặc trưng trên nhiều nhóm khác nhau (ví dụ điểm thi theo từng lớp) hoặc khi cần xác định nhanh các điểm ngoại lai theo chuẩn `IQR`.
- **Dùng Scatter plot** khi khảo sát mối quan hệ giữa hai biến liên tục, kiểm tra cụm dữ liệu hoặc vẽ phần dư (residuals) sau khi huấn luyện mô hình hồi quy. Khi số điểm lên tới hàng trăm nghìn, bạn cần giảm độ mờ `alpha` hoặc lấy mẫu ngẫu nhiên để tránh các điểm chồng đè kín màn hình.
- **Dùng Heatmap** khi số lượng đặc trưng số ở mức vừa phải (khoảng $3$ đến $25$ cột). Nếu bảng có hàng trăm cột, việc vẽ Heatmap toàn bộ sẽ làm chữ nhãn trục bị chồng chéo không đọc được; khi đó bạn chỉ nên lọc ra nhóm đặc trưng có tương quan cao nhất với biến mục tiêu để hiển thị.

## Lỗi thường gặp

- **Gọi `plt.show()` trong script tự động hoặc server**: Trên môi trường headless không có giao diện X11/GUI, `plt.show()` có thể treo tiến trình hoặc phát sinh cảnh báo backend. Hãy dùng backend `Agg`, lưu ảnh bằng `fig.savefig(...)` nếu cần xuất báo cáo, và luôn gọi `plt.close(fig)` để tránh rò rỉ bộ nhớ RAM khi vẽ trong vòng lặp.
- **Chọn số `bins` quá ít hoặc quá nhiều trong Histogram**: Đặt `bins=2` làm mất toàn bộ chi tiết đa đỉnh của phân phối, còn đặt `bins=200` trên một tập `100` mẫu sẽ tạo ra đồ thị răng cưa nhiễu loạn. Hãy thử vài giá trị khác nhau hoặc quan sát thêm đường phân vị trên Boxplot.
- **Nhầm lẫn tương quan Pearson cao với quan hệ nhân quả, hoặc kết luận không liên hệ khi `r` gần 0**: Hai biến có thể có tương quan cao do cùng chịu tác động từ một biến thứ ba, và một quan hệ hình parabol đối xứng hoàn hảo có thể cho hệ số Pearson xấp xỉ `0`. Đó là lý do luôn phải nhìn Scatter plot thay vì chỉ đọc giá trị `r`.
- **Không đóng `Figure` hoặc không gọi `tight_layout()`**: Khi tạo hàng loạt biểu đồ đánh giá mô hình qua nhiều vòng kiểm thử mà quên `plt.close(fig)`, Matplotlib sẽ giữ tất cả đối tượng `Figure` trong bộ nhớ. Ngoài ra, thiếu `fig.tight_layout()` thường khiến nhãn trục của biểu đồ dưới đè lên tiêu đề của biểu đồ trên.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình `eda_numeric_summary` bên dưới để kiểm tra khả năng kết hợp NumPy, Pandas và logic toán học phía sau Histogram, Boxplot và Heatmap tương quan.

## Tóm tắt

- Giao diện hướng đối tượng `fig, axes = plt.subplots(...)` giúp kiểm soát rõ ràng từng vùng đồ thị `Axes` khi xây dựng dashboard phân tích khám phá dữ liệu.
- Histogram kiểm tra hình dạng phân phối qua các khoảng đếm tần suất; Boxplot tóm tắt `Q1`, `Q2`, `Q3` và đánh dấu ngoại lai ngoài đoạn `[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]`.
- Scatter plot và Heatmap tương quan Pearson phơi bày xu hướng tuyến tính, quan hệ phi tuyến, điểm ngoại lai đa biến và nguy cơ đa cộng tuyến trước khi huấn luyện mô hình.
- Luôn kiểm tra biểu đồ thay vì chỉ tin vào vài con số trung bình hay phương sai, đồng thời nhớ gọi `plt.close(fig)` sau khi tạo đồ thị trong script tự động.

## Tài liệu tham khảo

- Tài liệu chính thức Matplotlib (nguồn `matplotlib-docs`): Pyplot, Histograms, Scatter, Boxplot, Heatmaps và Object-Oriented API (`https://matplotlib.org/stable/`).
- Giáo trình *An Introduction to Statistical Learning: with Applications in Python* (nguồn `islp`), Chương 2, Mục 2.3: Lab Introduction to Python (mục đồ họa với Matplotlib và phân tích khám phá dữ liệu).
