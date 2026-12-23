---
id: mla-04
title: "Giải thích mô hình: Feature Importance, SHAP và Calibration"
format: lecture
---

Thêm vào bảng khách hàng một cột số ngẫu nhiên, không liên quan gì đến việc rời mạng. XGBoost dùng cột đó cho 21% số lần cắt, nhiều hơn mọi cột thật trừ phí hằng tháng. Theo tổng gain của cây, nó đứng thứ ba, trên cả loại hợp đồng.

Muốn giải thích một mô hình, việc đầu tiên là đừng để cột nhiễu lừa mình. Bài này đi qua ba câu hỏi: cột nào quan trọng, vì sao một khách bị dự đoán rời đi, và con số xác suất có đáng tin không.

```figure
cols: 2
phone: 1
/images/fig/ml/imp-tree.png | Theo tổng gain của cây, cột nhiễu (màu cam) được 16,5%, đứng thứ ba.
/images/fig/ml/imp-perm.png | Theo hoán vị trên 160 khách kiểm định, cột nhiễu bằng 0 trong phạm vi sai số.
caption: Cùng một mô hình XGBoost, hai cách đo tầm quan trọng. Các cột xếp theo hình phải.
```

## Hoán vị một cột

Cách đo ở hình phải gọi là tầm quan trọng hoán vị (permutation importance):

1. Chấm mô hình trên tập kiểm định, được ROC-AUC $s$.
2. Xáo trộn ngẫu nhiên một cột, cắt đứt liên hệ giữa cột đó và nhãn, rồi chấm lại.
3. Độ giảm ROC-AUC là tầm quan trọng của cột. Lặp $R$ lần để có trung bình và độ lệch chuẩn.

$$
I_j = s - \frac{1}{R}\sum_{r=1}^{R} s_{r,j}
$$

Xáo trộn loại hợp đồng làm ROC-AUC giảm 0,126: mô hình cần cột này. Với cột nhiễu, độ giảm là 0,0067, độ lệch chuẩn 0,0146 qua 20 lần lặp: bằng 0 trong phạm vi nhiễu.

Gain của cây đo cây đã dùng một cột bao nhiêu để khớp tập học, kể cả khớp nhiễu. Cột số ngẫu nhiên cho hàng trăm chỗ cắt khả dĩ trên 480 khách học, nên cây sâu luôn tìm được chỗ cắt trông có lợi. Hoán vị đo mô hình cần cột bao nhiêu trên dữ liệu chưa thấy.

## SHAP: chia một dự đoán cho từng cột

Khách có nguy cơ cao nhất trong tập test được dự đoán rời đi với xác suất 0,880. SHAP chia khoảng cách giữa giá trị nền và dự đoán cho từng cột, trên thang log-odds:

```figure
/images/fig/ml/shap-local.png | Giải thích SHAP cho một khách: mỗi thanh là phần một cột đẩy dự đoán lên.
```

Cộng tay theo hình:

$$
\begin{aligned}
&-1{,}04 + 0{,}96 + 0{,}54 + 0{,}48 \\
&+ 0{,}37 + 0{,}24 + 0{,}44 = 1{,}99
\end{aligned}
$$

Đổi log-odds sang xác suất: $1/(1 + e^{-1{,}99}) = 1/(1 + 0{,}137) \approx 0{,}880$, đúng bằng xác suất mô hình đưa ra. Đây là tính chất cộng được của SHAP:

$$
f(x) = \phi_0 + \sum_j \phi_j, \qquad P = \sigma\big(f(x)\big)
$$

Giá trị nền $\phi_0 = -1{,}04$ ứng với xác suất $\sigma(-1{,}04) \approx 0{,}26$, gần tỉ lệ rời mạng 0,265 trên tập học.

SHAP giải thích mô hình, không giải thích thế giới. "Gọi hỗ trợ 3 lần đẩy nguy cơ lên" là điều mô hình đã học, không chứng minh việc gọi hỗ trợ gây ra rời mạng.

## Xác suất có đáng tin không

Xếp 160 khách test theo xác suất dự đoán, chia thành 5 nhóm 32 khách. Với mỗi nhóm, so xác suất dự đoán trung bình với tỉ lệ rời đi thật. Mô hình hiệu chỉnh tốt (well-calibrated) cho các điểm nằm trên đường chéo.

```figure
/images/fig/ml/cal-curve.png | Đường hiệu chỉnh trên tập test. Điểm nằm trên đường chéo là mô hình nói xác suất bao nhiêu, thực tế đúng bấy nhiêu.
```

Mô hình ở đây là XGBoost cố tình học quá mức: cây sâu 6 tầng, 220 cây, tốc độ học 0,15, chỉ 480 khách học. Nó quá tự tin: 59% khách nhận xác suất dưới 0,1. Ở nhóm giữa, xác suất trung bình chỉ 0,06, nhưng 7 trong 32 khách rời đi thật, tức 0,22.

Hiệu chỉnh Platt (Platt scaling) học trên 160 khách kiểm định một đường cong chữ S biến xác suất cũ $p$ thành xác suất mới:

$$
p' = \sigma(3{,}21\,p - 1{,}85)
$$

Hàm này tăng theo $p$, nên thứ tự khách không đổi và ROC-AUC giữ nguyên 0,762. Trên hình, các điểm chỉ dời theo chiều ngang. Xác suất trung bình từ 0,221 lên 0,270, gần tỉ lệ thật 0,2625.

Platt không hoàn hảo: nhóm thấp nhất bị đẩy lên 0,14 trong khi chỉ 2 trong 32 khách rời đi, tức 0,06. Đường chữ S hai tham số chỉ uốn được chừng đó.

Để đo cả độ phân biệt lẫn độ hiệu chỉnh bằng một con số, dùng điểm Brier, tức sai số bình phương trung bình của xác suất:

$$
\text{Brier} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)^2
$$

Platt hạ điểm Brier từ 0,1708 xuống 0,1560 (càng thấp càng tốt).

## Khi nào dùng

- **Hoán vị trên dữ liệu giữ riêng** để quyết định cột nào đáng giữ. Gain của cây chỉ để xem nhanh.
- **SHAP** để giải thích từng quyết định, chẳng hạn vì sao khách này bị gắn cờ, và để kiểm tra mô hình dựa vào tín hiệu hợp lý.
- **Hiệu chỉnh** khi xác suất được dùng như một con số: tính chi phí kỳ vọng, đặt ngưỡng theo tiền. Nếu chỉ cần xếp hạng khách, ROC-AUC không đổi và có thể bỏ qua bước này.

## Tự kiểm tra

**1.** Một khách có giá trị nền −1,02 và các giá trị SHAP: hợp đồng hai năm −1,10, gọi hỗ trợ 3 lần +0,40, các cột còn lại tổng cộng −0,08. Xác suất rời mạng là bao nhiêu?

> [!solution] Lời giải
> Log-odds: −1,02 − 1,10 + 0,40 − 0,08 = −1,80.
>
> Xác suất: $1/(1 + e^{1{,}80}) = 1/(1 + 6{,}05) \approx 0{,}142$.
>
> Hợp đồng hai năm kéo nguy cơ xuống mạnh hơn mức số lần gọi hỗ trợ đẩy lên.

**2.** Bốn khách có xác suất dự đoán 0,9; 0,2; 0,6; 0,1 và nhãn thật 1; 0; 0; 0. Tính điểm Brier. So với một mô hình lười luôn đoán 0,25 cho mọi khách.

> [!solution] Lời giải
> Mô hình: (0,1² + 0,2² + 0,6² + 0,1²)/4 = (0,01 + 0,04 + 0,36 + 0,01)/4 = 0,42/4 = 0,105.
>
> Mô hình lười: (0,75² + 3 × 0,25²)/4 = (0,5625 + 0,1875)/4 = 0,1875.
>
> Mô hình tốt hơn, dù khách thứ ba (0,6 mà không rời đi) chiếm gần hết sai số của nó.

**3.** Tầm quan trọng hoán vị của cột nhiễu là 0,0067, độ lệch chuẩn 0,0146. Của cách thanh toán là −0,0038, độ lệch chuẩn 0,0123. Có nên kết luận cột nhiễu giúp mô hình, còn cách thanh toán làm hại nó?

> [!solution] Lời giải
> Không. Cả hai nằm trong khoảng một độ lệch chuẩn quanh 0, nên chỉ đọc được là: không có bằng chứng mô hình cần cột nào trong hai cột. Giá trị âm nghĩa là sau khi xáo trộn, ROC-AUC trung bình nhích lên một chút, do may rủi của 20 lần xáo trên 160 khách.
>
> Kết luận hợp lý là thử bỏ cả hai rồi kiểm định lại, vì chúng không giúp gì, không phải vì cột nào đã được chứng minh có hại.

## Thực hành với code

> [!note] Số in ra phụ thuộc máy
> Các con số XGBoost trong bài là của một lần chạy trên Windows. Chạy cùng mã, cùng XGBoost 3.4.1 và cùng seed trên Linux, mô hình học ra hơi khác: khách có nguy cơ cao nhất (#131 trong tập test) có P = 0,902 thay vì 0,880, cột nhiễu có tầm quan trọng hoán vị −0,009 ± 0,013 thay vì 0,007 ± 0,015, và isotonic có log loss 0,704 thay vì 0,483 trong khi Platt gần như không đổi (0,491 so với 0,487). Hiệu chỉnh isotonic học trên 160 khách nhạy với từng thay đổi nhỏ của mô hình. Các thư viện khác trong khóa (LightGBM, scikit-learn) cho số giống hệt nhau trên hai máy; với XGBoost thì không, dù không có dòng nào trong mã phụ thuộc hệ điều hành.
>
> Khi tự chạy, hãy so kết luận (cột nhiễu quanh 0 theo hoán vị, xác suất gốc thấp hơn thực tế ở nhóm thấp), đừng so từng chữ số.

Thêm cột nhiễu, học XGBoost, rồi so gain của cây với hoán vị trên tập kiểm định:

```snippet
perm_vs_mdi
```

Bảng in ra có cột `mdi_gain_share`: gain trung bình mỗi lần cắt, cách XGBoost tính `feature_importances_` mặc định. Nó khác tổng gain ở hình đầu bài; xem phần Đào sâu bên dưới.

SHAP toàn cục và cục bộ:

```snippet
shap_explain
```

Hiệu chỉnh bằng `CalibratedClassifierCV` trên mô hình đã học sẵn, bọc trong `FrozenEstimator`:

```snippet
calibration
```

> [!deep] Đào sâu: ba cách đếm tầm quan trọng trong cây
> Cùng một mô hình, ba cách đếm cho ba thứ hạng:
>
> - **Số lần cắt** (`weight`): cột nhiễu đứng thứ hai với 21%, chỉ sau phí hằng tháng (23%).
> - **Tổng gain** (`total_gain`): cột nhiễu 16,5%, đứng thứ ba.
> - **Gain trung bình mỗi lần cắt** (`gain`, mặc định của `feature_importances_` trong XGBoost 3.4): cột nhiễu chỉ 4,8%.
>
> Cách thanh toán được 21,6% ở cột `mdi_gain_share` của bảng, nhưng chỉ 5,7% theo tổng gain, và hoán vị cho nó độ giảm quanh 0. Lý do: ví dụ cộng gain *trung bình* của bốn cột one-hot. Cộng bốn giá trị trung bình thì cột phân loại nhiều nhóm được lợi. Muốn gộp theo cột gốc, hãy cộng tổng gain.

> [!deep] Đào sâu: hai cột tương quan và phép hoán vị
> Khi hai cột gần trùng nhau, xáo trộn một cột thì mô hình vẫn dựa được vào cột kia. Cả hai sẽ trông ít quan trọng, dù cùng nhau chúng rất quan trọng. Tài liệu scikit-learn nêu rõ giới hạn này.
>
> Cách xử lý: gom các cột tương quan thành nhóm rồi xáo trộn cả nhóm, hoặc giữ một đại diện cho mỗi nhóm trước khi đo.

> [!deep] Đào sâu: hiệu chỉnh isotonic trên 160 khách
> Hiệu chỉnh isotonic học một hàm bậc thang tăng dần từ 160 khách kiểm định. Trên tập test, nó chỉ cho ra 17 mức xác suất khác nhau. Ở lần chạy này nó ngang Platt: điểm Brier 0,1562 so với 0,1560, log loss 0,4828 so với 0,4870.
>
> Bậc thang học từ ít dữ liệu dễ cho xác suất cực đoan. Một khách rời đi thật chỉ được gán 0,029, nên log loss của riêng khách đó là 3,56, khoảng 5% tổng log loss của cả tập test. Bỏ khách đó ra, log loss của isotonic là 0,463. Nếu bậc thấp nhất là 0 tuyệt đối, một khách như vậy có thể làm log loss vọt lên rất cao, trong khi điểm Brier vẫn bị chặn: mỗi khách chỉ cộng thêm nhiều nhất 1/160.
>
> Với tập hiệu chỉnh nhỏ, Platt an toàn hơn. Nếu dùng isotonic, kẹp xác suất trong một khoảng như [0,01; 0,99].

> [!deep] Đào sâu: SHAP tính gì
> Giá trị SHAP của một cột lấy từ giá trị Shapley trong lý thuyết trò chơi. Nó là phần đóng góp cận biên trung bình của cột, khi thêm các cột vào mô hình theo mọi thứ tự có thể.
>
> Với mô hình cây, `TreeExplainer` tính chính xác giá trị này bằng cách đi theo cấu trúc cây, không cần thử từng thứ tự. Tổng các giá trị SHAP cộng giá trị nền luôn bằng đầu ra của mô hình trên thang log-odds, như phép cộng tay ở trên.

> [!sources]
> - scikit-learn, [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html) và [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html), bản 1.8.
> - SHAP, [Documentation](https://shap.readthedocs.io/), bản 0.53.
> - XGBoost, [Python API Reference](https://xgboost.readthedocs.io/en/stable/python/python_api.html), mục `feature_importances_` và `get_score`, bản 3.4.
