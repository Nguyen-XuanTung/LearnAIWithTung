---
id: ops-04
title: Model Monitoring, Data Drift và Batch Inference
format: lecture
---

Mỗi đêm, một mô hình chấm điểm bất thường cho 150 bản ghi cảm biến mới. Báo cáo giám sát của lô đầu tiên gắn nhãn WARN cho hai trong bốn cảm biến, dù không có gì thay đổi trong nhà máy. Nhà máy đang trôi, hay báo cáo đang báo nhầm?

```figure
/images/fig/ops/ops-psi-noise.png
caption: Cột xanh: PSI giữa hai nửa của cùng một dữ liệu, trộn 300 bản ghi tham chiếu với 150 bản ghi mới rồi chia lại 500 lần cho mỗi cảm biến. Ô cam: PSI thật của lô bình thường. Ở cỡ lô này, nhiễu thường rơi vào vùng WARN.
```

Khi không có drift, PSI vẫn vượt 0,10 trong 35 đến 41% số lần chia. Ngưỡng 0,10 và 0,25 là quy ước kinh nghiệm không gắn với cỡ mẫu; với 150 bản ghi, chúng báo động theo nhiễu.

## Drift thật trông khác hẳn

Lô thứ hai được dời có chủ ý: nhiệt độ cộng 4,2 độ, độ rung nhân 1,28, dòng điện cộng 1,1 A. PSI của ba cảm biến này là 1,79 đến 4,84, trong khi PSI do nhiễu hiếm khi vượt 0,2, và kiểm định KS cho p dưới 10⁻⁶.

```figure
/images/fig/ops/ops-psi-bins.png
caption: Tỉ lệ bản ghi của mỗi lô trong 10 ô phân vị của temp_c, cắt theo dữ liệu tham chiếu. Lô bình thường lên xuống quanh 10%; lô bị dời dồn 42% vào ô cuối và để trống hai ô đầu.
```

Mô hình báo 6 cảnh báo trên lô này. Nhãn thật không đổi vì chỉ đầu vào bị dời, nên biết được: có đúng 6 bất thường và mô hình bắt đủ 6, không báo nhầm. Tỉ lệ cảnh báo chỉ nhích từ 3,3% lên 4%. Nếu chỉ theo dõi đầu ra của mô hình, đêm nay trông bình thường; chính các cột đầu vào mới cho biết cảm biến đã lệch. Mô hình đứng vững lần này không có nghĩa lần sau cũng vậy.

## Tính tay PSI và mức nhiễu

PSI cộng phần chênh của từng ô: $\mathrm{PSI} = \sum_i (q_i - p_i)\ln(q_i/p_i)$, với $p_i$ là tỉ lệ của dữ liệu tham chiếu và $q_i$ của lô mới.

- Ô 10 của `temp_c`: $q = 63/150 = 0{,}42$, $p = 0{,}1$, góp $0{,}32 \times \ln 4{,}2 \approx 0{,}32 \times 1{,}435 \approx 0{,}459$.
- Ô 1 trống, $q$ bị kẹp lên $10^{-6}$: góp $(10^{-6} - 0{,}1)\ln(10^{-5}) \approx 1{,}151$. Ô 2 cũng trống và góp đúng chừng ấy: hai ô trống chiếm gần 70% tổng 3,295.
- Mức nhiễu xấp xỉ $(B - 1)(1/n + 1/m) = 9 \times (1/300 + 1/150) = 0{,}09$, khớp trung vị 0,085 đến 0,091 của phép chia lại.

Con số 3,295 phụ thuộc vào hằng số làm mịn chọn tùy ý. Khi PSI vượt xa ngưỡng, chỉ nên đọc là "rất lớn".

```pipeline
Nạp mô hình | cùng file đã đăng ký
Kiểm tra lô | đủ cột cảm biến
Chấm điểm | xác suất cho cả 150 bản ghi
*So với tham chiếu | PSI, KS từng cột, PSI của xác suất
Quyết định | HEALTHY, INVESTIGATE hoặc TRIGGER_RETRAIN
loop: mỗi đêm một lô
caption: Một vòng batch inference trong ví dụ. Bước giám sát không cần nhãn.
```

> [!warn] Cần lưu ý
> Ví dụ tự động đi tới `TRIGGER_RETRAIN` khi hai cột trôi. Ở đây drift đến từ cảm biến lệch chuẩn: việc đúng là hiệu chỉnh cảm biến, còn huấn luyện lại sẽ dạy mô hình coi số đo sai là bình thường. Cảnh báo drift nên mở một cuộc điều tra, không thay quyết định của người vận hành.

## Tự kiểm tra

**1.** Tham chiếu có 3.000 bản ghi, mỗi lô 1.500 bản ghi, 10 ô. PSI do nhiễu cỡ bao nhiêu?

> [!solution] Lời giải
> $9 \times (1/3000 + 1/1500) = 9 \times 0{,}001 = 0{,}009$. Ở cỡ này ngưỡng 0,10 cách xa nhiễu, nên WARN có ý nghĩa hơn nhiều so với lô 150 bản ghi.

**2.** `temp_c` ở lô bình thường có PSI 0,2062, vượt mức 95% của nhiễu (0,1924), nhưng KS cho p = 0,386. Có nên báo drift?

> [!solution] Lời giải
> Chưa. Bốn cảm biến được kiểm cùng lúc, nên một cột chạm mức 5% cao nhất của nhiễu là chuyện thường gặp; KS cũng không thấy khác biệt. Theo dõi tiếp vài lô trước khi kết luận.

**3.** Vì sao kiểm tra drift chạy được ngay đêm đó, còn đo độ chính xác phải chờ?

> [!solution] Lời giải
> PSI và KS chỉ cần đầu vào và xác suất của mô hình. Độ chính xác cần nhãn thật, mà nhãn hỏng hóc thường về sau nhiều ngày. Drift của quan hệ giữa đầu vào và nhãn (concept drift) chỉ thấy được khi nhãn về.

**4.** Hai cảm biến đổi cùng lúc theo cách mà từng cột vẫn giữ phân phối cũ, chỉ tương quan giữa chúng đảo chiều. PSI từng cột có bắt được không?

> [!solution] Lời giải
> Không. PSI và KS ở đây xét từng cột riêng. Cần kiểm tra trên cặp cột hoặc theo dõi sai số của mô hình khi có nhãn.

## Thực hành với code

File `examples/mlops/ops-04.py` dùng `datasets/sensor_telemetry.csv`, một tập mẫu minh họa 600 bản ghi: 300 bản ghi đầu làm tham chiếu và huấn luyện RandomForest, 150 bản ghi giữa là lô bình thường, 150 bản ghi cuối bị dời như trên.

```snippet
psi_calculation
```

```snippet
psi_noise
```

```output
     feature  psi_batch  noise_median  noise_p95 noise_warn
      temp_c     0.2062        0.0870     0.1924        37%
vibration_mm     0.1015        0.0912     0.1853        41%
pressure_bar     0.0990        0.0850     0.1782        36%
   current_a     0.0897        0.0856     0.1734        35%
```

```snippet
ks_drift_report
```

```output
     feature  ref_mean  batch_mean    psi psi_status  ks_stat  ks_pvalue  drift_alert
      temp_c    62.815      67.048 3.2948      DRIFT   0.4867   0.000000         True
vibration_mm     1.560       1.921 1.7939      DRIFT   0.5733   0.000000         True
pressure_bar     4.764       4.752 0.2119       WARN   0.0933   0.341958        False
   current_a    13.084      14.101 4.8399      DRIFT   0.6300   0.000000         True
```

Cột `drift_alert` chỉ bật khi PSI từ 0,25 trở lên và p dưới 0,05, nên `pressure_bar` (không bị dời) dừng ở WARN.

```snippet
batch_inference_and_retrain
```

```output
Summary Batch 1 -> pred_psi=0.0 | alert_rate=0.0333 | decision=HEALTHY
Summary Batch 2 -> pred_psi=0.0 | alert_rate=0.04 | drifted_features=3 | decision=TRIGGER_RETRAIN
Batch 2 (nhãn giữ nguyên, chỉ đầu vào bị dời): 6 cảnh báo, 6 bất thường thật, bắt được 6
temp_c Batch 2, số dòng mỗi ô phân vị: [0, 0, 1, 6, 4, 11, 14, 15, 36, 63]
Ô 1 (trống) góp 1.1513, ô 10 góp 0.4592, tổng 3.2948
```

> [!deep] Đào sâu: vì sao mức nhiễu là (B - 1)(1/n + 1/m)
> Khi $q_i$ gần $p_i$, mỗi ô góp xấp xỉ $(q_i - p_i)^2 / p_i$. Tổng này giống thống kê khi bình phương với $B - 1$ bậc tự do, nhân với $1/n + 1/m$ vì cả hai tỉ lệ đều là ước lượng từ mẫu. Kỳ vọng của khi bình phương bằng số bậc tự do, nên PSI trung bình do nhiễu khoảng $(B - 1)(1/n + 1/m)$. Phép chia lại 500 lần trong ví dụ là cách kiểm tra xấp xỉ này mà không cần tin vào công thức.

> [!deep] Đào sâu: KS khi lô rất lớn
> Theo tài liệu SciPy, `ks_2samp` tính p chính xác khi cả hai mẫu dưới 10.000 bản ghi, lớn hơn thì dùng xấp xỉ tiệm cận. Với hàng trăm nghìn bản ghi, một dịch chuyển nhỏ vô hại cũng cho p rất nhỏ. Vì vậy ví dụ đòi cả độ lớn (PSI) lẫn ý nghĩa thống kê (p) trước khi bật cảnh báo.

> [!sources]
> - SciPy, [scipy.stats.ks_2samp](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html), bản 1.18.0, xem ngày 23/12/2026: thống kê là khoảng cách lớn nhất giữa hai hàm phân phối thực nghiệm; cách chọn p chính xác hay tiệm cận.
> - pandas, [Tài liệu API](https://pandas.pydata.org/docs/), dùng cho bảng báo cáo.
