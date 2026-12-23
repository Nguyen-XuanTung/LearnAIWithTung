---
id: pap-01
title: "Đọc paper có hệ thống: Abstract, Method, Bảng và Biểu đồ"
format: lecture
---

Giả sử Hình 1 của một paper có cột của phương pháp đề xuất cao gấp đôi cột baseline. Đọc số trên trục thì thấy 84,2% và 85,4%. Hình nói "gấp đôi", con số nói "hơn 1,2 điểm".

```figure
/images/fig/pap/pap-truncated-axis.png
caption: Cùng hai con số 84,2 và 85,4 (std 0,6 và 0,5) vẽ hai cách. Trục cắt ở 83 làm cột đề xuất cao gấp đôi; trục từ 0 cho thấy hai cột gần bằng nhau và thanh std gần chạm nhau.
```

Đọc paper là kiểm tra từng bằng chứng như vậy: hình, bảng, rồi cách chạy thí nghiệm. Bài này đi qua ba lượt đọc và ba phép kiểm tra nhanh.

## Ba lượt đọc

```pipeline
Lượt 1, 5 đến 10 phút | tiêu đề, tóm tắt, mở đầu, tên các mục, kết luận
*Lượt 2, tới 1 giờ | hình, bảng, phương pháp, bỏ qua chứng minh
Lượt 3, vài giờ | dựng lại bài trong đầu với cùng giả định
caption: Ba lượt đọc theo S. Keshav. Sau lượt 1 trả lời được năm câu: loại bài, bối cảnh, giả định có hợp lý, đóng góp chính, viết có rõ không. Lượt 3 mất bốn, năm giờ với người mới, khoảng một giờ với người đọc quen.
```

Ba phép kiểm tra dưới đây thuộc lượt 2. Không cần đọc hết phần phương pháp mới làm được.

## Tính tay ba phép kiểm tra

**Trục cắt.** Với trục bắt đầu từ 83, chiều cao hai cột là $85{,}4 - 83 = 2{,}4$ và $84{,}2 - 83 = 1{,}2$, tỉ lệ 2. Mức tăng thật là $1{,}2/84{,}2 \approx 1{,}43\%$.

**Khoảng cách so với độ dao động.** Một bảng mẫu tự tạo có baseline tốt nhất 84,5 ± 0,5 và ba phương pháp đề xuất:

- X: 85,1, không ghi std. Không biết 0,6 điểm là tín hiệu hay may mắn.
- Y: 84,8 ± 0,7. Tỉ số $0{,}3/\sqrt{0{,}7^2 + 0{,}5^2} = 0{,}3/0{,}86 \approx 0{,}35$: khoảng cách nhỏ hơn độ dao động giữa các lần chạy.
- Z: 86,9 ± 0,4. Tỉ số $2{,}4/\sqrt{0{,}16 + 0{,}25} \approx 3{,}75$: khoảng cách gấp gần bốn lần độ dao động.

Tỉ số dưới 1 là quy tắc ngón tay cái để nghi ngờ, không phải một kiểm định.

**Seed.** Chính ví dụ của bài chạy hai mô hình trên `telecom_churn.csv` với 5 seed chia fold:

```figure
/images/fig/pap/pap-seed-spread.png
caption: AUC out-of-fold của 5 seed (42 đến 46). Cùng mô hình, cùng dữ liệu, chỉ đổi cách chia fold mà AUC đi từ 0,8164 đến 0,8228 với LogReg và từ 0,7950 đến 0,8093 với RandomForest.
```

Báo cáo seed đẹp nhất thay cho trung bình là có thêm 0,003 AUC với LogReg và 0,007 với RandomForest, không cần sửa gì trong mô hình. LogReg dùng solver lbfgs, không có ngẫu nhiên bên trong, nên toàn bộ dao động của nó đến từ cách chia fold.

> [!warn] Cần lưu ý
> Hình trục cắt và bảng ba phương pháp X, Y, Z là ví dụ tự tạo để luyện đọc, không trích từ paper nào. Chỉ phần seed là kết quả chạy thật, trên dữ liệu tổng hợp `telecom_churn.csv`.

## Tự kiểm tra

**1.** Một biểu đồ vẽ 72% và 75% trên trục bắt đầu từ 70. Cột lớn trông cao gấp mấy lần, và mức tăng thật là bao nhiêu?

> [!solution] Lời giải
> Chiều cao là 5 và 2, trông gấp 2,5 lần. Mức tăng thật là 3 điểm, tức $3/72 \approx 4{,}2\%$ tương đối.

**2.** Phương pháp W đạt 85,0 ± 0,2, baseline tốt nhất 84,5 ± 0,5. Tỉ số là bao nhiêu?

> [!solution] Lời giải
> $0{,}5/\sqrt{0{,}04 + 0{,}25} = 0{,}5/0{,}54 \approx 0{,}93$. Dưới 1, nên chưa thể nói W hơn baseline. Std nhỏ của W không đủ bù std lớn của baseline.

**3.** Một paper ghi "kết quả tốt nhất trong 5 lần chạy". Với RandomForest trong ví dụ, con số đó cao hơn trung bình bao nhiêu?

> [!solution] Lời giải
> 0,8093 so với trung bình 0,8023, hơn 0,007 AUC. Nhiều bảng in đậm những khoảng cách cỡ đó.

**4.** Sau lượt đọc đầu, bạn thấy paper giả định có hàng triệu ảnh có nhãn, còn bạn có 800 dòng dữ liệu bảng. Nên làm gì?

> [!solution] Lời giải
> Dừng ở lượt 1. Câu "giả định có hợp lý với mình không" đã trả lời là không. Ghi lại lý do để không phải đọc lại.

## Thực hành với code

File `examples/paper-repro/pap-01.py` thẩm định bảng mẫu, đo độ phóng đại của trục cắt và chạy 5 seed trên `datasets/telecom_churn.csv`.

```snippet
audit_benchmark_table
```

```output
           method  acc_mean  acc_std  params_m  is_proposed  margin_vs_best_base  snr_ratio    audit_verdict
       Baseline-A      84.2      0.6      12.0        False                 -0.3      -0.38         Baseline
       Baseline-B      84.5      0.5      18.0        False                  0.0       0.00         Baseline
Method-X (No std)      85.1      0.0      45.0         True                  0.6       1.20  RED_FLAG_NO_STD
 Method-Y (Noise)      84.8      0.7      55.0         True                  0.3       0.35     WITHIN_NOISE
Method-Z (Strong)      86.9      0.4      20.0         True                  2.4       3.75 SIGNIFICANT_GAIN
```

Hàm coi std bằng 0 là "không ghi std", nên tỉ số 1,20 của X không có nghĩa và dòng đó bị gắn cờ.

```snippet
chart_distortion_audit
```

```output
{'true_diff_pp': 1.2, 'true_relative_gain_pct': 1.43, 'truncated_visual_bar_ratio': 2.0}
```

```snippet
multi_seed_reality_check
```

```output
             model  mean_auc  std_auc  best_seed_cherrypick  worst_seed
LogisticRegression    0.8196   0.0020                0.8228      0.8164
 RandomForest(d=6)    0.8023   0.0053                0.8093      0.7950
```

> [!deep] Đào sâu: tỉ số trên std và sai số chuẩn
> Std trong bảng thường là độ lệch giữa các lần chạy. Nếu mỗi phương pháp chạy $n$ lần, sai số chuẩn của hiệu hai trung bình là $\sqrt{(\sigma_1^2 + \sigma_2^2)/n}$, nhỏ hơn mẫu số ở trên $\sqrt{n}$ lần. Với $n = 5$, khoảng cách của Y là $0{,}3/0{,}385 \approx 0{,}78$ sai số chuẩn, vẫn chưa thuyết phục; của Z là khoảng 8,4. Khi hai phương pháp chạy trên cùng các fold, so từng cặp fold còn chặt hơn. Paper không ghi $n$ thì không tính được, và đó cũng là điều đáng hỏi.

> [!deep] Đào sâu: baseline chép từ paper cũ
> Nhiều bảng chép số của baseline từ paper vài năm trước, còn phương pháp mới chạy với optimizer, lịch learning rate và tiền xử lý mới hơn. Khi đó khoảng cách đo cả tiến bộ của cách huấn luyện. [Phân tích Ablation Study, Baseline và Limitations](/#/lesson/pap-02) đi tiếp từ điểm này.

> [!sources]
> - S. Keshav, [How to Read a Paper](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf), 2007, bản lưu tại trang môn EE384M của Stanford, đọc ngày 23/12/2026: ba lượt đọc, thời gian mỗi lượt, năm câu hỏi sau lượt 1.
> - scikit-learn, [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), bản 1.10.0, xem ngày 23/12/2026: `random_state` chỉ dùng cho solver sag, saga và liblinear.
