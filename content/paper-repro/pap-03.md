---
id: pap-03
title: Tìm implementation chính thức và tái lập bằng thư viện hiện có
format: lecture
---

Bản tái lập mạng residual có cổng (lấy từ paper mẫu trong [Đọc paper có hệ thống: Abstract, Method, Bảng và Biểu đồ](/#/lesson/pap-01)) đạt test AUC 0,7968 trên dữ liệu rời mạng, kém LogReg 0,8376 và kém cả MLP thường 0,8107. Tái lập thất bại? Chưa vội kết luận: hãy đổi số epoch, đổi seed, đổi cách chia dữ liệu.

```figure
/images/fig/pap/pap-repro-epochs.png
caption: Test AUC sau mỗi 20 epoch, cùng split 640/160, seed 42. Không epoch nào đưa được mạng nào lên tới LogReg. Bản tái lập cao nhất 0,810 ở epoch 40, MLP thường 0,811 ở epoch 80 đến 100; tới 400 epoch cả hai còn khoảng 0,70 đến 0,72.
```

Con số 0,7968 phụ thuộc vào việc dừng ở epoch 80; dừng ở epoch 40 thì bản tái lập được 0,8103. Nếu số epoch được chọn bằng cách nhìn tập test, tập test đã thành tập chỉnh tham số, dù kết quả đẹp hay xấu.

## Từ paper đến bản tái lập

```pipeline
Tìm code chính thức | đường dẫn trong paper hoặc trang của nhóm tác giả
Kiểm repo | ghim phiên bản, script seed, cách chia dữ liệu, log hoặc trọng số
Dựng lại khối cốt lõi | ghép từ torch.nn có sẵn
*Kiểm bất biến | shape, số tham số, gradient, seed
So trong cùng điều kiện | cùng split, nhiều seed, nhiều fold
caption: Năm bước của bài. Repo thiếu phần lớn các mục ở bước 2 có thể tốn thời gian hơn tự dựng lại từ paper.
```

## Tính tay: đếm tham số

Đếm tham số là phép kiểm rẻ nhất: lệch với bảng của paper nghĩa là đã hiểu sai kiến trúc. Với 12 cột đầu vào, chiều ẩn 32 và 2 khối:

- Tầng vào: $12 \times 32 + 32 = 416$.
- Mỗi khối: LayerNorm $2 \times 32 = 64$, hai tầng Linear $2 \times (32 \times 32 + 32) = 2.112$, cộng lại 2.176.
- Đầu ra: LayerNorm 64 và Linear $32 + 1 = 33$, cộng lại 97.
- Tổng: $416 + 2 \times 2.176 + 97 = 4.865$, khớp con số PyTorch đếm.

## Một split, một seed là chưa đủ

```figure
/images/fig/pap/pap-repro-seeds.png
caption: Test AUC sau 80 epoch khi chỉ đổi seed khởi tạo của PyTorch (0 đến 9). Bản tái lập đi từ 0,772 đến 0,811, MLP thường từ 0,813 đến 0,827.
```

Trên split này, bản tái lập kém MLP thường ở cả 10 seed. Nhưng với 5-fold cross-validation, cùng 80 epoch: LogReg 0,8188, bản tái lập 0,8138, MLP thường 0,8060. Thứ tự giữa hai mạng đảo ngược khi đổi cách chia dữ liệu; chỉ LogReg đứng đầu ở cả hai cách đo.

> [!warn] Cần lưu ý
> Paper ở đây là paper mẫu tự tạo của khóa, và hai repo được chấm trong ví dụ là mô tả giả định. Các con số AUC là kết quả chạy thật trên `telecom_churn.csv`, một bảng tổng hợp 800 dòng; trên bảng nhỏ như vậy, LogReg là đối thủ khó vượt.

## Tự kiểm tra

**1.** Đổi đầu vào thành 20 cột, giữ chiều ẩn 32 và 2 khối. Mạng có bao nhiêu tham số?

> [!solution] Lời giải
> Tầng vào $20 \times 32 + 32 = 672$, hai khối $2 \times 2.176 = 4.352$, đầu ra 97. Tổng 5.121. Chỉ tầng vào thay đổi.

**2.** Bạn muốn báo cáo kết quả bản tái lập. Nên ghi con số nào?

> [!solution] Lời giải
> AUC trung bình qua các fold (0,8138), với số epoch chọn trên dữ liệu kiểm định trong tập huấn luyện, kèm độ dao động theo seed. Không ghi 0,7968, và cũng không đổi sang 0,8103 của epoch 40: cả hai là một split, một seed và một số epoch chọn khi đã nhìn tập test.

**3.** Vì sao bản tái lập đạt điểm tốt nhất sớm (40 epoch: 0,8103) còn MLP thường cần khoảng 80 đến 100 epoch mới đạt đỉnh (0,8107)?

> [!solution] Lời giải
> Một cách giải thích: nhờ đường tắt cộng thẳng, đầu ra của bản tái lập lúc đầu gần một hàm tuyến tính của tầng vào, nên nó nhanh chóng giống LogReg. MLP thường phải học qua hai tầng ReLU. Sau đó cả hai cùng học thuộc 640 dòng và tụt điểm.

**4.** Ví dụ dựng hai mô hình với cùng seed và thấy đầu ra giống hệt nhau. Phép kiểm này chứng minh được gì?

> [!solution] Lời giải
> Chỉ chứng minh khởi tạo phụ thuộc đúng vào seed. Nó không bảo đảm huấn luyện cho cùng kết quả trên máy khác, phiên bản PyTorch khác, hay giữa CPU và GPU.

## Thực hành với code

File `examples/paper-repro/pap-03.py` chấm hai repo mẫu, dựng mạng bằng `torch.nn`, kiểm bất biến, rồi so với LogReg trên `datasets/telecom_churn.csv`.

```snippet
repo_audit_checklist
```

```snippet
pytorch_core_repro
```

```snippet
verify_shapes_gradients_seed
```

```output
Verification checks: {'output_shape': (16, 1), 'trainable_params': 4865, 'stem_grad_norm': 0.65299, 'seed_max_diff': 0.0}
```

```snippet
repro_vs_sklearn
```

```output
                     model  test_auc  test_logloss
sklearn_LogisticRegression    0.8376        0.4187
          PyTorch_PlainMLP    0.8107        0.4471
PyTorch_ResidualGatedRepro    0.7968        0.4673
```

```snippet
robustness_checks
```

```output
10 seed PyTorch, PlainMLP: test AUC từ 0.8134 đến 0.8273, trung bình 0.8188
10 seed PyTorch, ResidualGated: test AUC từ 0.7716 đến 0.8113, trung bình 0.7889
5-fold CV, 80 epoch: LogReg 0.8188 | PlainMLP 0.8060 | ResidualGated 0.8138
Test AUC theo epoch, PlainMLP: 40: 0.7593, 80: 0.8107, 160: 0.8004, 400: 0.7183
Test AUC theo epoch, ResidualGated: 40: 0.8103, 80: 0.7968, 160: 0.7623, 400: 0.7008
```

> [!deep] Đào sâu: seed và tính tái lập trong PyTorch
> Tài liệu PyTorch ghi rằng kết quả không được bảo đảm tái lập hoàn toàn giữa các bản phát hành, các commit hay các nền tảng, và có thể khác giữa CPU với GPU dù cùng seed. `torch.manual_seed` đặt seed cho bộ sinh số ngẫu nhiên; `torch.use_deterministic_algorithms(True)` buộc dùng bản cài đặt tất định khi có, và báo lỗi với phép toán không có bản tất định. Vì vậy một bản tái lập nên ghi phiên bản thư viện, phần cứng và seed bên cạnh con số.

> [!deep] Đào sâu: khi không có code chính thức
> Dựng từ phần nhỏ nhất: một khối, kiểm shape và số tham số với bảng của paper, rồi cho mạng học thuộc một lô 16 dòng (loss phải về gần 0). Lô nhỏ không học thuộc được thì lỗi nằm ở code, chưa cần nghĩ tới siêu tham số. Chỉ khi các bước này qua mới chạy trên toàn bộ dữ liệu.

> [!sources]
> - PyTorch, [Reproducibility](https://docs.pytorch.org/docs/2.16/notes/randomness.html), bản tài liệu 2.16, xem ngày 23/12/2026: giới hạn tái lập, `torch.manual_seed`, `torch.use_deterministic_algorithms`.
> - scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html), tài liệu trực tuyến.
