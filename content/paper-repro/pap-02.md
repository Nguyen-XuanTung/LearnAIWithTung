---
id: pap-02
title: Phân tích Ablation Study, Baseline và Limitations
format: lecture
---

Một mô hình gộp LogReg với LightGBM, thêm hai đặc trưng tỉ lệ và target encoding, đạt AUC 0,8181 trên dữ liệu rời mạng. Bảng kết quả ghi nó hơn LogReg 0,0103. Nhưng LogReg trong bảng dùng C = 0,002, phạt mạnh đến mức gần như không học được gì.

```figure
/images/fig/pap/pap-baseline-gap.png
caption: AUC trung bình trên cùng 5 fold của telecom_churn.csv. So với LogReg C = 0,002 mô hình đề xuất hơn 0,0103; so với LogReg C = 0,5 nó kém 0,0015.
```

Chỉ đổi một tham số của baseline, khoảng cách đổi dấu. Một baseline công bằng phải được chỉnh với cùng công sức và cùng cách chia dữ liệu như phương pháp đề xuất.

## Ablation: bỏ từng phần

Ablation bỏ đi một thành phần mỗi lần rồi đo lại. Phần nào đáng giữ thì bỏ đi phải làm điểm giảm.

```stack
Gộp mềm LogReg 0,7 và LightGBM 0,3 | bỏ nhánh LightGBM: 0,8190
Target encoding cho contract_type | bỏ: 0,8177
Hai cột tỉ lệ phí trên GB, khiếu nại trên tháng | bỏ: 0,8174
*Cột gốc và one-hot | chỉ LogReg trên đây: 0,8196
caption: Bản đầy đủ đạt 0,8181. Bỏ hai cột tỉ lệ hay target encoding, AUC giảm chưa tới 0,001; bỏ nhánh LightGBM, AUC tăng 0,0009. Mọi chênh lệch đều nhỏ hơn nhiều độ dao động giữa các fold: không thành phần nào chứng minh được giá trị.
```

Target encoding của cột chỉ có 3 giá trị gần như không thêm gì khi cột đó đã được one-hot: mỗi giá trị chỉ nhận một con số, tức một tổ hợp của ba cột one-hot.

## Tính tay: so trên từng fold

Std AUC giữa các fold là 0,023, lớn gấp mười sáu lần khoảng cách 0,0014. Nhưng hai mô hình chạy trên cùng các fold, và fold khó thì khó cho cả hai.

```figure
/images/fig/pap/pap-paired-folds.png
caption: AUC của hai mô hình trên từng fold. Fold 1 khó cho cả hai (0,777 và 0,779), nên so từng cặp chặt hơn nhiều so với so hai trung bình.
```

- Hiệu từng fold (baseline trừ đề xuất): −0,0020; −0,0042; 0; −0,0026; 0,0161.
- Trung bình 0,0014, std của hiệu 0,0075, nhỏ hơn std của từng mô hình khoảng 3 lần.
- Baseline hơn rõ ở fold 5, kém nhẹ ở 3 fold; ở fold 3 hai bên chênh chưa tới 0,0001 (dòng kết quả đếm fold này cho baseline nên ghi 2/5). Khoảng cách nhỏ hơn độ dao động của hiệu: không nói được bên nào tốt hơn, và chắc chắn không có bằng chứng cho mô hình phức tạp.

## Limitations: nhìn vào từng nhóm

Chia bản đầy đủ theo loại hợp đồng, rồi so LogLoss của mô hình với LogLoss khi đoán hằng bằng tỉ lệ rời mạng của chính nhóm:

- Theo tháng: 408 khách, 42,6% rời mạng. LogLoss 0,595, đoán hằng 0,682.
- Một năm: 215 khách, 12,1%. LogLoss 0,330, đoán hằng 0,369.
- Hai năm: 177 khách, 6,2%. LogLoss 0,237, đoán hằng 0,233.

Nhóm hai năm có LogLoss thấp nhất nhưng còn kém việc đoán hằng số 6,2% (0,237 so với 0,233); nhóm theo tháng hơn 0,087. LogLoss thấp ở đây đến từ tỉ lệ nền, không từ mô hình. Nhóm này cũng chỉ có khoảng $177 \times 0{,}062 \approx 11$ khách rời mạng, nên AUC 0,606 của nó dao động rất mạnh.

## Tự kiểm tra

**1.** Vì sao AUC trong từng nhóm hợp đồng (0,606 đến 0,739) đều thấp hơn AUC toàn bộ (0,8181)?

> [!solution] Lời giải
> Loại hợp đồng là tín hiệu mạnh nhất: xếp khách hai năm dưới khách theo tháng đã đúng rất nhiều cặp. Trong một nhóm, tín hiệu đó biến mất, mô hình phải xếp hạng bằng các cột còn lại.

**2.** Nhóm hai năm có 11 khách rời mạng và 166 khách ở lại. Một cặp xếp sai làm AUC đổi bao nhiêu?

> [!solution] Lời giải
> $11 \times 166 = 1.826$ cặp, mỗi cặp khoảng 0,00055. Chỉ một khách rời mạng bị xếp thấp là kéo theo 166 cặp, tức khoảng 0,09 AUC.

**3.** Một paper chỉ báo cáo bản đầy đủ và bản "không có thành phần X". Còn thiếu gì?

> [!solution] Lời giải
> Thiếu dòng chỉ có baseline đã chỉnh, để biết cả hệ thống hơn bao nhiêu; thiếu std hoặc hiệu từng fold; và nếu bỏ X làm điểm tăng thì X không có lý do để ở lại.

**4.** Bỏ nhánh LightGBM, AUC tăng 0,0009. Có nên kết luận LightGBM có hại?

> [!solution] Lời giải
> Không. 0,0009 nhỏ hơn nhiều so với độ dao động của hiệu giữa các fold (0,0075). Kết luận đúng là LightGBM không chứng minh được giá trị, nên bản đơn giản hơn thắng.

## Thực hành với code

File `examples/paper-repro/pap-02.py` chạy mọi biến thể trên cùng 5 fold của `datasets/telecom_churn.csv`.

```snippet
unfair_vs_fair_baseline
```

```output
                           variant  cv_auc_mean  cv_auc_std  claimed_gap_vs_this
    Weak_Baseline (LogReg C=0.002)       0.8078      0.0374               0.0103
Fair_Tuned_Baseline (LogReg C=0.5)       0.8196      0.0226              -0.0015
   Proposed_Complex (FE+TE+Hybrid)       0.8181      0.0246               0.0000
```

```snippet
ablation_study_runner
```

```output
                    ablation_row  cv_auc_mean  cv_auc_std  oof_logloss  delta_vs_full
    Full_Proposed (FE+TE+Hybrid)       0.8181      0.0246       0.4444         0.0000
               w/o_Domain_Ratios       0.8174      0.0222       0.4437        -0.0007
                      w/o_OOF_TE       0.8177      0.0260       0.4438        -0.0004
w/o_LGBM_Branch (Only LogReg+FE)       0.8190      0.0225       0.4444         0.0009
Fair_Tuned_Baseline (Raw LogReg)       0.8196      0.0226       0.4439         0.0014
```

Thời gian chạy được in riêng và không chép vào đây vì đổi theo máy; bản đầy đủ luôn chậm hơn vì phải huấn luyện thêm LightGBM và các đặc trưng.

```snippet
paired_fold_check
```

```output
Hiệu từng fold: [-0.002, -0.0042, 0.0, -0.0026, 0.0161] | baseline hơn ở 2/5 fold
Hiệu trung bình 0.0014, std của hiệu 0.0075, std AUC của baseline 0.0226
```

```snippet
limitations_slice_audit
```

```output
 contract_type  n_samples  churn_rate  subgroup_auc  subgroup_logloss  logloss_base_rate
Month-to-month        408      0.4265        0.7390            0.5951             0.6823
      One year        215      0.1209        0.7338            0.3296             0.3688
      Two year        177      0.0621        0.6062            0.2367             0.2328
```

> [!deep] Đào sâu: bỏ từng phần hay thêm từng phần
> Ablation bỏ từng phần đo đóng góp của mỗi phần khi các phần khác vẫn còn. Hai thành phần làm cùng một việc (ở đây target encoding và one-hot của cùng một cột) sẽ cùng có vẻ vô dụng, dù bỏ cả hai thì điểm giảm. Cách bổ sung là thêm dần từ baseline, ghi điểm sau mỗi bước, và giữ cả hai bảng.

> [!deep] Đào sâu: viết phần limitations
> Một phần limitations có ích nêu nhóm dữ liệu mô hình làm kém, kèm số mẫu và số ca dương của nhóm đó, và mốc đơn giản để so (như LogLoss của việc đoán hằng). Câu chung chung như "cần thêm dữ liệu" không giúp người đọc quyết định có dùng mô hình hay không.

> [!sources]
> - Gareth James và cộng sự, *An Introduction to Statistical Learning with Applications in Python* (2023), chương 5 Resampling Methods: cross-validation và độ dao động giữa các fold.
> - scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html), tài liệu trực tuyến.
