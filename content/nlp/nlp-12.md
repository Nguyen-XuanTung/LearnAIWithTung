---
id: nlp-12
title: Dự án NLP hoàn chỉnh tiếng Việt
format: lecture
---

## Mô hình này dùng được chưa?

Một shop muốn tự phân loại phản hồi khen hay chê, và gợi ý phản hồi cũ giống nhất cho nhân viên chăm sóc khách hàng. Dữ liệu có sẵn là `product_reviews_vi.csv`. Hình dưới là xác suất khen mà mô hình TF-IDF + Logistic Regression đưa ra cho từng câu khi chưa thấy câu đó:

```figure
/images/fig/nlp/nlp-review-probs.png | Xác suất khen của 28 câu khi để riêng cả nhóm và của 14 câu thử mới
caption: Chấm tròn xanh là câu khen, ô vuông cam là câu chê; bên phải đường đứt là đoán khen. Hàng trên: mọi câu chê đều bị đoán khen, đa số câu khen bị đoán chê. Hàng dưới: các xác suất chỉ nằm giữa 0,37 và 0,73. Tính bằng hàm run_project của ví dụ.
```

Bài này đi đủ các bước của một dự án nhỏ để trả lời câu hỏi đó:

```pipeline
Kiểm tra dữ liệu | câu lặp, nhóm gần trùng, tỉ lệ nhãn
Chia và chấm | để riêng cả nhóm, so với mốc đơn giản
*Phân tích lỗi | từ nào đẩy dự đoán
Thử câu mới | phủ định, câu tương phản, chữ có dấu
Lưu pipeline | nạp lại phải ra cùng số
Tính năng dùng ngay | tìm phản hồi giống nhất
caption: Các bước của dự án trong ví dụ.
```

## Bước 1: kiểm tra dữ liệu

```output
300 dòng, 28 câu khác nhau, 20 nhóm
Số lần lặp mỗi câu: [5, 15]
Nhóm 3 câu gần trùng: 4
Khen/chê theo câu: 16/12
```

300 dòng chỉ là 28 câu, mỗi câu lặp 5 hoặc 15 lần. Có những câu chỉ khác nhau vài từ, nên ví dụ gom chúng thành nhóm theo tỉ lệ từ chung (hệ số Jaccard), ngưỡng 0,5:

$$
J(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert}
$$

Tính tay: "Giao hang dung hen, dong goi can than, san pham xuat sac" và "Giao hang sieu nhanh, dong goi can than, san pham xuat sac" có 12 từ mỗi câu, chung 10 từ, hợp lại 14 từ. $J = 10/14 = 0{,}71$, cùng nhóm.

## Bước 2: chấm bằng cách để riêng cả nhóm

Nếu câu gần trùng còn trong tập học, mô hình chỉ cần nhớ. Vì vậy mỗi lần để riêng cả một nhóm, học trên các nhóm còn lại, rồi đoán từng câu của nhóm bị để riêng.

```output
Luôn đoán khen:  16/28
TF-IDF + LogReg: 5/28
P(khen) từ 0.39 đến 0.68
```

Mô hình thua cả mốc luôn đoán khen. Xác suất không lần nào ra khỏi khoảng 0,39 đến 0,68: với câu chưa gặp, mô hình gần như không có ý kiến.

## Bước 3: phân tích lỗi

Xem từng phần đóng góp vào logit của một câu chê bị đoán khen. Logistic Regression cộng hệ số chặn $b$ với giá trị TF-IDF $x_k$ nhân hệ số $w_k$ của từng đặc trưng:

```output
San pham de hong, dung hai ngay da loi va nong may
Câu học: 16 khen, 9 chê
hệ số chặn:          +0.44
san:                 +0.08
san pham:            +0.08
pham:                +0.08
các đặc trưng khác:  +0.00
logit 0.69 -> P(khen) 0.67
Câu học có 'san pham': 3, đều khen
```

$$
P(y = 1) = \frac{1}{1 + e^{-(b + \sum_k w_k x_k)}}
$$

Tính tay: $0{,}44 + 3 \cdot 0{,}08 = 0{,}68$, ví dụ in 0,69 vì cộng trước khi làm tròn. $1/(1 + e^{-0{,}69}) = 0{,}67$.

Chữ "hong" chưa gặp lần nào. Các chữ khác như "loi", "nong", "may" có trong câu học nhưng với nghĩa khác ("tra loi", "lam nong nhanh", "duong may"), đẩy về cả hai phía và cộng lại gần bằng 0. Còn lại hệ số chặn, đến từ việc câu học có nhiều câu khen hơn, và chữ "san pham", vốn chỉ còn trong câu khen. Mô hình đang đoán theo chủ đề và tỉ lệ nhãn, không theo cảm xúc.

## Bước 4: thử câu mới

Ví dụ học trên cả 28 câu rồi thử 14 câu tự viết, có phủ định, câu tương phản và một câu có dấu:

```output
Luôn đoán khen: 6/14
TF-IDF + LogReg: 10/14
  sai: 0.498 San pham khong loi, dung rat on
  sai: 0.500 Pin khong trau nhu quang cao
```

10/14 hơn mốc, nhưng hai câu sai nằm sát ngưỡng 0,5. Chữ "khong" có ở cả câu khen lẫn câu chê, nên mô hình không đọc được phủ định.

## Bước 5 và 6: lưu pipeline, tìm phản hồi giống nhất

Lưu cả pipeline, gồm hàm tiền xử lý, TF-IDF và mô hình, rồi nạp lại và chấm cùng một câu gõ theo kiểu NFD:

```output
Câu NFD sau tiền xử lý giống câu NFC: True
P(khen) trước và sau khi nạp: 0.593 0.593
```

Tính năng tìm phản hồi giống nhất chỉ cần TF-IDF và cosine, và đã dùng được: hỏi "Pin nhanh het va sac khong vao" thì phản hồi về pin đứng đầu.

```output
0.49 Pin tut nhanh, sac khong vao dien sau mot tuan su dung
```

## Kết luận của dự án

- Chưa triển khai bộ phân loại: dữ liệu chỉ có 28 câu, 20 nhóm, và mô hình đoán theo chủ đề.
- Có thể triển khai tìm phản hồi giống nhất ngay.
- Việc cần làm tiếp: thu phản hồi thật, nhiều cách nói, mỗi chủ đề có cả khen lẫn chê, rồi đo lại bằng cách để riêng cả nhóm.

## Tự kiểm tra

**1.** Tính hệ số Jaccard của "San pham sai mo ta, dung hai ngay da loi va nong may" và "San pham de hong, dung hai ngay da loi va nong may". Hai câu có cùng nhóm không?

> [!solution] Lời giải
> Câu đầu có 13 từ, câu sau 12 từ, chung 10 từ: san, pham, dung, hai, ngay, da, loi, va, nong, may. Hợp lại $13 + 12 - 10 = 15$ từ. $J = 10/15 = 0{,}67 \ge 0{,}5$, nên cùng nhóm.

**2.** Nếu chia ngẫu nhiên 300 dòng thay vì để riêng cả nhóm, điểm sẽ ra sao?

> [!solution] Lời giải
> Gần như đúng hết, vì hầu hết câu có mặt ở cả tập học lẫn tập kiểm tra. Bài [Text Classification và Sentiment Analysis: Truyền thống vs Hiện đại](/#/lesson/nlp-03) đo đúng việc này: chia ngẫu nhiên 50 lần, lần nào cũng đúng hết. Con số đó đo trí nhớ, không đo khả năng đoán câu mới.

**3.** 10/14 trên câu thử mới có đủ để triển khai không?

> [!solution] Lời giải
> Chưa. Mỗi câu là khoảng 7 điểm phần trăm, hai câu sai nằm sát ngưỡng 0,5, và mọi xác suất chỉ nằm giữa 0,37 và 0,73. Đổi vài chữ là kết quả có thể lật. Cần nhiều câu thử hơn, và trước hết là nhiều dữ liệu học hơn.

## Thực hành với code

Ví dụ: `examples/nlp/nlp-12.py`. Tiền xử lý và gom nhóm câu gần trùng:

```snippet
vi_preprocessor
```

```snippet
audit_groups
```

Pipeline, cách chấm theo nhóm và đóng góp của từng đặc trưng:

```snippet
grouped_eval
```

Câu thử mới, lưu và nạp lại, tìm phản hồi giống nhất:

```snippet
challenge_save_search
```

```snippet
main_run
```

> [!deep] Đào sâu: joblib lưu hàm tiền xử lý theo tên
> Pipeline của ví dụ gắn `preprocess_vietnamese_review` vào TF-IDF. joblib dùng pickle, và pickle lưu một hàm bằng tên module và tên hàm, không lưu mã của nó. Chương trình phục vụ phải nhập được đúng hàm đó ở đúng chỗ, nếu không sẽ lỗi khi nạp; sửa hàm mà không huấn luyện lại thì mô hình nhận đầu vào khác lúc học.
>
> Tài liệu scikit-learn về lưu mô hình cũng nhắc hai điều: chỉ nạp tệp từ nguồn tin cậy, vì nạp pickle có thể chạy mã tùy ý; và nạp bằng đúng phiên bản scikit-learn đã dùng khi lưu.

> [!sources]
> - scikit-learn User Guide: `Pipeline`, `TfidfVectorizer`, `LogisticRegression`, lưu mô hình (model persistence).
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương phân loại văn bản và Logistic Regression.
