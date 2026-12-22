---
id: fnd-06
title: "Chuyên sâu: Xác suất, Bayes và phân phối"
format: lecture
---

Một bộ lọc thư rác dựa vào một từ khóa X. Từ đó xuất hiện trong 75% thư rác (spam) và chỉ 10% thư thường. Một thư có từ X: khả năng nó là spam bao nhiêu?

Câu trả lời phụ thuộc vào thứ bộ lọc không nhìn thấy: tỉ lệ spam trong hộp thư. Nếu 20% thư là spam, thư có X là spam với xác suất 65%. Nếu chỉ 2%: 13%.

```figure
/images/fig/ds/prob-bayes.png | Trong 1.000 thư, những thư có từ X chia thành spam và thư thường, với tỉ lệ nền 20% và 2%. Cùng một từ khóa, kết luận khác hẳn.
```

Bài này gồm định lý Bayes, kỳ vọng và phương sai, hiệp phương sai, và phân phối chuẩn.

## Định lý Bayes, đếm bằng tay

Đếm trên 1.000 thư với tỉ lệ nền 20%: 200 spam, 75% trong số đó có X, tức 150 thư. 800 thư thường, 10% có X, tức 80 thư. Có 230 thư chứa X, trong đó 150 là spam: $150/230 \approx 0{,}652$.

Với tỉ lệ nền 2%: 20 spam cho 15 thư có X, 980 thư thường cho 98 thư có X. Chỉ $15/113 \approx 0{,}133$. Thư thường đông hơn nhiều, nên 10% của chúng lấn át 75% của nhóm spam nhỏ.

Viết thành công thức, với $S$ là spam và $N$ là thư thường:

$$
P(S \mid X) = \frac{P(X \mid S)\,P(S)}{P(X)}
$$

$P(S)$ là **tiên nghiệm** (prior), $P(X \mid S)$ là **khả năng** (likelihood), $P(S \mid X)$ là **hậu nghiệm** (posterior). Mẫu số là xác suất gặp X, cộng cả hai nhóm: $P(X) = P(X \mid S)P(S) + P(X \mid N)P(N) = 0{,}75 \cdot 0{,}2 + 0{,}1 \cdot 0{,}8 = 0{,}23$. Bỏ qua tiên nghiệm là lỗi bỏ qua tỉ lệ nền (base rate fallacy).

## Kỳ vọng và phương sai

Biến $Z$ nhận 0, 1, 2 với xác suất 0,5; 0,3; 0,2.

- Kỳ vọng: $E[Z] = 0 \cdot 0{,}5 + 1 \cdot 0{,}3 + 2 \cdot 0{,}2 = 0{,}7$.
- Phương sai, trung bình bình phương độ lệch: $0{,}49 \cdot 0{,}5 + 0{,}09 \cdot 0{,}3 + 1{,}69 \cdot 0{,}2 = 0{,}61$. Độ lệch chuẩn $\sqrt{0{,}61} \approx 0{,}78$.

## Hiệp phương sai

Với $x = 1, 2, 3, 4$ và $y = 2, 4, 5, 9$: trung bình 2,5 và 5. Tích các độ lệch là $1{,}5 \cdot 3 + 0{,}5 \cdot 1 + 0 + 1{,}5 \cdot 4 = 11$. Chia cho $n - 1 = 3$: hiệp phương sai 3,67.

Dương nghĩa là hai biến cùng lên cùng xuống. Chia cho hai độ lệch chuẩn ra tương quan Pearson 0,965, không phụ thuộc đơn vị. Bài [Thống kê đủ dùng với SciPy, Correlation và Data Quality](/#/lesson/ds-04) đọc tương quan trên dữ liệu thật.

Chia cho $n - 1$ thay vì $n$ (hiệu chỉnh Bessel): trung bình mẫu đã được kéo về phía chính các điểm dữ liệu, nên chia $n$ cho phương sai hơi nhỏ hơn thực tế.

## Phân phối chuẩn và luật số lớn

Phân phối chuẩn $N(\mu, \sigma^2)$ có mật độ hình chuông, cao nhất tại $\mu$. Với $N(0, 1)$, mật độ tại 0 là 0,399, tại $\pm 1$ là 0,242.

Lấy mẫu từ $N(10, 4)$: 50 mẫu cho trung bình 10,18 nhưng phương sai 2,36, xa giá trị thật 4. 10.000 mẫu cho 9,98 và 4,06. Mẫu nhỏ ước lượng phương sai rất kém; mẫu lớn dần về đúng giá trị (luật số lớn).

Thử đổi cỡ mẫu và độ lệch chuẩn:

```playground
probability-sampling
```

## Khi nào dùng

- Đọc một chỉ báo (từ khóa, kết quả xét nghiệm, cảnh báo của mô hình): luôn hỏi tỉ lệ nền.
- Tóm tắt một biến: kỳ vọng và độ lệch chuẩn; hai biến: hiệp phương sai và tương quan.
- Ước lượng từ mẫu: dùng `ddof=1`, và nhớ rằng mẫu nhỏ cho số dao động lớn.

## Tự kiểm tra

**1.** Một bệnh có ở 1% dân số. Xét nghiệm dương tính với 90% người bệnh và 5% người khỏe. Người có kết quả dương tính mắc bệnh với xác suất bao nhiêu?

> [!solution] Lời giải
> Trong 10.000 người: 100 người bệnh cho 90 dương tính; 9.900 người khỏe cho 495 dương tính. $90/585 \approx 15{,}4\%$. Phần lớn người dương tính là người khỏe, vì người khỏe đông hơn gấp 99 lần.

**2.** Với $Z$ ở trên, tính kỳ vọng và phương sai của $2Z + 1$.

> [!solution] Lời giải
> Kỳ vọng $2 \cdot 0{,}7 + 1 = 2{,}4$. Phương sai $2^2 \cdot 0{,}61 = 2{,}44$: cộng hằng số không đổi độ phân tán, nhân với 2 làm phương sai gấp 4.

**3.** Với tỉ lệ nền 2%, muốn thư có từ X là spam với xác suất trên 50%, nên giảm $P(X \mid N)$ hay tăng $P(X \mid S)$? Thử $P(X \mid N) = 0{,}01$.

> [!solution] Lời giải
> Thư có X gồm 15 spam và $980 \cdot 0{,}01 = 9{,}8$ thư thường: $15/24{,}8 \approx 60{,}5\%$. Tăng $P(X \mid S)$ lên tối đa 1 chỉ cho $20/118 \approx 17\%$. Khi tỉ lệ nền thấp, báo nhầm trên nhóm đông mới là chỗ cần sửa.

## Thực hành với code

Định lý Bayes với hai tỉ lệ nền:

```snippet
bayes_theorem
```

```output
P(X=1) = 0.2300
P(Spam | X=1) = 0.652174 (65.22%)
P(Normal | X=1) = 0.347826 (34.78%)
Khi prior=0.02 -> P(X=1)=0.1130, P(Spam | X=1)=0.132743
```

Kỳ vọng, phương sai, hiệp phương sai và tương quan, đối chiếu với `np.cov` và `np.corrcoef`:

```snippet
moments_cov
```

```output
E[Z] = 0.7000, Var(Z) = 0.6100, std(Z) = 0.781025
Cov(x, y) = 3.666667, Pearson r = 0.964764
```

Mật độ chuẩn và lấy mẫu:

```snippet
gaussian_sampling
```

```output
[0.241971, 0.398942, 0.241971, 0.053991]
N=   50 -> mean_hat = 10.1824, var_hat = 2.3610
N=10000 -> mean_hat = 9.9768, var_hat = 4.0550
```

> [!deep] Đào sâu: hiệp phương sai bằng 0 chưa phải độc lập
> Cho $X$ nhận $-1, 0, 1$ với xác suất bằng nhau và $Y = X^2$. $Y$ hoàn toàn do $X$ quyết định, vậy mà $\mathrm{Cov}(X, Y) = E[X^3] - E[X]\,E[X^2] = 0 - 0 = 0$.
>
> Hiệp phương sai chỉ đo quan hệ tuyến tính. Độc lập kéo theo hiệp phương sai bằng 0, chiều ngược lại thì không.

> [!deep] Đào sâu: hợp lý cực đại và cross-entropy
> Mô hình phân loại nhị phân dự đoán $p$ là xác suất nhãn 1. Xác suất của cả tập nhãn là tích $p_i^{y_i}(1 - p_i)^{1 - y_i}$. Lấy log rồi đổi dấu ra binary cross-entropy:
>
> $$
> -\sum_i \big[y_i \log p_i + (1 - y_i)\log(1 - p_i)\big]
> $$
>
> Cực tiểu cross-entropy chính là tìm tham số làm dữ liệu quan sát được có khả năng cao nhất. Một mẫu nhãn 1 dự đoán 0,8 góp $-\log 0{,}8 \approx 0{,}22$.

> [!sources]
> - Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/), 2020, chương 6 (xác suất và phân phối).
> - Zhang, Lipton, Li, Smola, [Dive into Deep Learning](https://d2l.ai/), mục Probability and Statistics trong chương Preliminaries.
