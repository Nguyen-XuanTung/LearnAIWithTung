---
id: fnd-04
title: "Chuyên sâu: Đại số tuyến tính cho AI"
format: lecture
---

Một lớp tuyến tính (`nn.Linear(3, 2)` trong PyTorch) nhận 2 mẫu, mỗi mẫu 3 số, và trả về 2 số cho mỗi mẫu. Bên trong chỉ có một phép nhân ma trận:

$$
Z = X W^\top + b
$$

```matrix
[X]
1 2 0
*3 *1 *2
op: ·
[W]
*2 *-1 *3
0 4 1
op: →
[Z]
1 6
*12 4
caption: Số 12 là hàng thứ hai của X nhân từng số với hàng đầu của W rồi cộng lại: 6 − 1 + 6 = 11, cộng thêm 1 của b.
```

Bốn số của $Z$ là bốn tích vô hướng. Một lớp `nn.Linear(128, 10)` trên một lô (batch) 32 ảnh là 320 tích vô hướng, mỗi cái gồm 128 phép nhân. Bài này đi qua tích vô hướng, ma trận như một phép biến đổi, và cách giải hệ phương trình.

## Tích vô hướng đo mức cùng hướng

$$
u \cdot v = \sum_i u_i v_i = \lVert u \rVert \, \lVert v \rVert \cos\theta
$$

Với $u = (3;\ 4)$, $v = (4;\ 3)$: $u \cdot v = 12 + 12 = 24$. Độ dài $\lVert u \rVert = \sqrt{9 + 16} = 5$, $\lVert v \rVert = 5$, nên $\cos\theta = 24/25 = 0{,}96$.

Với $q = (-4;\ 3)$: $u \cdot q = -12 + 12 = 0$. Tích vô hướng bằng 0 nghĩa là vuông góc.

```figure
/images/fig/ds/la-dot.png | Ba vector từ gốc tọa độ. v lệch u 16,3 độ, cosine 0,96; q vuông góc với u, cosine 0.
```

**Độ tương đồng cosine** chia tích vô hướng cho hai độ dài, chỉ giữ lại hướng. Tìm kiếm theo nghĩa so các vector nhúng bằng cosine; bài [Embedding](/#/lesson/llm-04) đi tiếp ý này.

Độ dài ở trên là chuẩn L2. Chuẩn L1 cộng trị tuyệt đối: $\lVert u \rVert_1 = 3 + 4 = 7$.

## Ma trận là một phép biến đổi

Nhân ma trận $2 \times 2$ với mọi điểm của mặt phẳng là kéo giãn, xoay hoặc lật cả mặt phẳng. Lấy $A$ có hàng $(2;\ 1)$ và $(1;\ 2)$, áp lên vòng tròn đơn vị:

```figure
/images/fig/ds/la-map.png | Vòng tròn đơn vị (nét đứt) và ảnh của nó qua A (trái) và B (phải). Hai mũi tên cam là hai hướng A chỉ kéo giãn, không xoay.
```

$A$ biến $(1;\ 1)$ thành $(3;\ 3)$, tức kéo dài gấp 3, và giữ nguyên $(1;\ -1)$. Hai hướng không bị xoay ấy là **vector riêng** (eigenvector), hệ số giãn 3 và 1 là **trị riêng** (eigenvalue):

$$
A v = \lambda v
$$

**Định thức** là tỉ lệ diện tích: $\det A = 2 \cdot 2 - 1 \cdot 1 = 3$, đúng bằng $3 \times 1$. Vòng tròn diện tích $\pi$ thành elip diện tích $3\pi$.

Ma trận $B$ có hàng $(1;\ 2)$ và $(2;\ 4)$: hàng hai gấp đôi hàng một. Mọi điểm rơi vào một đường thẳng, $\det B = 4 - 4 = 0$, **hạng** (rank) bằng 1. Nhiều điểm khác nhau cho cùng một kết quả, nên không đi ngược lại được: $B$ không có nghịch đảo.

Thử tự đổi các số của ma trận:

```playground
matrix-transformation
```

## Giải hệ phương trình

Tìm $x$ sao cho $A x = y$ với $y = (5;\ 4)$: $2x_1 + x_2 = 5$ và $x_1 + 2x_2 = 4$. Từ phương trình đầu, $x_2 = 5 - 2x_1$; thế vào: $x_1 + 10 - 4x_1 = 4$, nên $x_1 = 2$, $x_2 = 1$.

`np.linalg.solve(A, y)` cho đúng nghiệm đó. Với $B$, hệ vô nghiệm hoặc vô số nghiệm, và `solve` báo lỗi `LinAlgError: Singular matrix`.

## Khi nào dùng

- Lớp tuyến tính, hồi quy tuyến tính, attention: đều là nhân ma trận. Kiểm tra shape trước: $(n, d)$ nhân $(d, m)$ ra $(n, m)$.
- So độ giống của hai vector nhúng: cosine.
- Giải hệ: `np.linalg.solve`, không tính nghịch đảo rồi nhân.
- Ma trận đối xứng, như ma trận hiệp phương sai: `np.linalg.eigh`.

## Tự kiểm tra

**1.** `X` có shape (32, 128), lớp `nn.Linear(128, 10)` có `W` shape (10, 128). $Z = X W^\top + b$ có shape gì? Gồm bao nhiêu tích vô hướng?

> [!solution] Lời giải
> $(32, 128)$ nhân $(128, 10)$ ra $(32, 10)$; $b$ có shape $(10,)$ được cộng vào từng hàng. 320 tích vô hướng, mỗi cái 128 phép nhân.

**2.** Tính cosine giữa $a = (1;\ 2)$ và $b = (2;\ 1)$, rồi giữa $a$ và $c = (-2;\ 1)$.

> [!solution] Lời giải
> $a \cdot b = 2 + 2 = 4$, $\lVert a \rVert = \lVert b \rVert = \sqrt 5$, cosine $= 4/5 = 0{,}8$. $a \cdot c = -2 + 2 = 0$: vuông góc, cosine 0.

**3.** Ma trận $C$ có hàng $(3;\ 1)$ và $(1;\ 3)$. Tính định thức, rồi thử $C$ trên $(1;\ 1)$ và $(1;\ -1)$ để tìm trị riêng.

> [!solution] Lời giải
> $\det C = 9 - 1 = 8$. $C(1;\ 1) = (4;\ 4)$, trị riêng 4. $C(1;\ -1) = (2;\ -2)$, trị riêng 2. Tích hai trị riêng $4 \cdot 2 = 8$ bằng định thức: diện tích giãn 4 lần theo một hướng và 2 lần theo hướng kia.

## Thực hành với code

Chuẩn, tích vô hướng và cosine:

```snippet
dot_and_cosine
```

```output
u = [3.0, 4.0], ||u||_1 = 7.0, ||u||_2 = 5.0
Tích vô hướng u . v = 24.0, cosine(u, v) = 0.9600
Tích vô hướng u . q = 0.0, cosine(u, q) = 0.0000
```

Lớp tuyến tính trên một lô, kiểm tra shape trước khi nhân:

```snippet
linear_layer
```

```output
Shape X: (2, 3), W: (2, 3), b: (2,) -> Z: (2, 2)
Kết quả Z = [[1.0, 6.0], [12.0, 4.0]]
```

Định thức, trị riêng và giải hệ:

```snippet
eigen_and_solve
```

```output
det(A) = 3.0000, rank(A) = 2
Trị riêng của A: [1.0, 3.0]
Nghiệm từ linalg.solve(A, y): [2.0, 1.0]
Ma trận suy biến B: rank(B) = 1, det(B) = 0.0000
```

> [!deep] Đào sâu: vì sao không tính nghịch đảo
> `np.linalg.solve` phân rã $A$ một lần (thủ tục `gesv` của LAPACK) rồi giải. Tính $A^{-1}$ rồi nhân với $y$ tốn nhiều phép tính hơn, và với ma trận gần suy biến thường cho sai số làm tròn lớn hơn.
>
> Khi cần giải với nhiều vế phải $y$ khác nhau, truyền chúng thành các cột của một ma trận vào `solve` một lần.

> [!deep] Đào sâu: eigh cho ma trận đối xứng
> Ma trận đối xứng ($A = A^\top$) luôn có trị riêng thực và các vector riêng vuông góc với nhau. `np.linalg.eigh` dùng tính chất đó, trả trị riêng theo thứ tự tăng dần, nên ví dụ in [1.0, 3.0].
>
> Ma trận hiệp phương sai luôn đối xứng. Vector riêng của nó là các hướng dữ liệu trải rộng nhất, nền của bài [Giảm chiều dữ liệu: PCA, UMAP và t-SNE](/#/lesson/ml-24).

> [!sources]
> - Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/), 2020, chương 2 (đại số tuyến tính), 3 (tích vô hướng, góc) và 4 (định thức, trị riêng).
> - Zhang, Lipton, Li, Smola, [Dive into Deep Learning](https://d2l.ai/), mục Linear Algebra trong chương Preliminaries.
> - NumPy, [numpy.linalg.solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) và [numpy.linalg.eigh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html), bản 2.4.
