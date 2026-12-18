---
id: xla-03
title: Lược đồ xám và cân bằng lược đồ xám
format: lecture
---

Một tấm ảnh chụp trong phòng thiếu sáng thường trông xỉn: mọi thứ chìm trong vài sắc xám tối, chi tiết lẫn vào nhau. Ta muốn làm nó sáng và rõ hơn, nhưng sáng thêm bao nhiêu, và kéo những mức xám nào ra xa nhau? Muốn trả lời, trước hết phải biết ảnh đang dùng những mức xám nào, mỗi mức nhiều hay ít. Bảng đếm đó là **lược đồ xám** (*histogram*).

Bài này đi qua hai việc. Thứ nhất, đọc lược đồ xám để biết ảnh tối, sáng hay thiếu tương phản. Thứ hai, dùng chính lược đồ đó để tự động trải đều các mức xám, gọi là **cân bằng lược đồ xám** (*histogram equalization*). Nội dung bám theo mục 3.4 của giáo trình, tr.74-79.

## Đếm điểm ảnh theo từng mức xám

Ảnh 3 bit có $L = 8$ mức xám, từ 0 (đen) đến 7 (trắng). Xét ảnh 4 × 4 sau:

$$
\begin{bmatrix}
2 & 3 & 3 & 2\\
3 & 4 & 4 & 3\\
3 & 4 & 5 & 3\\
2 & 4 & 5 & 2
\end{bmatrix}
$$

Đếm xem mỗi mức xám xuất hiện bao nhiêu lần. Gọi $n_k$ là số điểm ảnh có mức xám $r_k$, và $n = 16$ là tổng số điểm ảnh:

| Mức xám $r_k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Số điểm $n_k$ | 0 | 0 | 4 | 6 | 4 | 2 | 0 | 0 |
| Tỉ lệ $n_k / n$ | 0 | 0 | 0,25 | 0,375 | 0,25 | 0,125 | 0 | 0 |

Hàng thứ hai là lược đồ xám $h(r_k) = n_k$. Hàng thứ ba là lược đồ đã chuẩn hóa $p(r_k) = n_k / n$, cho biết xác suất một điểm ảnh chọn ngẫu nhiên có mức xám $r_k$. Các giá trị $p(r_k)$ luôn cộng lại bằng 1. Giáo trình định nghĩa cả hai ở tr.74.

Nhìn bảng, ta thấy ngay ảnh này chỉ dùng bốn mức ở giữa, từ 2 đến 5. Không có điểm nào thật tối hay thật sáng. Đó là dấu hiệu của ảnh **tương phản thấp**: trông bạc màu, như phủ một lớp xám.

## Đọc lược đồ xám của ảnh thật

Giáo trình mô tả bốn kiểu lược đồ thường gặp (tr.74-76, Hình 3.15). Ảnh tối có các cột dồn về bên trái. Ảnh sáng dồn về bên phải. Ảnh tương phản thấp có lược đồ hẹp, nằm gọn ở khoảng giữa. Ảnh tương phản cao trải rộng khắp thang xám, các cột tương đối đều nhau.

Hình dưới cho bạn đổi giữa các phiên bản của cùng một ảnh. Để ý: nội dung ảnh không đổi, chỉ có hình dạng lược đồ thay đổi.

```sim
histogram-eq explore
```

Lược đồ chỉ đếm, không nhớ điểm nào nằm ở đâu. Hai ảnh hoàn toàn khác nhau vẫn có thể có cùng một lược đồ, chẳng hạn khi xáo trộn vị trí mọi điểm ảnh. Vì vậy lược đồ cho biết về độ sáng và độ tương phản, không cho biết về hình dạng vật thể.

## Ý tưởng của cân bằng lược đồ xám

Ảnh tương phản thấp ở trên dồn hết vào bốn mức 2, 3, 4, 5, trong khi thang có tới tám mức. Ta muốn tìm một phép đổi mức xám $s = T(r)$ để các mức đang dùng được kéo ra xa nhau, phủ kín thang xám hơn.

Phép đổi đó phải thỏa hai điều kiện (tr.76). Một là $T$ tăng dần: điểm nào tối hơn trước thì vẫn tối hơn sau, không có chỗ sáng tối bị đảo ngược. Hai là kết quả vẫn nằm trong thang xám hợp lệ.

Câu hỏi then chốt: nên đặt mỗi mức xám cũ vào đâu trên thang mới? Một cách trả lời rất tự nhiên là theo thứ hạng. Với mỗi mức $r_k$, hỏi: **bao nhiêu phần trăm điểm ảnh tối hơn hoặc bằng nó?** Nếu 25% điểm ảnh có mức xám từ 2 trở xuống, thì mức 2 nên được đặt ở vị trí 25% của thang mới. Nếu 62,5% điểm ảnh từ 3 trở xuống, mức 3 đặt ở 62,5% của thang. Làm vậy thì mỗi đoạn trên thang mới chứa số điểm ảnh tương xứng với độ dài của nó, tức là phân bố đều.

Tỉ lệ "tối hơn hoặc bằng" chính là tổng tích lũy của lược đồ chuẩn hóa. Giáo trình viết nó là công thức (3.28), tr.78:

$$
T(r_k) = \sum_{j=0}^{k} p(r_j) = \sum_{j=0}^{k} \frac{n_j}{n}, \qquad k = 0, 1, \dots, L-1
$$

$T(r_k)$ nằm trong khoảng từ 0 đến 1. Để đổi thành mức xám, ta nhân với $L - 1$ rồi làm tròn:

$$
s_k = \operatorname{round}\big((L-1)\, T(r_k)\big)
$$

Chỗ nào nhiều điểm ảnh, $T$ tăng vọt, các mức xám liền kề bị kéo ra xa nhau. Chỗ nào ít điểm ảnh, $T$ gần như đứng yên, các mức bị dồn lại. Phép biến đổi chỉ dựa vào lược đồ của chính ảnh, không cần tham số nào khác.

> [!note] Vì sao gọi là cân bằng
> Khi coi mức xám là một biến liên tục, giáo trình chứng minh (tr.77-78) rằng phép biến đổi này cho ra một phân bố đều tuyệt đối, bất kể ảnh ban đầu thế nào. Với ảnh số, mức xám rời rạc nên kết quả chỉ gần đều. Phần dưới sẽ cho thấy vì sao.

## Tính tay từng bước

Áp dụng cho ảnh 4 × 4 ở đầu bài, $L - 1 = 7$. Chỉ cần tính cho các mức có xuất hiện trong ảnh:

| $r_k$ | $n_k$ | $p(r_k)$ | $T(r_k)$ | $7 \cdot T(r_k)$ | $s_k$ |
|---|---|---|---|---|---|
| 2 | 4 | 0,25 | 0,25 | 1,75 | 2 |
| 3 | 6 | 0,375 | 0,625 | 4,375 | 4 |
| 4 | 4 | 0,25 | 0,875 | 6,125 | 6 |
| 5 | 2 | 0,125 | 1 | 7 | 7 |

Cột $T(r_k)$ là cột $p(r_k)$ cộng dồn từ trên xuống. Thay mỗi điểm ảnh theo bảng ánh xạ 2 → 2, 3 → 4, 4 → 6, 5 → 7, ta được

$$
\begin{bmatrix}
2 & 3 & 3 & 2\\
3 & 4 & 4 & 3\\
3 & 4 & 5 & 3\\
2 & 4 & 5 & 2
\end{bmatrix}
\ \longrightarrow\ 
\begin{bmatrix}
2 & 4 & 4 & 2\\
4 & 6 & 6 & 4\\
4 & 6 & 7 & 4\\
2 & 6 & 7 & 2
\end{bmatrix}
$$

Ảnh mới dùng khoảng từ 2 đến 7 thay vì từ 2 đến 5, các mức cách nhau xa hơn, tương phản tăng lên.

Có hai điều đáng để ý. Thứ nhất, mức tối nhất vẫn là 2, không bị kéo về 0. Lý do nằm ngay trong ý tưởng: 25% điểm ảnh có mức 2, nên mức 2 được đặt ở khoảng 25% của thang. Cân bằng lược đồ không giống phép kéo giãn đơn giản đưa mức nhỏ nhất về 0 và lớn nhất về $L - 1$.

Thứ hai, lược đồ của ảnh mới là $[0, 0, 4, 0, 6, 0, 4, 2]$, vẫn còn lồi lõm, không phẳng. Sáu điểm ảnh mức 3 đều đi chung về mức 4: phép biến đổi chỉ đổi tên cả một cột, không thể chia một cột ra nhiều mức. Các cột được dời ra xa nhau nhưng giữ nguyên chiều cao. Đó cũng là câu trả lời cho bài tập 3.4 của giáo trình (tr.86).

## Nhân với L hay L − 1

> [!book] Đối chiếu giáo trình
> Thuật toán ở Hình 3.16 (tr.79) viết bước ánh xạ là $S[r] = \operatorname{round}(T[r] \cdot L)$, tức nhân với $L$. Với ví dụ trên, nhân 8 thay vì 7 cho ánh xạ 2 → 2, 3 → 5, 4 → 7, 5 → 8. Mức 8 không tồn tại trong ảnh 3 bit, vì thang chỉ đi từ 0 đến 7. Các vòng lặp "For k = 1 to L" và "For r = 0 to L" trong thuật toán cũng chạy quá chỉ số cuối $L - 1$ một bước.
>
> Bài này nhân với $L - 1$ để kết quả luôn nằm trong thang. Khi làm bài kiểm tra, hãy dùng quy ước mà giảng viên đã dạy trên lớp, và ghi rõ mình nhân với số nào.

## Cân bằng thêm một lần nữa

Nếu ảnh đã cân bằng mà cân bằng tiếp thì sao? Thử ngay với ảnh vừa được. Lược đồ mới có 4 điểm mức 2, 6 điểm mức 4, 4 điểm mức 6 và 2 điểm mức 7. Tổng tích lũy lần lượt là 0,25; 0,625; 0,875; 1. Nhân 7 được 1,75; 4,375; 6,125; 7, làm tròn thành 2, 4, 6, 7. Ánh xạ mới giữ nguyên mọi mức: ảnh không đổi.

Đây không phải trùng hợp. Sau lần cân bằng đầu, các điểm đang ở mức $s_k$ chính là những điểm trước đó ở mức $r_k$, nên tỉ lệ điểm ảnh tối hơn hoặc bằng $s_k$ vẫn là $T(r_k)$. Nhân với $L - 1$ và làm tròn lại cho ra đúng $s_k$. Nếu có vài mức cũ bị gộp chung vào một mức mới, lập luận vẫn đúng với mức cũ lớn nhất trong nhóm.

> [!book] Đối chiếu giáo trình
> Bài tập 3.5 (tr.86) yêu cầu chứng minh rằng cân bằng lần thứ hai cho kết quả *không* giống hệt lần thứ nhất. Phép tính và lập luận ở trên cho thấy, với cùng một quy tắc làm tròn, hai lần cho kết quả trùng nhau. Có thể đề muốn hỏi theo một quy ước khác mà giáo trình chưa ghi rõ. Hãy hỏi lại giảng viên ý của đề trước khi làm bài này.

## Thử trên ảnh thật

Chọn một phiên bản ảnh rồi so sánh hai cột trước và sau khi cân bằng. Biểu đồ dẹt bên dưới mỗi lược đồ là $T(r)$, tổng tích lũy; nét đứt là đường chéo, ứng với một lược đồ phẳng tuyệt đối. Sau khi cân bằng, $T(r)$ bám sát đường chéo: dấu hiệu của phân bố gần đều.

```sim
histogram-eq
```

Thử với ảnh tối và ảnh tương phản thấp: chi tiết hiện ra rõ hẳn. Nhưng với ảnh gốc vốn đã đủ tương phản, kết quả gắt hơn: bầu trời vốn gần như đều màu và thảm cỏ đều lộ hạt rõ hơn. Cân bằng lược đồ kéo giãn mọi chênh lệch nhỏ, kể cả nhiễu. Nó là công cụ tự động tốt, không phải lúc nào cũng cho ảnh đẹp hơn.

## Tự làm trên giấy

Đáp án dưới đây được kiểm tra bằng NumPy, dùng quy ước nhân với $L - 1$ và làm tròn nửa lên. Đây không phải đáp án chính thức của giáo trình.

**Bài 1.** Ảnh 3 bit bị chụp tối:

$$
\begin{bmatrix}
0 & 1 & 1 & 0\\
1 & 2 & 2 & 1\\
1 & 2 & 3 & 1\\
0 & 1 & 1 & 4
\end{bmatrix}
$$

Lập lược đồ xám, tính bảng ánh xạ cân bằng và viết ảnh kết quả.

> [!solution] Lời giải
> Đếm: mức 0 có 3 điểm, mức 1 có 8 điểm, mức 2 có 3 điểm, mức 3 và mức 4 mỗi mức 1 điểm. Tổng 16.
>
> | $r_k$ | $n_k$ | $T(r_k)$ | $7 \cdot T(r_k)$ | $s_k$ |
> |---|---|---|---|---|
> | 0 | 3 | 3/16 | 1,3125 | 1 |
> | 1 | 8 | 11/16 | 4,8125 | 5 |
> | 2 | 3 | 14/16 | 6,125 | 6 |
> | 3 | 1 | 15/16 | 6,5625 | 7 |
> | 4 | 1 | 16/16 | 7 | 7 |
>
> Ảnh kết quả:
>
> $$
> \begin{bmatrix}
> 1 & 5 & 5 & 1\\
> 5 & 6 & 6 & 5\\
> 5 & 6 & 7 & 5\\
> 1 & 5 & 5 & 7
> \end{bmatrix}
> $$
>
> Ảnh sáng lên rõ rệt vì mức 1 chiếm một nửa số điểm, nên được đẩy lên gần giữa thang. Hai mức 3 và 4 bị gộp chung thành 7: ảnh mất một mức xám. Cân bằng có thể làm mất phân biệt giữa các mức hiếm.

**Bài 2.** Áp dụng cân bằng thêm một lần cho ảnh kết quả của bài 1. Ảnh có thay đổi không?

> [!solution] Lời giải
> Lược đồ mới: mức 1 có 3 điểm, mức 5 có 8, mức 6 có 3, mức 7 có 2. Tổng tích lũy 3/16, 11/16, 14/16, 16/16, nhân 7 được 1,3125; 4,8125; 6,125; 7, làm tròn thành 1, 5, 6, 7. Ánh xạ giữ nguyên mọi mức, ảnh không đổi.

**Bài 3.** Một ảnh 3 bit mà mọi điểm đều có mức xám 3. Cân bằng lược đồ sẽ biến nó thành gì? Kết quả đó có hợp lý không?

> [!solution] Lời giải
> Lược đồ chỉ có một cột ở mức 3, nên $T(3) = 1$ và mọi điểm thành $\operatorname{round}(7 \cdot 1) = 7$. Ảnh xám đều biến thành ảnh trắng toàn bộ. Về mặt công thức thì đúng, nhưng về thị giác thì vô nghĩa: ảnh không có chi tiết nào để kéo giãn. Ví dụ này nhắc rằng cân bằng lược đồ nên dùng khi ảnh thật sự có nhiều mức xám bị dồn cục.

**Bài 4.** Giải thích bằng lời, không cần công thức, vì sao sau khi cân bằng, lược đồ xám của ảnh thường không phẳng (BT 3.4, tr.86).

> [!solution] Lời giải
> Phép cân bằng đổi mức xám theo từng mức, không theo từng điểm. Mọi điểm ảnh cùng một mức xám đi chung tới cùng một mức mới, nên mỗi cột của lược đồ chỉ được dời chỗ, không bị chia nhỏ. Thêm nữa, phép làm tròn có thể gộp vài cột thành một. Vì vậy chiều cao các cột giữ nguyên hoặc cộng dồn, không thể san bằng. Chỉ khi mức xám là liên tục thì kết quả mới đều tuyệt đối.

## Điều cần mang theo

- Lược đồ xám đếm số điểm ảnh ở mỗi mức xám. Nó cho biết ảnh tối, sáng hay thiếu tương phản, nhưng không cho biết vị trí.
- Cân bằng lược đồ đặt mỗi mức xám vào vị trí bằng tỉ lệ điểm ảnh tối hơn hoặc bằng nó: $s_k = \operatorname{round}((L-1)\,T(r_k))$.
- Kết quả trải rộng hơn nhưng không phẳng tuyệt đối, và cân bằng lần hai không đổi gì thêm.
- Giáo trình nhân với $L$ ở Hình 3.16. Nhân với $L - 1$ thì luôn nằm trong thang. Ghi rõ quy ước khi làm bài.

Cân bằng lược đồ đổi từng mức xám mà không quan tâm điểm ảnh nằm ở đâu. Bài [Cửa sổ trượt](#/lesson/xla-04) thì ngược lại: giá trị mới của mỗi điểm phụ thuộc vào các điểm quanh nó.
