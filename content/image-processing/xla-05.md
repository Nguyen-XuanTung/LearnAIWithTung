---
id: xla-05
title: "Hình thái học: xói mòn, giãn nở, mở và đóng"
format: lecture
---

Sau khi tách ngưỡng, ta có một ảnh đen trắng. Ảnh đó hiếm khi sạch: vật thì lỗ chỗ những lỗ nhỏ, nền thì lấm tấm bụi trắng, hai vật sát nhau dính vào nhau bởi một cầu nối mảnh. Lọc trung bình không giúp được, vì nó biến ảnh đen trắng thành ảnh xám. Ta cần những phép toán làm việc thẳng trên **hình dạng**.

Hình thái học (*mathematical morphology*) làm việc đó bằng một khuôn nhỏ gọi là **cấu tử** (*structuring element*, viết tắt SE). Đặt khuôn lên từng vị trí trong ảnh rồi hỏi một trong hai câu:

- Khuôn có **nằm gọn** trong vật không? Câu hỏi này cho ra phép **xói mòn**.
- Khuôn có **chạm** vào vật không? Câu hỏi này cho ra phép **giãn nở**.

Ghép hai phép đó theo hai thứ tự khác nhau ta được phép **mở** và phép **đóng**, hai công cụ dọn ảnh nhị phân dùng nhiều nhất trong thực tế.

## Ảnh là một tập hợp điểm

Giáo trình mô tả ảnh nhị phân như một tập hợp (tr.68): $A$ là tập tọa độ các điểm có giá trị 1. Cấu tử $B$ cũng là một tập tọa độ, tính so với tâm của nó. Hai phép toán phụ cần biết:

- **Đối xứng** (3.14): $\hat{B} = \{-b \mid b \in B\}$, tức xoay $B$ 180 độ quanh tâm.
- **Tịnh tiến** (3.15): $(B)_z = \{b + z \mid b \in B\}$, tức dời $B$ sao cho tâm của nó nằm ở điểm $z$.

Các cấu tử hay gặp như hình vuông 3 × 3 hay chữ thập đều đối xứng qua tâm, nên $\hat{B} = B$. Trong cả bài này ta dùng cấu tử đối xứng, nên có thể quên $\hat{B}$ đi.

Ví dụ chạy suốt bài là ảnh $A$ 7 × 7 dưới đây: một khối vuông 4 × 4, một chỗ lồi một điểm ở bên phải hàng 3, và một chấm lẻ loi ở hàng 5. Hàng và cột đếm từ 0.

```output
  0 0 0 0 0 0 0
  0 1 1 1 1 0 0
  0 1 1 1 1 0 0
  0 1 1 1 1 1 0
  0 1 1 1 1 0 0
  0 0 0 0 0 0 1
  0 0 0 0 0 0 0
```

## Xói mòn

$$
A \ominus B = \{ z \mid (B)_z \subseteq A \}
$$

Đọc công thức (3.16, tr.68): điểm $z$ được giữ lại nếu khi đặt tâm của $B$ lên $z$, mọi ô của $B$ đều rơi vào điểm 1 của $A$. Chỉ cần một ô của khuôn rơi ra ngoài vật là $z$ bị loại.

**Tính tay** với $B$ là hình vuông 3 × 3:

- Điểm $(2, 2)$: chín ô từ hàng 1 đến 3, cột 1 đến 3 đều là 1. Giữ.
- Điểm $(1, 1)$: ô $(0, 0)$ là 0. Loại.
- Điểm $(3, 4)$: ô $(2, 5)$ là 0. Loại, dù chính nó và chỗ lồi bên phải đều là 1.

Làm hết các điểm, chỉ còn lại lõi 2 × 2:

```output
Xói mòn A:
  0 0 0 0 0 0 0
  0 0 0 0 0 0 0
  0 0 1 1 0 0 0
  0 0 1 1 0 0 0
  0 0 0 0 0 0 0
  0 0 0 0 0 0 0
  0 0 0 0 0 0 0
```

Khối 4 × 4 bị gọt mất một lớp ở mọi phía. Chỗ lồi và chấm lẻ biến mất hoàn toàn vì chúng nhỏ hơn khuôn. Đó là tác dụng của xói mòn: **vật co lại, chi tiết nhỏ hơn cấu tử bị xóa** (tr.70).

## Giãn nở

$$
A \oplus B = \{ z \mid (\hat{B})_z \cap A \ne \emptyset \}
$$

Công thức (3.17, tr.70): điểm $z$ thuộc kết quả nếu khuôn đặt tại $z$ chạm vào ít nhất một điểm của vật. Với $B$ vuông 3 × 3, điều đó có nghĩa là trong chín ô quanh $z$ có ít nhất một ô bằng 1.

```output
Giãn nở A:
  1 1 1 1 1 1 0
  1 1 1 1 1 1 0
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  0 0 0 0 0 1 1
```

Vật phình ra một lớp ở mọi phía, chấm lẻ thành một mảng và dính luôn vào khối chính. Giãn nở **làm vật to ra, lấp lỗ và khe nhỏ, nhưng cũng làm các vật gần nhau dính lại**.

Với ảnh xám, hai phép này có một cách nhìn rất gọn. Dùng cấu tử phẳng 3 × 3, xói mòn thay mỗi điểm bằng **giá trị nhỏ nhất** trong cửa sổ, giãn nở thay bằng **giá trị lớn nhất**. Đó chính là lọc cực tiểu và lọc cực đại trong bài Lọc nhiễu và khôi phục ảnh. Bài tập cuối bài làm theo cách này.

## Mở: xói mòn rồi giãn nở

$$
A \circ B = (A \ominus B) \oplus B
$$

Xói mòn xóa những gì nhỏ hơn khuôn nhưng làm vật co lại. Giãn nở ngay sau đó trả lại kích thước cho những gì còn sống sót. Chi tiết đã bị xóa thì không quay lại được, vì không còn gì để giãn ra. Kết quả trên $A$:

```output
Mở A:
  0 0 0 0 0 0 0
  0 1 1 1 1 0 0
  0 1 1 1 1 0 0
  0 1 1 1 1 0 0
  0 1 1 1 1 0 0
  0 0 0 0 0 0 0
  0 0 0 0 0 0 0
```

Khối 4 × 4 trở về nguyên vẹn, chỗ lồi và chấm lẻ biến mất. Số điểm 1 đi từ 18, xuống 4 sau xói mòn, rồi lên 16 sau giãn nở.

Giáo trình cho một hình ảnh dễ nhớ (tr.72, Hình 3.11): lăn khuôn **bên trong** đường bao của vật. Phép mở giữ lại mọi chỗ mà khuôn lăn tới được. Góc nhọn, chỗ lồi hẹp, eo mỏng là những chỗ khuôn không lọt vào, nên bị gọt đi. Viết thành công thức (3.20): phép mở là hợp của mọi bản tịnh tiến của $B$ nằm gọn trong $A$.

Hình dạng khuôn quyết định kết quả. Mở $A$ bằng chữ thập $B_1$ (công thức 4.16, tr.110) cho ra một hình bát giác, giữ cả chỗ lồi:

```output
Mở A với cấu tử chữ thập B1:
  0 0 0 0 0 0 0
  0 0 1 1 0 0 0
  0 1 1 1 1 0 0
  0 1 1 1 1 1 0
  0 0 1 1 1 0 0
  0 0 0 0 0 0 0
  0 0 0 0 0 0 0
```

Chữ thập không lọt được vào bốn góc của khối vuông nên các góc bị gọt. Ngược lại, chữ thập đặt tâm ở $(3, 4)$ có cánh phải chạm đúng chỗ lồi $(3, 5)$, nên chỗ lồi được giữ.

## Đóng: giãn nở rồi xói mòn

$$
A \bullet B = (A \oplus B) \ominus B
$$

Đổi thứ tự là được phép ngược lại: giãn nở lấp các lỗ và khe nhỏ hơn khuôn, xói mòn sau đó đưa đường bao về chỗ cũ. Lỗ đã bị lấp thì không mở ra lại. Hình dung: lăn khuôn **bên ngoài** đường bao (tr.73, Hình 3.13). Lấy ảnh $C$ có một lỗ ở giữa và một khe ở cạnh dưới:

$$
C = \begin{bmatrix}
0&0&0&0&0&0&0\\
0&1&1&1&1&1&0\\
0&1&1&1&1&1&0\\
0&1&1&0&1&1&0\\
0&1&1&1&1&1&0\\
0&1&0&1&1&1&0\\
0&0&0&0&0&0&0
\end{bmatrix}
$$

Đóng với hình vuông 3 × 3 lấp cả lỗ lẫn khe, được khối 5 × 5 liền. Đóng với chữ thập thì lấp được lỗ giữa nhưng khe ở cạnh dưới vẫn còn:

```output
Đóng C với cấu tử chữ thập B1:
  0 0 0 0 0 0 0
  0 1 1 1 1 1 0
  0 1 1 1 1 1 0
  0 1 1 1 1 1 0
  0 1 1 1 1 1 0
  0 1 0 1 1 1 0
  0 0 0 0 0 0 0
```

Lý do: sau khi giãn nở, điểm $(6, 2)$ ngay dưới khe vẫn là 0 vì cả bốn hàng xóm chữ thập của nó đều là 0. Bước xói mòn đặt chữ thập lên khe, cánh dưới rơi vào $(6, 2)$, nên khe bị loại trở lại.

> [!book] Đối chiếu giáo trình
> Ở tr.72, câu mô tả phép đóng viết "Openning của $A$ với cấu tử $B$ đơn giản là mở rộng $A$ với $B$, sau đó lấy xói mòn", nhưng theo công thức (3.19) ngay trước đó thì đây là phép **đóng** (closing). Ở tr.73, câu "$w$ là phần tử của $A \bullet B$ khi và chỉ khi $(B)_z \cap A = \emptyset$" có lẽ in thiếu dấu gạch: theo cách lăn khuôn bên ngoài thì điều kiện là $(B)_z \cap A \ne \emptyset$ với mọi bản tịnh tiến chứa $w$. Công thức (3.20) viết $(B)_z \in A$, nên đọc là $(B)_z \subseteq A$. Nếu thấy khác với bài giảng, hãy hỏi lại giảng viên.

## Ba tính chất nên nhớ

Giáo trình liệt kê các tính chất ở tr.73-74. Kiểm tra trên hai ví dụ trên:

```output
Mở hai lần = mở một lần: True
Đóng hai lần = đóng một lần: True
Mở nằm trong A: True; C nằm trong đóng: True
```

1. Mở chỉ xóa, không bao giờ thêm: $A \circ B \subseteq A$. Đóng chỉ thêm, không bao giờ xóa: $A \subseteq A \bullet B$.
2. Mở hoặc đóng nhiều lần cũng như làm một lần. Sau lần đầu, mọi thứ còn lại đều đã "vừa khuôn".
3. Đóng và mở là đối ngẫu (3.21): đóng vật cũng chính là mở nền rồi đảo lại.

Tính chất 2 rất có ích trong thực tế: muốn xóa nhiều hơn thì phải dùng **khuôn to hơn**, chứ lặp lại phép mở không có tác dụng.

## Dọn một ảnh thật

Giáo trình dùng phép đóng để **làm đầy lỗ** trong các đối tượng sau khi tách ngưỡng (4.1.4, tr.110), và dùng mở rồi đóng để **làm mượt biên** và bỏ nhiễu (4.1.5, tr.111-112). Mô phỏng dưới đây làm đúng việc đó trên ảnh đồng xu tách ngưỡng ở $T = 106$:

- Ngay sau tách ngưỡng có 103 vùng trắng và 310 lỗ: đồng xu bị đục lỗ ở những chỗ hoa văn tối, còn nền có nhiều đốm sáng lẻ.
- Đóng bằng hình vuông 3 × 3 lấp gần hết lỗ (còn 1) nhưng vẫn còn 43 vùng trắng vì bụi chưa được dọn.
- Mở bằng hình vuông 3 × 3 dọn được bụi (còn 30 vùng) nhưng vẫn còn 133 lỗ, vì phép mở chỉ xóa điểm trắng chứ không lấp điểm đen.
- Mở rồi đóng: còn 25 vùng và 9 lỗ. Nhìn ảnh kết quả, đó là 24 đồng xu cộng với dải nền sáng ở mép trên ảnh.

Chuyển sang "Lưới tự vẽ" để tự tay vẽ một hình rồi xem từng phép làm gì với nó. Ô có viền cam là điểm bị xóa, ô có chấm xanh là điểm được thêm.

```sim
morph-grid mode=coins op=open-close
```

> [!book] Đối chiếu giáo trình
> Ở tr.110, hai cấu tử $B_2$ (4.17) và $B_3$ (4.18) được in giống hệt nhau, đều là hình thoi 5 × 5. Theo đoạn văn ở tr.111 thì $B_3$ phải lớn hơn $B_2$ (cấu tử càng lớn càng lấp được lỗ to), nên có thể $B_3$ bị in nhầm. Bài này chỉ dùng $B_1$ và $B_2$; nếu cần $B_3$ cho bài tập, hãy hỏi giảng viên kích thước đúng.

## Tự làm trên giấy

Các đáp án được kiểm tra bằng scipy.ndimage trong file ví dụ của bài.

**Bài 1** (bài tập 3.3, tr.85). Xói mòn và giãn nở ảnh xám $I$ của bài tập 3.2 bằng cửa sổ 3 × 3 tâm ở giữa:

$$
I = \begin{bmatrix}
1 & 2 & 1 & 2 & 1 & 1\\
1 & 3 & 3 & 2 & 3 & 1\\
1 & 5 & 6 & 5 & 5 & 1\\
2 & 5 & 7 & 7 & 4 & 2\\
1 & 3 & 3 & 2 & 3 & 1\\
1 & 2 & 1 & 1 & 1 & 2
\end{bmatrix}
$$

Đề không nói cách xử lý biên; dùng cách sao chép điểm gần nhất như giáo trình khuyên ở tr.62.

> [!solution] Lời giải
> Với ảnh xám và cửa sổ phẳng, xói mòn lấy giá trị nhỏ nhất trong cửa sổ, giãn nở lấy giá trị lớn nhất. Ví dụ tại hàng 3, cột 3 (đếm từ 1), cửa sổ là $\{3, 3, 2, 5, 6, 5, 5, 7, 7\}$: nhỏ nhất 2, lớn nhất 7.
>
> Xói mòn:
> $$\begin{bmatrix} 1&1&1&1&1&1\\ 1&1&1&1&1&1\\ 1&1&2&2&1&1\\ 1&1&2&2&1&1\\ 1&1&1&1&1&1\\ 1&1&1&1&1&1 \end{bmatrix}$$
>
> Giãn nở:
> $$\begin{bmatrix} 3&3&3&3&3&3\\ 5&6&6&6&5&5\\ 5&7&7&7&7&5\\ 5&7&7&7&7&5\\ 5&7&7&7&7&4\\ 3&3&3&3&3&3 \end{bmatrix}$$
>
> Vùng sáng ở giữa ảnh co lại còn bốn điểm sau xói mòn và lan ra gần hết ảnh sau giãn nở. Nếu dùng cách chèn 0 ở biên thì cả viền ngoài của ảnh xói mòn thành 0, còn ảnh giãn nở không đổi vì 0 không bao giờ là giá trị lớn nhất.

**Bài 2.** Ảnh $A$ ở đầu bài. Nếu thay hình vuông 3 × 3 bằng hình vuông 5 × 5 thì phép mở cho kết quả gì?

> [!solution] Lời giải
> Khuôn 5 × 5 không nằm gọn trong khối 4 × 4 ở bất kỳ vị trí nào, nên xói mòn cho ảnh toàn 0, và giãn nở một ảnh toàn 0 vẫn là 0. Phép mở xóa sạch cả khối. Muốn giữ một vật khi mở, khuôn phải nhỏ hơn vật đó.

**Bài 3.** Một ảnh văn bản tách ngưỡng có chữ trắng trên nền đen, nhiều nét chữ bị đứt một điểm ảnh. Nên dùng mở hay đóng, với cấu tử nào?

> [!solution] Lời giải
> Dùng phép đóng với cấu tử nhỏ, ví dụ vuông 3 × 3 hoặc chữ thập. Giãn nở nối liền các chỗ đứt rộng một điểm, xói mòn sau đó trả nét chữ về độ dày cũ. Cấu tử quá to sẽ làm các chữ cạnh nhau dính vào nhau.
