---
id: xla-46
title: Mã số học
format: lecture
---

Bài [Mã Huffman](/#/lesson/xla-45) dừng ở một điểm yếu: mỗi ký hiệu tốn một số nguyên bit, nên ký hiệu có $P = 0{,}9$ chỉ mang 0,152 bit thông tin vẫn tốn trọn 1 bit. Mã số học (*arithmetic coding*, tr.212) bỏ hẳn ý tưởng mỗi ký hiệu một từ mã. Nó mã **cả chuỗi** thành một khoảng con nhỏ của $[0, 1)$, rồi gửi đi một số nằm trong khoảng đó.

## Thu hẹp khoảng

1. Bắt đầu với khoảng $[0, 1)$, chia thành các đoạn có độ dài bằng xác suất của từng ký hiệu.
2. Đọc một ký hiệu, thu khoảng về đúng đoạn của ký hiệu đó.
3. Chia khoảng mới theo cùng tỉ lệ, đọc ký hiệu tiếp theo, lặp lại (tr.212-213).

**Tính tay.** Mã chuỗi $cab$ với $P(a) = 0{,}5$, $P(b) = 0{,}3$, $P(c) = 0{,}2$. Ban đầu $a$ chiếm $[0;\ 0{,}5)$, $b$ chiếm $[0{,}5;\ 0{,}8)$, $c$ chiếm $[0{,}8;\ 1)$.

- Đọc $c$: khoảng thành $[0{,}8;\ 1)$, rộng 0,2.
- Đọc $a$: lấy nửa đầu của khoảng đó, $[0{,}8;\ 0{,}9)$.
- Đọc $b$: đoạn của $b$ bắt đầu sau 50% và kết thúc ở 80% khoảng hiện tại, tức $[0{,}8 + 0{,}5 \cdot 0{,}1;\ 0{,}8 + 0{,}8 \cdot 0{,}1)$, là $[0{,}85;\ 0{,}88)$.

```output
sau 'c': [0.8000, 1.0000)  rộng 0.2000
sau 'a': [0.8000, 0.9000)  rộng 0.1000
sau 'b': [0.8500, 0.8800)  rộng 0.0300
lượng thông tin: 5.059 bit
```

```figure
/images/xla/fig/c7-ar-cab.png | Ba lần thu hẹp khoảng khi mã chuỗi cab
caption: Đoạn tô cam ở mỗi hàng được kéo giãn thành cả hàng dưới. Số dưới mỗi vạch là giá trị thật trên trục từ 0 đến 1.
```

Độ rộng khoảng cuối bằng tích các xác suất: $0{,}2 \cdot 0{,}5 \cdot 0{,}3 = 0{,}03$. Lấy $-\log_2 0{,}03 \approx 5{,}059$ bit, đúng bằng tổng lượng thông tin (7.5) của ba ký hiệu. Không ký hiệu nào phải tròn một số nguyên bit.

```snippet
encode
```

## Gửi đi một số

Bất kỳ số nào trong $[0{,}85;\ 0{,}88)$ cũng đại diện cho chuỗi $cab$, chính xác hơn là cho mọi chuỗi bắt đầu bằng $cab$ (tr.213). Ta chọn số có ít chữ số nhị phân nhất mà an toàn:

```output
mã: 110111 (6 bit)
mọi số bắt đầu bằng 0.110111:
  từ 0.859375 tới 0.875
```

Mọi số có phần nhị phân bắt đầu bằng $0{,}110111$ đều nằm trong $[0{,}859375;\ 0{,}875)$, mà đoạn này nằm trọn trong $[0{,}85;\ 0{,}88)$. Vì vậy bộ giải mã đọc thêm bit nào phía sau cũng không ra khỏi khoảng. Số bit cần dùng luôn nằm giữa lượng thông tin và lượng thông tin cộng 2: ở đây 6 bit cho 5,059 bit thông tin.

```snippet
bits
```

## Giải mã

Giải mã làm ngược lại (tr.213): chia $[0, 1)$ như lúc mã, số nhận được nằm trong đoạn của ký hiệu nào thì ký hiệu đầu là ký hiệu đó; thu khoảng về đoạn đó, chia tiếp, lặp lại.

```output
nhận số 0.859375
  nằm trong [0.8000, 1.0000) -> 'c'
  nằm trong [0.8000, 0.9000) -> 'a'
  nằm trong [0.8500, 0.8800) -> 'b'
```

```snippet
decode
```

Bộ giải mã không tự biết khi nào dừng: số 0,859375 cũng nằm trong khoảng của $caba$, $cabaa$, và cứ thế. Giáo trình nêu hai cách (tr.214): bộ mã gửi kèm **độ dài chuỗi**, hoặc thêm một **ký hiệu kết thúc** đặc biệt, chẳng hạn EOS (*end of sequence*).

> [!book] Đối chiếu giáo trình
> Hình 7.3 ở tr.213 mã chuỗi $bca$ với $P(a) = 0{,}6$, $P(b) = 0{,}3$, $P(c) = 0{,}1$ và được khoảng cuối $[0{,}87;\ 0{,}888)$, rồi giải số 0,875 ra lại $bca$. File ví dụ của bài cho đúng các số đó:
>
> ```output
> sau 'b': [0.6, 0.9)
> sau 'c': [0.87, 0.9)
> sau 'a': [0.87, 0.888)
> 0.875 giải ra: bca
> ```

```snippet
book
```

## Khi nguồn rất lệch

Điểm mạnh của mã số học lộ rõ khi một ký hiệu áp đảo. Nguồn hai ký hiệu $x$ và $y$ với $P(x) = 0{,}9$:

```output
chuỗi 20 ký hiệu, 19 x và 1 y
  lượng thông tin 6.21 bit
  mã số học 7 bit, Huffman 20 bit
```

Huffman với hai ký hiệu thì mỗi ký hiệu đúng 1 bit, 20 ký hiệu là 20 bit. Mã số học ghi cả chuỗi bằng 7 bit, sát lượng thông tin 6,21 bit. Chuỗi càng dài, phần thêm tối đa 2 bit càng không đáng kể, và số bit trung bình mỗi ký hiệu tiến sát entropy.

```snippet
skew
```

## Cài đặt thật

Mã trên dùng phân số chính xác, nhưng khoảng hẹp đi theo cấp số nhân: sau vài trăm ký hiệu, độ rộng nhỏ hơn mọi số thực máy tính biểu diễn được. Giáo trình nêu hai kỹ thuật (tr.214):

- **Thay đổi tỉ lệ** (*rescale*): khi khoảng nhỏ hơn một ngưỡng, phóng to nó lên; bộ mã và bộ giải mã làm đúng cùng một việc nên vẫn khớp nhau.
- **Nguyên hóa**: thay khoảng thực $[0, 1]$ bằng một khoảng nguyên $[0, S]$ với $S$ khá lớn, để chỉ dùng phép tính số nguyên, đủ nhanh cho các ứng dụng thời gian thực.

## Thử mã một chuỗi

Gõ một chuỗi có một ký tự áp đảo, như `aaaaaaab`, rồi so hai con số Huffman và mã số học ở dòng tổng kết của hình.

```sim
huffman text=aaaaaaab
```

## Tự kiểm tra

**Câu 1.** $P(a) = 0{,}7$, $P(b) = 0{,}3$, $a$ đứng trước $b$ trên trục. Mã chuỗi $ba$: ghi khoảng sau từng ký hiệu.

> [!hint] Gợi ý
> Ban đầu $a$ chiếm $[0;\ 0{,}7)$ và $b$ chiếm $[0{,}7;\ 1)$. Sau khi đọc $b$, đoạn của $a$ là 70% đầu của khoảng mới.

> [!solution] Lời giải
> Đọc $b$: $[0{,}7;\ 1)$, rộng 0,3. Đọc $a$: $[0{,}7;\ 0{,}7 + 0{,}7 \cdot 0{,}3) = [0{,}7;\ 0{,}91)$.
>
> ```output
> câu 1: [0.7, 1), [0.7, 0.91)
> ```

**Câu 2.** Cùng xác suất như câu 1. Giải số 0,75 ra ba ký hiệu.

> [!hint] Gợi ý
> 0,75 nằm trong đoạn nào của $[0, 1)$? Thu khoảng về đoạn đó, chia theo 70% và 30%, hỏi lại.

> [!solution] Lời giải
> 0,75 thuộc $[0{,}7;\ 1)$ nên ký hiệu đầu là $b$. Trong khoảng đó, đoạn của $a$ là $[0{,}7;\ 0{,}91)$, chứa 0,75, nên tiếp theo là $a$. Đoạn của $a$ trong $[0{,}7;\ 0{,}91)$ là $[0{,}7;\ 0{,}847)$, vẫn chứa 0,75: lại là $a$.
>
> ```output
> câu 2: baa
> ```

```snippet
check
```

**Câu 3** (hỏi miệng). Về bản chất, mã số học khác mã Huffman ở đâu?

> [!solution] Lời giải
> Huffman gán cho **mỗi ký hiệu** một chuỗi bit cố định, nên mỗi ký hiệu tốn một số nguyên bit. Mã số học gán cho **cả chuỗi** một khoảng có độ rộng bằng tích các xác suất, và chỉ gửi một số trong khoảng đó; số bit xấp xỉ tổng lượng thông tin của cả chuỗi, không phải làm tròn từng ký hiệu. Đổi lại, mã số học tính toán nhiều hơn và phải xử lý khoảng hẹp dần.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.2.2, tr.212-214; Hình 7.3.
> - Python, mô-đun `fractions`.
