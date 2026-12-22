---
id: xla-17
title: Cảm biến ảnh
format: lecture
---

Một máy bay chụp ảnh mặt đất, trên đó có một vòng tròn. Ảnh về tới máy tính thì vòng tròn thành hình bầu dục, dù ống kính không hề méo. Lỗi nằm ở đâu?

```figure
cols: 2
/images/xla/fig/c2-line-scene.png | Mặt đất: vòng tròn và lưới đường
/images/xla/fig/c2-line-fast.png | Ảnh chụp được
caption: Cảnh tự tạo 600 × 600 điểm, lưới cách nhau 100 điểm. Ảnh bên phải là kết quả mô phỏng một dải cảm quang trên máy bay, khi máy bay bay nhanh hơn dự tính 25%.
```

Câu trả lời nằm ở cách cảm biến được sắp xếp. Đó là nội dung mục 2.2 của sách (tr.38-41).

## Cảm quang thu được gì

Cảm quang vật lý làm việc giống mắt người: thu ánh sáng từ một nguồn sau khi phản xạ trên vật. Nhưng nó có thể được chế tạo để thu một dải điện từ rộng hơn mắt nhiều (tr.38):

- nguồn có thể là radar, hồng ngoại, tia X, thậm chí sóng siêu âm;
- vật có thể là cấu trúc phân tử, tế bào, hành tinh hay dải ngân hà;
- ảnh thu được sau đó được chuyển sang vùng nhìn thấy để người xem. Chụp X-quang là thu tia X xuyên qua cơ thể rồi hiển thị bằng độ sáng.

Một **cảm quang đơn** (Hình 2.14, trên) biến năng lượng ánh sáng thành tín hiệu điện. Hầu hết là điốt quang bằng vật liệu bán dẫn, có điện áp ra tỉ lệ thuận với năng lượng ánh sáng chiếu vào (tr.38-39). Đặt một tấm lọc phía trước thì cảm quang chỉ nhận một dải màu; ví dụ tấm lọc chỉ cho màu xanh lá đi qua làm cảm quang đáp ứng mạnh với màu đó hơn các màu khác.

## Ba cách sắp xếp cảm quang

Một cảm quang chỉ cho một con số. Để có một ảnh hai chiều, sách nêu ba cách sắp xếp (Hình 2.14, tr.39-41):

- **Cảm quang đơn** (Hình 2.14, trên): cả hai chiều đều nhờ cơ cấu cơ khí di chuyển.
- **Dải cảm quang** (Hình 2.14, giữa): một chiều là các cảm quang trong dải; chiều kia có được khi vật hoặc dải di chuyển vuông góc với dải. Sách nêu máy quét phẳng và chụp ảnh trên không.
- **Mảng cảm quang** (Hình 2.14, dưới): cả hai chiều có sẵn trong các hàng và cột của mảng, như trong máy ảnh số.

Mảng là cách phổ biến nhất, đặc biệt trong máy ảnh số. Một loại mảng điển hình là CCD (Charge-coupled Device); sách nêu kích thước mảng có thể lên tới 4000 × 4000 (tr.40). Vì cả ảnh rơi lên mảng cùng lúc, mảng không cần bộ phận chuyển động như hai cách kia (tr.40-41).

**Tính tay.** Mảng 4000 × 4000 có 16 triệu cảm quang. Mỗi cảm quang thành một điểm ảnh 8 bit, tức 1 byte, nên một ảnh xám chiếm 16 000 000 byte, khoảng 15,3 MiB (1 MiB là $2^{20}$ byte).

```snippet
sizes
```

```output
mảng 4000 x 4000: 16,000,000 cảm quang
ảnh xám 8 bit: 15.3 MiB
ảnh màu 3 x 8 bit: 45.8 MiB
trang A4 ở 300 dpi: dải 2480 cảm quang,
  quét 3508 dòng
```

Hai dòng cuối dùng một máy quét giả định 300 điểm mỗi inch: trang A4 rộng 210 mm, tức $210/25{,}4 \cdot 300 \approx 2480$ cảm quang trên dải, và đầu quét phải dừng lại đọc 3508 lần dọc theo chiều dài 297 mm.

### Dải cảm quang trên máy bay

Với chụp ảnh trên không, dải cảm quang gắn trên máy bay, nằm ngang với hướng bay. Mỗi lần chụp cho một dòng điểm ảnh; chuyển động của máy bay tạo ra chiều còn lại. Sách nhấn mạnh máy bay phải bay **ở cùng một độ cao và tốc độ không đổi** (tr.39-40). Mô phỏng cho thấy vì sao.

Trong mô phỏng, dải có 150 cảm quang, mỗi cảm quang đọc trung bình một ô 4 × 4 điểm của cảnh. Để điểm ảnh vuông, giữa hai lần chụp máy bay phải tiến đúng 4 điểm.

**Tính tay.** Nếu máy bay tiến 5 điểm mỗi lần, cảnh dài 600 điểm chỉ cho $600/5 = 120$ dòng thay vì 150. Vòng tròn đường kính 480 điểm vẫn rộng $480/4 = 120$ cột nhưng chỉ cao $480/5 = 96$ dòng. Các đường lưới cách nhau 100 điểm thì trên ảnh cách nhau $100/5 = 20$ dòng thay vì 25.

```snippet
line
```

```output
đều, 4 điểm mỗi lần: 150 dòng
  khoảng cách lưới: [25, 25, 25, 25, 25]
nhanh hơn 25%: 120 dòng
  khoảng cách lưới: [20, 20, 20, 20, 20]
lúc nhanh lúc chậm: 145 dòng
  khoảng cách lưới: [20, 28, 25, 23, 29]
```

```figure
cols: 3
/images/xla/fig/c2-line-even.png | Bay đều
/images/xla/fig/c2-line-fast.png | Nhanh hơn 25%
/images/xla/fig/c2-line-wobble.png | Lúc nhanh lúc chậm
caption: Ba ảnh của cùng một cảnh. Tốc độ đổi thì khoảng cách giữa hai dòng trên mặt đất đổi theo, nên ảnh bị nén hoặc giãn theo hướng bay; cột thì không bị ảnh hưởng.
```

Bài học chung: khoảng cách giữa hai mẫu liên tiếp phải đều và đúng như ta giả định khi dựng ảnh. Đây là chuyện **lấy mẫu**, bài [Lấy mẫu và độ phân giải](/#/lesson/xla-18) đi tiếp.

### Mảng cảm quang và thời gian phơi

Mức đáp ứng của mỗi cảm quang tỉ lệ thuận với lượng ánh sáng chiếu vào. Giá trị tại một cảm quang có được bằng cách cộng dồn ánh sáng trong một khoảng thời gian, tùy cường độ sáng, từ vài mili giây tới hàng giờ (tr.40).

Mô phỏng dưới đây coi ảnh phi hành gia là cường độ sáng $R$ của cảnh, từ 0 tới 1, và đọc mỗi cảm quang là $255 \cdot R \cdot t$ làm tròn, với $t$ là thời gian phơi. Cảm quang không đo được quá một mức tối đa, ở đây là 255. Mức trần này là giả định của mô phỏng, không phải con số của sách.

```snippet
exposure
```

```output
t = 0.25: giá trị 0..64,
  0.0% điểm chạm 255
t = 1.0: giá trị 0..255,
  0.2% điểm chạm 255
t = 4.0: giá trị 0..255,
  69.6% điểm chạm 255
```

```figure
cols: 3
/images/xla/fig/c2-exp-025.png | t = 0,25
/images/xla/fig/c2-exp-1.png | t = 1
/images/xla/fig/c2-exp-4.png | t = 4
caption: Phơi quá ngắn, ảnh tối và chỉ dùng 65 mức từ 0 tới 64. Phơi quá lâu, 69,6% số điểm chạm trần 255: bộ quần áo và phông nền thành một mảng trắng, không còn chi tiết.
```

Cả hai đầu đều mất thông tin, theo hai cách khác nhau:

- **Phơi ngắn**: mọi giá trị dồn vào 0..64, chỉ còn 65 mức xám, giống ảnh bị lượng tử thô như trong bài [Lượng tử hóa và mức xám](/#/lesson/xla-19). Kéo giãn độ sáng về sau cũng không tạo thêm mức mới.
- **Phơi lâu**: các điểm sáng khác nhau cùng thành 255. Với $t = 4$, một điểm có $R = 0{,}4$ và một điểm có $R = 0{,}6$ đều cho 255, nên không phép xử lý nào tách lại được.

## Từ ánh sáng tới con số

Hình 2.15 của sách (tr.40-41) tóm tắt cả quá trình thu nhận bằng mảng cảm quang:

```pipeline
Nguồn sáng | chiếu tới vật
Vật | phản xạ một phần năng lượng
Thấu kính | tập trung ánh sáng lên mảng
*Mảng cảm quang | mỗi cảm quang ra một điện áp tỉ lệ với ánh sáng
*Mạch số hóa | đổi tín hiệu tương tự thành số
Lưu trữ | ảnh số cho máy tính xử lý
caption: Quá trình thu nhận ảnh số theo Hình 2.15 (tr.40-41).
```

Điện áp ra của cảm quang là một đại lượng liên tục. Để thành ảnh số cần hai bước: chọn vị trí đo, gọi là **lấy mẫu**, và làm tròn giá trị đo về một số mức, gọi là **lượng tử hóa**. Với mảng cảm quang, vị trí đo đã cố định bởi cách xếp các cảm quang. Hai bài [Lấy mẫu và độ phân giải](/#/lesson/xla-18) và [Lượng tử hóa và mức xám](/#/lesson/xla-19) đi vào chi tiết.

> [!deep] Đào sâu: một mảng, ba màu
> Sách chỉ nói một tấm lọc đặt trước cảm quang làm nó nhạy với một màu (tr.39). Một mảng cảm quang mà muốn chụp ảnh màu thì một cách làm phổ biến là đặt trước mỗi cảm quang một tấm lọc nhỏ, xen kẽ ba màu. Bằng sáng chế của Bryce Bayer ở Kodak, cấp năm 1976, xếp các ô lục theo kiểu bàn cờ để độ sáng được lấy mẫu đều theo cả hai chiều; các ô đỏ và lam nằm xen giữa. Mỗi khối 2 × 2 vì thế có hai ô lục, một ô đỏ, một ô lam.
>
> Mỗi cảm quang chỉ đo một màu, nên hai màu còn lại ở mỗi điểm phải đoán từ các điểm lân cận. Cách đơn giản nhất là lấy trung bình các ô cùng màu xung quanh, tức nội suy song tuyến, viết bằng hai nhân 3 × 3.
>
> ```snippet
> bayer
> ```
>
> ```output
> tỉ lệ cảm quang R, G, B: [0.25 0.5  0.25]
> đo được 102,400 trên 307,200 giá trị
> sai số tuyệt đối trung bình: 3.60
> sai số lớn nhất: 166
> trung bình ở vùng cạnh mạnh: 11.83
>   ở vùng còn lại: 2.40
> ```
>
> ```figure
> cols: 2
> /images/xla/fig/c2-bayer-full.png | Ảnh gốc, khung vàng là vùng phóng to
> /images/xla/fig/c2-bayer-orig.png | Vùng 48 × 48, ảnh gốc | pixelated
> /images/xla/fig/c2-bayer-raw.png | Mỗi cảm quang tô theo màu tấm lọc của nó | pixelated
> /images/xla/fig/c2-bayer-demo.png | Sau khi nội suy | pixelated
> /images/xla/fig/c2-bayer-err.png | Sai số, nhân 4 | pixelated
> caption: Ảnh phi hành gia của NASA. Chỉ một phần ba số giá trị được đo; phần còn lại là đoán. Ở vùng phẳng đoán khá đúng, sai số trung bình 2,40; ở các cạnh mạnh sai số gần gấp 5, thành viền màu lạ quanh nét.
> ```
>
> Có những cách nội suy tinh hơn song tuyến nhiều, nhưng nguyên tắc không đổi: ảnh màu từ một mảng là ảnh đã qua xử lý, không phải số đo thô.

## Tự kiểm tra

**Câu 1.** Một mảng 3000 × 2000 chụp ảnh màu, mỗi điểm 3 kênh 8 bit. Ảnh chưa nén chiếm bao nhiêu byte, bao nhiêu MiB?

> [!solution] Lời giải
> $3000 \cdot 2000 \cdot 3 = 18\,000\,000$ byte. Chia cho $2^{20} = 1\,048\,576$ được khoảng 17,2 MiB.

**Câu 2.** Mỗi cảm quang trên dải của máy bay phủ 0,5 m mặt đất theo chiều ngang, máy bay bay 60 m/s. (a) Mỗi giây phải chụp bao nhiêu dòng để điểm ảnh vuông? (b) Vẫn chụp nhịp đó nhưng máy bay bay 75 m/s; một vòng tròn đường kính 100 m trên ảnh rộng bao nhiêu cột, cao bao nhiêu dòng?

> [!hint] Gợi ý
> Giữa hai lần chụp, máy bay phải tiến đúng bằng bề ngang một cảm quang phủ.

> [!solution] Lời giải
> (a) $60/0{,}5 = 120$ dòng mỗi giây. (b) Theo chiều ngang không đổi: $100/0{,}5 = 200$ cột. Mỗi dòng giờ ứng với $75/120 = 0{,}625$ m, nên vòng tròn cao $100/0{,}625 = 160$ dòng: thành hình bầu dục dẹt theo hướng bay.

**Câu 3.** Với mô hình phơi sáng ở trên và $t = 4$, ba điểm có $R = 0{,}2$, $R = 0{,}3$ và $R = 0{,}5$ cho giá trị bao nhiêu? Cặp nào không còn phân biệt được?

> [!solution] Lời giải
> $255 \cdot 0{,}2 \cdot 4 = 204$. Hai điểm kia cho 306 và 510, đều vượt trần nên thành 255. Điểm $R = 0{,}3$ và $R = 0{,}5$ không còn phân biệt được; điểm $R = 0{,}2$ vẫn khác hai điểm kia.

**Câu 4.** Giảng viên hỏi: "Vì sao máy ảnh số dùng mảng cảm quang chứ không dùng dải như máy quét?"

> [!solution] Gợi ý trả lời
> Mảng nhận cả ảnh cùng lúc khi thấu kính tập trung ánh sáng lên bề mặt nó, nên không cần bộ phận chuyển động (tr.40-41). Dải chỉ cho một dòng mỗi lần, phải có vật hoặc dải di chuyển đều, và như mô phỏng cho thấy, chuyển động không đều làm méo ảnh.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: chương 2, mục 2.2, tr.38-41.
> - B. E. Bayer, Color imaging array, bằng sáng chế Hoa Kỳ 3,971,065, Eastman Kodak, cấp ngày 20/7/1976 (nguồn `bayer-patent`).
> - Ảnh phi hành gia: NASA, phạm vi công cộng, qua bộ dữ liệu của scikit-image (xem `public/images/xla/samples/LICENSES.md`). Cảnh lưới và vòng tròn do tệp ví dụ xla-17.py tạo ra.
