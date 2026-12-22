---
id: xla-01
title: Bài tập chương 2
format: lecture
---

Chương 2 kết thúc bằng mười bài tập (tr.56-57). Tám bài đầu hỏi về ánh sáng và mắt người, phần lớn là câu hỏi giải thích; bài 2.9 hỏi về viền giả; bài 2.10 hỏi về độ phân giải và khoảng cách xem. Bài này đi qua từng bài theo cùng một khuôn:

- **Đề sách hỏi gì**: tóm tắt yêu cầu, kèm số trang để mở sách ra đọc.
- **Bài tương tự** khi đề có thể tính được: cùng kiểu, số liệu riêng.
- **Gợi ý** rồi **lời giải**, đều gập sẵn. Với câu hỏi giải thích, lời giải là các ý chính, dùng được khi giảng viên hỏi miệng.

Sách không in đáp án. Lời giải ở đây dựa trên nội dung chương 2 và được kiểm bằng mã chạy được; nếu cách hiểu đề của giảng viên khác, hãy theo giảng viên. Lý thuyết nằm ở các bài [Ánh sáng và mắt người](/#/lesson/xla-16), [Cảm biến ảnh](/#/lesson/xla-17), [Lấy mẫu và độ phân giải](/#/lesson/xla-18), [Lượng tử hóa và mức xám](/#/lesson/xla-19) và [Pixel và ma trận ảnh](/#/lesson/xla-20).

## Ánh sáng và mắt người

### Bài 2.1: ánh sáng mặt trời gồm những gì

**Đề sách hỏi gì.** Bản chất ánh sáng là gì, phân tích các thành phần của ánh sáng mặt trời bằng cách nào, và cho ví dụ ánh sáng nhân tạo giống ánh sáng mặt trời (tr.56).

> [!hint] Gợi ý
> Nhớ lại thí nghiệm năm 1666 ở đầu mục 2.1.1 và cách sách mô tả sóng điện từ.

> [!solution] Lời giải
> - Ánh sáng là sóng điện từ: có thể xem như sóng hình sin với bước sóng $\lambda$, hoặc như dòng hạt không khối lượng chuyển động với vận tốc ánh sáng, gọi là photon (tr.26). Mắt chỉ thấy dải khả kiến, bước sóng khoảng 0,43 tới 0,79 μm.
> - Cho ánh sáng mặt trời đi qua lăng kính thì nó tách thành một phổ liên tục từ tím tới đỏ, như Newton làm năm 1666 (tr.25-26): ánh sáng trắng là tổng của nhiều ánh sáng màu.
> - Ánh sáng nhân tạo giống ánh sáng mặt trời là ánh sáng có phổ liên tục trải khắp vùng khả kiến. Ví dụ quen thuộc là đèn sợi đốt, phát sáng nhờ dây tóc bị nung nóng. Ví dụ này không có trong sách; hãy hỏi giảng viên các ví dụ lớp chấp nhận.

### Bài 2.2: vì sao nhìn thẳng vào vật

**Đề sách hỏi gì.** Khi tập trung nhìn một vật, vì sao ta thường hướng mắt thẳng vào nó (tr.56)?

**Bài tương tự.** Hố võng mạc có đường kính khoảng 1,5 mm và cách tâm thủy tinh thể khoảng 17 mm. Ở khoảng cách 40 cm và 2 m, hố võng mạc "phủ" một vùng rộng bao nhiêu trên vật?

> [!hint] Gợi ý
> Dùng hai tam giác đồng dạng như khi tính ảnh trên võng mạc, nhưng đi ngược lại: biết $h = 1{,}5$ mm, tìm $H$.

> [!solution] Lời giải
> $H = 1{,}5 \cdot D/17$. Ở 40 cm: $1{,}5 \cdot 400/17 \approx 35{,}3$ mm.
>
> ```snippet
> fovea
> ```
>
> ```output
> ở 40 cm: hố võng mạc phủ 35.3 mm
> ở 200 cm: hố võng mạc phủ 176.5 mm
> ```
>
> Ý trả lời cho đề gốc: tế bào nón dày nhất ở hố võng mạc, và mỗi tế bào nón nối với một đầu dây thần kinh riêng, nên đây là vùng thấy chi tiết và màu tốt nhất (tr.28-29). Nhìn thẳng vào vật là đặt ảnh của nó lên hố võng mạc. Vùng này nhỏ: ở 40 cm nó chỉ phủ khoảng 3,5 cm của trang sách, nên muốn thấy rõ chỗ nào ta phải hướng mắt vào đúng chỗ đó.

### Bài 2.3: tìm điểm mù

**Đề sách hỏi gì.** Làm một thí nghiệm để phát hiện điểm mù, nơi dây thần kinh đi ra và không có tế bào cảm quang (tr.56).

```figure
/images/xla/fig/c2-bt-blindspot.png | Thẻ thử điểm mù
caption: Một dấu cộng bên trái và một chấm tròn bên phải, trên nền trắng.
```

> [!hint] Gợi ý
> Điểm mù chỉ có ở một chỗ trên võng mạc mỗi mắt. Cần giữ mắt nhìn cố định một điểm, rồi đổi khoảng cách để ảnh của một vật khác rơi đúng vào chỗ đó.

> [!solution] Lời giải
> 1. Che hoặc nhắm mắt trái.
> 2. Mắt phải nhìn chằm chằm vào dấu cộng, không đảo mắt.
> 3. Đưa màn hình lại gần, rồi lùi ra xa từ từ, vẫn nhìn dấu cộng.
> 4. Tới một khoảng cách nào đó, chấm tròn biến mất; xa thêm hoặc gần thêm thì nó hiện lại.
>
> Lúc chấm biến mất, ảnh của nó rơi đúng vào điểm mù, nơi không có tế bào cảm quang nào (tr.29). Đổi vai hai mắt thì phải đổi chỗ dấu cộng và chấm tròn. Ta không thấy một lỗ đen trong đời thường vì hai mắt bù cho nhau, và não lấp chỗ trống bằng phần xung quanh; điểm sau nằm ngoài sách.

### Bài 2.4: thấy hình dạng nhưng mất màu

**Đề sách hỏi gì.** Vì sao mắt cảm nhận độ sáng tốt hơn màu sắc? Một vật màu đỏ trong ánh sáng yếu trông nhợt màu, trong khi ta vẫn nhận ra hình dạng của nó; vì sao (tr.56)?

> [!hint] Gợi ý
> So số lượng và vai trò của hai loại tế bào cảm quang ở tr.28-29.

> [!solution] Lời giải
> - Tế bào que có 75 tới 150 triệu, tế bào nón chỉ 6 tới 7 triệu mỗi mắt, tức que nhiều hơn khoảng 10,7 tới 25 lần. Mọi tế bào đều phản ứng với độ sáng, nhưng chỉ tế bào nón cho màu.
> - Tế bào que nhạy với ánh sáng yếu nhưng không phân biệt màu; tế bào nón cần nhiều ánh sáng hơn. Trong ánh sáng yếu chỉ tế bào que hoạt động, đó là thị giác tối (scotopic): ta thấy được sáng tối, tức hình dạng, nhưng màu nhạt đi (tr.29).

### Bài 2.5: tắt đèn trong xe ban đêm

**Đề sách hỏi gì.** Vì sao lái xe ban đêm thường phải tắt đèn trong cabin (tr.56)?

> [!hint] Gợi ý
> Mục "Sự thích nghi mắt người đối với ánh sáng môi trường", tr.31-32: mắt không nhìn được cả phạm vi độ sáng cùng lúc.

> [!solution] Lời giải
> Mắt tự đặt một mức thích nghi $B_a$ theo ánh sáng xung quanh và chỉ phân biệt được một khoảng hẹp quanh mức đó; cường độ thấp hơn khoảng ấy trông đen hết (tr.31-32). Đèn cabin sáng kéo $B_a$ lên cao, nên con đường tối bên ngoài rơi xuống dưới khoảng nhìn được. Tắt đèn thì $B_a$ hạ xuống theo mức sáng của đường, và người lái thấy rõ hơn.

### Bài 2.6: bước vào rạp chiếu phim

**Đề sách hỏi gì.** Từ ngoài trời sáng bước vào rạp tối, vì sao khó tìm ghế ngay? Quá trình nào của thị giác gây ra điều này (tr.56)?

> [!hint] Gợi ý
> Cùng hiện tượng với bài 2.5, theo chiều ngược lại: mức thích nghi $B_a$ phải đi từ rất cao xuống thấp. Nó có hạ xuống ngay được không (tr.31-32)?

> [!solution] Lời giải
> Đó là **thích nghi độ sáng** (brightness adaptation). Ngoài trời, mắt thích nghi ở mức $B_a$ rất cao; trong rạp, gần như mọi thứ có cường độ dưới khoảng nhìn được nên trông đen. $B_a$ hạ xuống dần chứ không tức thì, và việc chuyển từ thị giác chói sang thị giác tối cũng diễn ra từ từ (tr.31-32). Sau một lúc ta mới bắt đầu thấy lối đi và hàng ghế, giống ví dụ tắt đèn trong phòng mà sách nêu ở tr.32.

### Bài 2.7: vì sao trời xanh, lá xanh

**Đề sách hỏi gì.** Mô tả quá trình nhận thức màu của mắt. Vì sao ta thấy bầu trời màu xanh da trời còn lá cây màu xanh lá (tr.56)?

> [!hint] Gợi ý
> Tách làm hai câu. Lá cây là một vật, và màu của vật là phần ánh sáng nó phản xạ (tr.26-27). Ánh sáng từ bầu trời không phản xạ từ vật nào, vậy nó từ đâu tới? Sau đó xem mỗi loại nón nhạy với khoảng bước sóng nào (tr.30).

> [!solution] Lời giải
> - Có ba loại tế bào nón, đáp ứng tốt nhất trong khoảng 400 tới 500 nm, 500 tới 600 nm và 600 tới 700 nm. Kết hợp đáp ứng của ba loại trên một vùng nhỏ của võng mạc cho ra màu (tr.30).
> - Màu của một vật là ánh sáng nó phản xạ tới mắt. Lá cây phản xạ chủ yếu bước sóng 0,50 tới 0,57 μm và hấp thụ phần còn lại, nên nón nhạy vùng giữa phản ứng mạnh nhất và ta thấy màu xanh lá (tr.26-27).
> - Bầu trời không phải một vật phản xạ: ánh sáng tới mắt từ trời là ánh sáng mặt trời bị không khí tán xạ, và bước sóng ngắn bị tán xạ mạnh hơn nhiều, gọi là tán xạ Rayleigh. Vì thế ánh sáng từ trời thiên về bước sóng ngắn, kích thích nón 400 tới 500 nm nhiều nhất. Ý này thuộc vật lý, nằm ngoài sách.

### Bài 2.8: nhìn gần thì thấy nhiều chi tiết

**Đề sách hỏi gì.** Vì sao nhìn ở gần thì thấy nhiều chi tiết hơn? Nêu vài ứng dụng của hiện tượng này (tr.56).

**Bài tương tự.** Một hàng sọc in có chu kỳ 0,2 mm. Tính tần số không gian khi nhìn ở 30 cm và ở 1 m. Theo giới hạn 80 chu kỳ/độ của sách, ở đâu còn thấy được sọc?

> [!hint] Gợi ý
> Một độ góc nhìn ở khoảng cách $d$ ứng với đoạn dài $2d\tan(0{,}5°)$, với $\tan(0{,}5°) \approx 0{,}008727$.

> [!solution] Lời giải
> Ở 30 cm, một độ ứng với $600 \cdot 0{,}008727 \approx 5{,}24$ mm, chứa $5{,}24/0{,}2 \approx 26{,}2$ chu kỳ.
>
> ```snippet
> detail
> ```
>
> ```output
> ở 30 cm: 26.2 chu kỳ/độ, thấy được
> ở 100 cm: 87.3 chu kỳ/độ, vượt 80
> ```
>
> Ý trả lời cho đề gốc: lại gần thì ảnh trên võng mạc lớn hơn theo tỉ lệ $17/D$, phủ lên nhiều tế bào cảm quang hơn; nói cách khác, cùng một chi tiết thì số chu kỳ trên một độ giảm xuống, lọt vào vùng mắt phân biệt được (tr.37-38). Ứng dụng: kính lúp, ống kính zoom, cầm sát trang giấy khi đọc chữ nhỏ, hay phóng to ảnh trên màn hình khi cần xem chi tiết.

## Viền giả

### Bài 2.9: bao nhiêu bit thì thấy viền

**Đề sách hỏi gì.** Một mặt phẳng được chiếu sáng với cường độ $f(x, y) = K e^{-[(x - x_0)^2 + (y - y_0)^2]}$, đơn vị cm, hệ số phản xạ 1 và $K = 255$. Ảnh chụp dùng $k$ bit mỗi điểm ảnh. Biết mắt nhận ra một thay đổi đột ngột khi hai điểm liên tiếp chênh nhau 8. Với $k$ bao nhiêu thì xuất hiện viền giả (tr.56-57)?

**Bài tương tự.** Cùng mặt chiếu sáng đó, nhưng giả sử mắt nhận ra chênh lệch từ 3 trở lên. Lượng tử theo bộ lượng tử tuyến tính (2.5)-(2.6) với $L = 2^k$ mức trên $[0, 255]$, rồi làm tròn mức về số nguyên. Với $k$ bao nhiêu thì có viền giả?

> [!hint] Gợi ý
> Mặt chiếu sáng đổi độ sáng rất mượt, nên giữa hai điểm liên tiếp của ảnh gốc gần như không có bước nhảy. Sau lượng tử hóa, bước nhảy xuất hiện ở chỗ giá trị chuyển sang mức kề bên, và độ lớn của nó là khoảng cách giữa hai mức kề nhau, cỡ $255/2^k$.

> [!solution] Lời giải
> ```snippet
> contour
> ```
>
> Mỗi dòng là số mức và các khoảng cách giữa hai mức kề nhau.
>
> ```output
> k = 4:  16 mức, cách [15, 16]
> k = 5:  32 mức, cách [7, 8]
> k = 6:  64 mức, cách [3, 4]
> k = 7: 128 mức, cách [1, 2]
> ```
>
> Với ngưỡng 3: $k = 6$ còn các bước 3 và 4 nên vẫn thấy viền; $k = 7$ chỉ còn bước 1 và 2. Vậy viền giả xuất hiện khi $k \le 6$.
>
> ```figure
> cols: 4
> /images/xla/fig/c2-bt-contour-4.png | k = 4
> /images/xla/fig/c2-bt-contour-5.png | k = 5
> /images/xla/fig/c2-bt-contour-6.png | k = 6
> /images/xla/fig/c2-bt-contour-7.png | k = 7
> caption: Mặt chiếu sáng 4 × 4 cm quanh tâm, 400 × 400 điểm, sau lượng tử hóa. Với k nhỏ, các vòng tròn đồng tâm hiện rõ dù mặt thật đổi sáng mượt.
> ```
>
> Áp dụng cho đề gốc với ngưỡng 8: $k = 4$ có bước 15, 16, chắc chắn thấy viền; $k = 5$ có bước 7 và 8, nằm đúng ở ngưỡng; $k = 6$ chỉ còn bước 3, 4. Vậy viền giả xuất hiện khi $k \le 5$, với $k = 5$ là trường hợp sát ngưỡng. Nếu lớp tính bước theo $256/2^k$ thì $k = 5$ cho đúng 8, hoặc theo $255/(2^k - 1)$ thì được 8,23; kết luận không đổi.

## Độ phân giải và khoảng cách xem

### Bài 2.10: từ TV sang điện thoại

**Đề sách hỏi gì.** Một phim 1920 × 1080 được làm cho TV, người xem ngồi cách khoảng 5 m. Chuyển sang điện thoại, xem ở khoảng 30 cm, thì độ phân giải tối đa là bao nhiêu để chất lượng không giảm (tr.57)?

> [!book] Đối chiếu giáo trình
> Đề không cho kích thước hai màn hình, nên chưa đủ dữ kiện để ra một con số. Bài tương tự dưới đây tự đặt kích thước và ghi rõ là giả định. Hãy hỏi giảng viên giả thiết của lớp trước khi tính đề gốc.

**Bài tương tự.** Giả định TV 55 inch tỉ lệ 16:9, và điện thoại xoay ngang có màn hình rộng 14 cm. Muốn mỗi điểm ảnh trên điện thoại chiếm cùng một góc nhìn như trên TV thì phim cần bao nhiêu điểm theo chiều ngang?

> [!hint] Gợi ý
> Chất lượng mắt cảm nhận phụ thuộc vào số điểm ảnh trên một độ góc nhìn, không phải số điểm ảnh tuyệt đối. Tính góc nhìn của mỗi màn hình bằng $2\arctan(\text{nửa bề ngang}/\text{khoảng cách})$. Bề ngang TV bằng đường chéo nhân $16/\sqrt{16^2 + 9^2}$.

> [!solution] Lời giải
> TV rộng $55 \cdot 2{,}54 \cdot 16/\sqrt{337} \approx 121{,}8$ cm, nhìn từ 5 m dưới góc khoảng 13,9°, nên 1920 điểm cho khoảng 138 điểm mỗi độ.
>
> ```snippet
> tv
> ```
>
> ```output
> TV rộng 121.8 cm, ở 5 m: 138 điểm/độ
> điện thoại ở 30 cm: góc nhìn 26.3°
>   cùng mật độ cần 3633 điểm ngang
>   mắt tối đa 160 điểm/độ: 4203 điểm
>   phim 1920 điểm: 73 điểm/độ
> hẹp hơn 7.3 cm thì 1920 điểm là thừa
> ```
>
> Kết quả ngược với điều đề gợi ý: với các giả định này, điện thoại cầm ở 30 cm chiếm góc nhìn lớn gần gấp đôi TV ở 5 m. Muốn giữ chất lượng như trên TV, phim cần khoảng 3633 điểm ngang; bản 1920 điểm chỉ cho 73 điểm mỗi độ, nên trên điện thoại trông kém hơn trên TV, và không thể giảm độ phân giải. Chỉ khi màn hình hẹp hơn khoảng 7,3 cm thì 1920 điểm mới thừa.
>
> Dòng "mắt tối đa" dùng con số 80 chu kỳ/độ của sách, tức 160 điểm mỗi độ: thêm điểm ảnh quá mức đó thì mắt không còn thấy khác. Đề gốc làm đúng như vậy, chỉ thay hai kích thước màn hình mà giảng viên cho.

## Ôn lấy mẫu và lượng tử hóa

Đề sách không có bài tính cho mục 2.3 và 2.4, nhưng các câu trắc nghiệm của bài này hỏi về chúng. Ba bài ngắn dưới đây để ôn; chúng không phải đề của sách.

**Bài A.** Ảnh xám 1024 × 768, mỗi điểm ảnh 8 bit, không nén. Ảnh chiếm bao nhiêu byte? Giảm xuống 16 mức xám thì còn bao nhiêu?

> [!solution] Lời giải
> $1024 \cdot 768 \cdot 8/8 = 786\,432$ byte. 16 mức cần 4 bit, nên còn một nửa.
>
> ```snippet
> storage
> ```
>
> ```output
> 786432 byte; 393216 byte với 16 mức
> ```

**Bài B.** Lượng tử với $L = 8$, $M = 255$ theo (2.5)-(2.6). Giá trị $x = 200$ được thay bằng bao nhiêu?

**Bài C.** Một tấm vải có sọc với tần số 0,7 chu kỳ trên một điểm ảnh của cảm biến. Lấy mẫu với $T = 1$ thì ảnh có sọc tần số bao nhiêu? Muốn chụp đúng, bước lấy mẫu phải nhỏ hơn bao nhiêu?

> [!hint] Gợi ý
> Bài B: bước là $255/8 = 31{,}875$; tìm khoảng chứa 200. Bài C: tần số giả là khoảng cách từ $f$ tới bội số gần nhất của $1/T$, và định lý Shannon đòi $T < 1/(2 f_{max})$.

> [!solution] Lời giải
> Bài B: $t_7 = 191{,}25 \le 200 < 223{,}125 = t_8$, nên $x$ nhận $r_7 = 7 \cdot 31{,}875 - 15{,}9375 = 207{,}1875$, làm tròn 207. Bài C: 0,7 vượt tần số Nyquist 0,5; bội số gần nhất của 1 là 1, nên ảnh có sọc tần số $\lvert 0{,}7 - 1 \rvert = 0{,}3$. Muốn chụp đúng cần $T < 1/1{,}4 \approx 0{,}714$.
>
> ```snippet
> review
> ```
>
> ```output
> x = 200, L = 8: r = 207.1875
> f = 0.7, T = 1: trông như 0.3
> T phải nhỏ hơn 0.714
> ```

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: chương 2, bài tập 2.1-2.10, tr.56-57; nội dung lý thuyết ở tr.25-55.
> - Kích thước TV và điện thoại ở bài 2.10 là giả định để có số liệu tính, không phải số của sách.
