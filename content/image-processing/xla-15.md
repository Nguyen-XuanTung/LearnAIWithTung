---
id: xla-15
title: Xử lý ảnh là gì
format: lecture
---

Nhìn ảnh dưới đây, bạn trả lời được ngay: có 24 đồng xu, xếp thành bốn hàng. Máy tính thì chỉ thấy một bảng 252 hàng, 320 cột, mỗi ô là một số từ 0 tới 255. Đi từ bảng số đó tới câu trả lời "24 đồng xu" là cả một chuỗi bước, và môn xử lý ảnh dạy các bước đó.

```figure
/images/xla/fig/c1-coins.png | Ảnh đồng xu, 320 × 252 điểm
caption: Ảnh đồng xu của Brooklyn Museum, không có hạn chế bản quyền đã biết. Nền tối nhưng không đều: dải trên cùng sáng hơn hẳn phần còn lại.
```

## Xử lý ảnh là gì

Theo mục 1.1 của sách (tr.17-18), thị giác bị giới hạn trong vùng ánh sáng nhìn thấy của phổ điện từ: mắt người không thấy tia X, tia tử ngoại hay tia hồng ngoại. Ảnh đóng vai trò trung gian: thông tin từ vùng không nhìn thấy được thu lại bằng thiết bị phù hợp, lưu dưới dạng số, rồi hiển thị lại để mắt người xem được. Sóng siêu âm, sóng radar phản hồi, thậm chí ảnh do máy tính tạo ra cũng thuộc phạm vi này.

Sách định nghĩa rất rộng: **mọi tác động biến đổi dữ liệu ảnh số nhằm một mục đích nào đó** đều thuộc xử lý ảnh. Mục đích có thể là để người xem rõ hơn, hoặc để lưu trữ, truyền đi, hay cung cấp thông tin cho một hệ thống khác (tr.17).

## Ba mức xử lý

Sách chia quá trình xử lý và phân tích ảnh số thành ba mức (tr.18):

```pipeline
Ảnh vào | một bảng số
*Mức thấp | ảnh vào, ảnh ra: lọc nhiễu, tăng tương phản, làm sắc nét
*Mức trung | ảnh vào, đặc trưng ra: cạnh, biên, vùng đối tượng
Mức cao | từ đặc trưng tới hiểu biết: nhận ra vật, đếm, phân loại
caption: Ba mức xử lý theo mục 1.1 (tr.18). Giáo trình tập trung vào mức thấp và mức trung.
```

- **Mức thấp**: đầu vào là ảnh, đầu ra cũng là ảnh. Ví dụ điển hình là các phép lọc.
- **Mức trung**: đầu vào là ảnh, đầu ra là thông tin đặc trưng như cạnh, biên, hay vùng đối tượng (Region of Interest, ROI).
- **Mức cao**: hiểu các đối tượng và đặc trưng đã trích ra ở mức trung.

Sách nói rõ phạm vi của mình là hai mức đầu (tr.18). Mức cao gần với thị giác máy, lĩnh vực mà mục 1.3 giới thiệu ở dưới.

### Tính tay trên một ảnh 6 × 6

Ảnh dưới đây có một vật sáng 80 trên nền tối 10, và một điểm nhiễu 95 ở mép phải.

```matrix
[Ảnh vào | shade=95]
10 10 10 10 10 10
10 10 80 80 10 10
10 80 80 80 80 10
10 80 80 80 80 10
10 10 80 80 10 *95
10 10 10 10 10 10
caption: Ô đánh dấu là điểm nhiễu.
```

**Mức thấp: lọc trung vị 3 × 3.** Mỗi điểm được thay bằng giá trị đứng giữa khi xếp 9 điểm quanh nó theo thứ tự. Ở điểm nhiễu, lặp lại giá trị ở mép ảnh như bài [Cửa sổ trượt: nhân rồi cộng](/#/lesson/xla-21), chín giá trị là 80, 10, 10, 10, 95, 95, 10, 10, 10. Xếp lại được sáu số 10, rồi 80, 95, 95, nên giá trị đứng giữa là 10: điểm nhiễu biến mất. Đếm hàng và cột từ 0. Ở một điểm của vật như hàng 1, cột 2, chín giá trị gồm bốn số 10 và năm số 80, nên giữ nguyên 80.

**Mức trung: tách ngưỡng ở 45**, nửa đường giữa 10 và 80, rồi gom các điểm sáng liền nhau thành vùng.

**Mức cao: trả lời câu hỏi.** Có bao nhiêu vật, và vật có đủ lớn không, giả sử vật thật phải có ít nhất 8 điểm.

```snippet
tiny
```

```output
mức thấp, lọc trung vị 3 x 3:
   10  10  10  10  10  10
   10  10  80  80  10  10
   10  80  80  80  80  10
   10  80  80  80  80  10
   10  10  80  80  10  10
   10  10  10  10  10  10
mức trung: 1 vùng, 12 điểm,
  hàng 1..4, cột 1..4
mức cao: có 1 vật, đủ lớn
```

Bỏ qua bước lọc thì điểm 95 cũng vượt ngưỡng và thành một vùng riêng 1 điểm. Lúc đó mức cao phải có thêm quy tắc "vùng dưới 8 điểm không phải vật" mới trả lời đúng. Các mức không độc lập: sai sót ở mức dưới đẩy việc lên mức trên.

## Trên ảnh thật: đếm đồng xu

Làm đúng ba bước như vậy với ảnh đồng xu. Mức thấp là lọc trung vị 5 × 5. Mức trung là tách ngưỡng bằng phương pháp Otsu của bài [Phân vùng ảnh](/#/lesson/xla-12), mở 3 × 3 để bỏ đốm lẻ như bài [Opening và closing](/#/lesson/xla-05), lấp lỗ rồi đánh số các vùng.

```snippet
coins
```

```output
ảnh 320 x 252, ngưỡng Otsu 104
số vùng: 25
lớn nhất: 6966 điểm, chạm mép: True
nhỏ nhất: 9 điểm
bỏ vùng chạm mép: còn 24 vùng
```

Có 24 đồng xu mà ra 25 vùng. Nhìn ảnh các vùng thì thấy hai lỗi:

```figure
cols: 2
/images/xla/fig/c1-coins.png | Ảnh vào
/images/xla/fig/c1-coins-lab1.png | Các vùng, cách thứ nhất
caption: Mỗi vùng một màu. Dải nền sáng ở mép trên vượt ngưỡng và dính với đồng xu đầu tiên thành một vùng 6966 điểm. Thêm một đốm 9 điểm ở hàng đầu, giữa đồng xu thứ hai và thứ ba.
```

- Vùng lớn nhất là dải nền ở mép trên dính với đồng xu đầu tiên.
- Vùng nhỏ nhất, 9 điểm, là một đốm sáng chứ không phải đồng xu.

Thử sửa ở mức cao bằng quy tắc "bỏ vùng chạm mép ảnh": còn đúng 24 vùng. Nhưng con số này đúng **một cách tình cờ**: đồng xu đầu tiên bị bỏ cùng dải nền, còn đốm 9 điểm vẫn được đếm. Lỗi gốc nằm ở mức thấp: nền không đều, nên không ngưỡng chung nào tách được cả dải nền sáng lẫn các đồng xu tối màu.

Cách thứ hai sửa ngay ở mức thấp. Mở ảnh xám với cửa sổ 61 × 61, lớn hơn mọi đồng xu, thì các đồng xu bị xóa hết, chỉ còn một ước lượng của nền. Lấy ảnh trừ nền thì được ảnh có nền phẳng, rồi mới tách ngưỡng. Ở mức cao, quy tắc là một đồng xu phải có ít nhất 200 điểm.

```snippet
coins2
```

```output
ngưỡng Otsu sau khi trừ nền: 59
số vùng: 26, nhỏ nhất 19 điểm
giữ vùng từ 200 điểm: 24 đồng xu
  diện tích 530..2161 điểm
ngưỡng 49: 24 đồng xu
ngưỡng 69: 23 đồng xu
```

```figure
cols: 3
/images/xla/fig/c1-coins-bg.png | Nền ước lượng
/images/xla/fig/c1-coins-flat.png | Ảnh trừ nền, độ lợi 2
/images/xla/fig/c1-coins-final.png | 24 vùng còn lại
caption: Trừ nền xong, dải sáng ở mép trên biến mất. Hai vùng bị bỏ, 19 và 34 điểm, là mảnh vụn trên hai đồng xu tối màu ở hàng đầu. Mỗi vùng còn lại là đúng một đồng xu.
```

Lần này kiểm từng vùng thì mỗi vùng là một đồng xu, sáu đồng mỗi hàng. Ngưỡng 49 vẫn cho 24; ngưỡng 69 cho 23, vì đồng xu đầu tiên, tối nhất, vỡ thành bốn mảnh, mảnh lớn nhất chỉ 74 điểm. Các bài sau dùng ảnh này với những chuỗi bước khác, nên số vùng ở đó có thể khác. Điều cần nhớ là cách kiểm tra kết quả của từng mức bằng mắt, không phải một con số.

## Ứng dụng thường thấy

Mục 1.2 của sách (tr.18-21) kể một số ứng dụng quen thuộc:

- **Phần mềm chỉnh sửa ảnh**: ghép ảnh, phục chế, tô màu.
- **Nhận dạng ký tự quang học** (Optical Character Recognition, OCR): chuyển trang giấy đã quét thành văn bản sửa được. Sách nhắc phần mềm VnDOCR 4.0 nhận dạng chữ Việt in, của Viện Công nghệ Thông tin thuộc Viện Hàn lâm Khoa học Việt Nam.
- **Giám sát bằng camera**: từ lưu và xem lại, tới tự phát hiện người, xe, cháy nổ hay người lạ đột nhập.
- **Nén ảnh và phim**: chạy ngầm mỗi khi chụp ảnh hay xem phim trên mạng. Sách kể các chuẩn nén phim MPEG-2, MPEG-4, H.261, H.263, H.264/AVC.
- **Y tế**: ảnh X-quang, CT, MRI, siêu âm cần lọc nhiễu và tăng cường; gần đây còn dùng để nhận dạng tế bào ung thư.

## Các lĩnh vực gần với xử lý ảnh

Mục 1.3 (tr.21-23) giới thiệu ba lĩnh vực:

- **Thị giác máy** (computer vision): bắt chước khả năng nhìn và hiểu của con người. Xử lý ảnh làm phần tiền xử lý và trích đặc trưng, như hai mức đầu ở trên.
- **Nén ảnh và phim**: nén không mất thông tin thì ảnh giải nén giống hệt ảnh gốc; nén có mất thông tin thì đổi chất lượng lấy dung lượng. Chương 7 của khóa học, bắt đầu từ bài [Vì sao nén được ảnh](/#/lesson/xla-43), đi vào chi tiết.
- **Xử lý ảnh viễn thám**: ảnh vệ tinh rất lớn, tới vài chục triệu điểm ảnh, và có nhiều kênh phổ. Sách nêu cảm biến MODIS có vài chục kênh và AVIRIS có tới vài trăm kênh.

## Giáo trình và khóa học

Mục 1.4 (tr.23-24) tóm tắt nội dung giáo trình, và khóa học này đi theo đúng thứ tự đó:

| Phần | Nội dung | Bắt đầu từ bài |
| --- | --- | --- |
| Chương 2 | Mắt người, thu nhận ảnh, lấy mẫu, lượng tử hóa | [Lấy mẫu và độ phân giải](/#/lesson/xla-18) |
| Chương 3 | Biến đổi cường độ xám, hình thái, lược đồ xám | [Cửa sổ trượt: nhân rồi cộng](/#/lesson/xla-21) |
| Chương 4 | Tăng cường và khôi phục ảnh | [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26) |
| Chương 5 | Ảnh màu | [Màu sắc và mô hình RGB](/#/lesson/xla-33) |
| Chương 6 | Trích chọn thông tin: cạnh, phân vùng | [Cạnh và gradient](/#/lesson/xla-39) |
| Chương 7 | Nén ảnh | [Vì sao nén được ảnh](/#/lesson/xla-43) |
| Phụ lục A, B | Công cụ toán học; lập trình | [Đọc thêm: tích chập](/#/lesson/xla-49) |

Sách viết dựa trên nhiều tài liệu, chủ yếu là quyển "Xử lý ảnh số" (Digital Image Processing) của Rafael C. Gonzalez và Richard E. Woods (tr.24).

## Tự kiểm tra

**Câu 1.** Xếp mỗi việc sau vào mức thấp, mức trung hay mức cao: (a) khử nhiễu ảnh chụp đêm; (b) tìm đường biên của một khối u trên ảnh CT; (c) đọc biển số xe thành chuỗi ký tự.

> [!hint] Gợi ý
> Nhìn đầu ra: là một ảnh, là đặc trưng của ảnh, hay là một câu trả lời về nội dung?

> [!solution] Lời giải
> (a) mức thấp: ảnh vào, ảnh ra. (b) mức trung: ra một đường biên, tức đặc trưng. (c) mức cao: ra hiểu biết về nội dung là chuỗi ký tự, dựa trên các vùng ký tự đã tách ở mức trung.

**Câu 2.** Với ảnh 6 × 6 ở trên, nếu đặt ngưỡng 85 thay vì 45 mà không lọc trước, mức trung cho ra gì?

> [!solution] Lời giải
> Chỉ điểm nhiễu 95 vượt ngưỡng 85, vật sáng 80 thì không. Kết quả là một vùng 1 điểm ở hàng 4, cột 5: đúng một vùng, nhưng không phải vật. Ngưỡng phải nằm giữa mức nền và mức của vật, và nên lọc nhiễu trước.

**Câu 3.** Giảng viên hỏi: "Ảnh X-quang có phải là ảnh theo nghĩa của giáo trình không, khi mắt người không nhìn thấy tia X?"

> [!solution] Gợi ý trả lời
> Có. Theo tr.17, ảnh là trung gian để biểu diễn cả thông tin ngoài vùng nhìn thấy: tia X được thu bằng thiết bị phù hợp, lưu dưới dạng số, rồi hiển thị bằng độ sáng mà mắt người xem được. Mọi biến đổi trên dữ liệu số đó đều là xử lý ảnh.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: chương 1, mục 1.1-1.4, tr.17-24.
> - N. Otsu (1979), A threshold selection method from gray-level histograms, IEEE Transactions on Systems, Man, and Cybernetics 9(1).
> - Ảnh đồng xu: Brooklyn Museum Collection, qua bộ dữ liệu của scikit-image, không có hạn chế bản quyền đã biết (xem `public/images/xla/samples/LICENSES.md`).
