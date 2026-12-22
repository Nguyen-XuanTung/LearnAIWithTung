---
id: llm-10
title: Temperature và sampling
format: lecture
---

Hỏi chatbot cùng một câu hai lần, bạn nhận hai câu trả lời khác nhau. Không phải lỗi: ở mỗi bước, mô hình có một danh sách xác suất cho token tiếp theo, và ứng dụng **bốc thăm** theo danh sách đó. Cách bốc thăm, gọi là sampling, có vài núm điều chỉnh. Hai núm phổ biến nhất là **temperature** và **top-p**.

```figure
/images/fig/llm/temperature.png
caption: Cùng một danh sách xác suất cho từ sau "tôi học", ở ba mức temperature. T thấp làm cột cao càng cao; T cao kéo các cột về gần nhau, từ hiếm được bốc thường hơn.
```

## Temperature: làm nhọn hoặc làm phẳng

Quay lại mô hình đồ chơi trong bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02). Sau "hôm nay tôi học", mô hình đếm được các từ tiếp theo: ai 5 lần, python 3, toán 2, bơi 1, tiếng 1, tổng 12. Xác suất ban đầu là $5/12, 3/12, 2/12, 1/12, 1/12$.

Temperature $T$ biến đổi xác suất theo công thức: nâng mỗi xác suất lên lũy thừa $1/T$, rồi chia cho tổng để cộng lại bằng 1.

$$
p_i' = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}}
$$

Tính tay với $T = 0{,}5$, tức lũy thừa 2. Vì các xác suất cùng mẫu số 12, chỉ cần bình phương số đếm: $25, 9, 4, 1, 1$, tổng 40. "ai" thành $25/40 = 62{,}5\%$, "bơi" chỉ còn $1/40 = 2{,}5\%$, đúng như hàng trên cùng của hình.

Với $T = 2$, lũy thừa là $1/2$, tức căn bậc hai của số đếm: $\sqrt{5} \approx 2{,}236$ và tiếp tục như vậy, "ai" còn 30,3%. Với $T = 0$, ứng dụng luôn lấy token cao nhất.

## Top-p: cắt bỏ phần đuôi

Top-p (nucleus sampling, Holtzman và cộng sự, 2020) giữ lại nhóm token cao nhất có tổng xác suất vừa đạt $p$, bỏ phần còn lại, rồi chia lại cho cộng bằng 1.

```figure
/images/fig/llm/top-p.png
caption: Top-p bằng 0,5. "ai" có 41,7%, chưa đủ; thêm "python" được 66,7%, đủ. Ba token còn lại bị bỏ, hai token giữ lại được chia lại thành 62,5% và 37,5%.
```

Khác với temperature, top-p không đổi thứ hạng mà cắt hẳn phần đuôi: các token hiếm như "bơi" không bao giờ được chọn.

## Thử 20 lần

Kéo hai thanh trượt, rồi cho mô hình viết tiếp 20 lần với cùng cài đặt:

```sim
next-token controls
```

Kết quả với câu mở đầu "hôm nay tôi học":

| Cài đặt | Số câu khác nhau trong 20 lần |
|---|---|
| $T = 0$ | 1 |
| $T = 1$, top-p 0,5 | 4 |
| $T = 0{,}5$ | 11 |
| $T = 1$ | 12 |

Với $T = 0$, cả 20 lần đều ra "hôm nay tôi học ai vì ai rất thú vị.", một câu ngớ ngẩn nhưng ổn định. Vì sao vẫn có 11 câu khác nhau ở $T = 0{,}5$ dù "ai" đã chiếm 62,5%? Mỗi câu gồm nhiều bước bốc thăm, chỉ cần một bước lệch là cả câu khác đi.

## Chọn cài đặt nào

- **Trích xuất dữ liệu, phân loại, trả lời theo tài liệu:** temperature thấp, để kết quả ổn định.
- **Viết sáng tạo, nghĩ ý tưởng:** temperature vừa hoặc cao hơn một chút.
- **Đừng chỉnh cả hai núm cùng lúc** nếu không cần. Nhiều tài liệu khuyên chỉ chỉnh một trong hai.

> [!warn] Cần lưu ý
> - Temperature 0 không làm mô hình đúng hơn. Nó chỉ làm mô hình lặp lại cùng một câu trả lời, kể cả khi câu đó sai. Xem [Hallucination](/#/lesson/llm-13).
> - Temperature 0 cũng chưa chắc cho kết quả giống hệt mọi lần gọi API. Cách máy chủ gom và tính toán các yêu cầu có thể tạo ra khác biệt nhỏ.
> - Một số mô hình, nhất là mô hình suy luận, không cho chỉnh các núm này hoặc giới hạn khoảng giá trị. Xem tài liệu API của mô hình bạn dùng.

## Tự kiểm tra

**1.** Với số đếm ai 5, python 3, toán 2, bơi 1, tiếng 1 và top-p bằng 0,8, những token nào còn lại và xác suất mới là bao nhiêu?

> [!solution] Lời giải
> Cộng dần: ai 41,7%, thêm python thành 66,7%, thêm toán thành 83,3%, vượt 80%. Còn ai, python, toán với số đếm 5, 3, 2, tổng 10. Xác suất mới: 50%, 30%, 20%.

**2.** Ứng dụng trích số tiền từ hóa đơn chạy với temperature 1 và đôi khi trả về số khác nhau cho cùng một hóa đơn. Bạn sửa gì trước?

> [!solution] Lời giải
> Hạ temperature về 0 hoặc gần 0 để kết quả ổn định, và dùng đầu ra có cấu trúc theo schema, xem [Structured output và JSON Schema](/#/lesson/app-04). Sau đó kiểm tra lại bằng code: tổng các dòng có khớp tổng hóa đơn không.

> [!sources]
> - Holtzman và cộng sự, [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), ICLR 2020.
> - Jurafsky và Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chương về mô hình ngôn ngữ lớn, phần sampling.
