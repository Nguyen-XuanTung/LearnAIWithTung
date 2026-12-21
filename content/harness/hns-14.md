---
id: hns-14
title: Retry, timeout và khôi phục lỗi
format: lecture
---

Trong nhiệm vụ mẫu, lần đầu đọc file TP.HCM bị hết thời gian chờ. Harness thô gửi về chữ `Error`, mô hình bỏ qua cả chi nhánh. Harness đầy đủ chờ một giây rồi tự đọc lại, mô hình thậm chí không biết đã có lỗi. Cùng một lỗi, hai kết quả rất khác nhau. Bài này nói về cách harness xử lý lỗi: phân loại, thử lại đúng cách, và làm gì khi thử lại không giúp được.

## Phân loại lỗi trước khi xử lý

| Loại | Ví dụ | Xử lý |
|---|---|---|
| Tạm thời | hết thời gian chờ, mạng chập chờn, dịch vụ báo quá tải (HTTP 429, 503) | thử lại sau một lúc |
| Vĩnh viễn | file không tồn tại (404), tham số sai (400), không có quyền | không thử lại y hệt, báo rõ cho mô hình |
| Lỗi của mô hình | gọi công cụ không có, JSON hỏng, thiếu tham số | trả lỗi kèm gợi ý để mô hình sửa |
| Môi trường hỏng | đầy ổ đĩa, mất khóa API | dừng, báo người |

Thử lại một lỗi vĩnh viễn chỉ tốn thời gian. Không thử lại một lỗi tạm thời là bỏ phí một kết quả lẽ ra có được, như lần chạy thô bỏ mất TP.HCM.

## Timeout ở mọi nơi

Mọi lời gọi công cụ và mọi lời gọi mô hình đều cần giới hạn thời gian. Không có giới hạn, một công cụ treo làm cả agent treo theo, không lỗi, không log, chỉ im lặng. Ngoài timeout cho từng lời gọi, cần thêm một giới hạn thời gian cho cả lần chạy, xem [Ngân sách bước, token và chi phí](/#/lesson/hns-15).

## Thử lại thế nào cho đúng

Cách ngây thơ là lỗi thì thử lại ngay. Vấn đề xuất hiện khi nhiều agent cùng gọi một dịch vụ đang quá tải. Tất cả cùng lỗi, cùng thử lại ngay, dịch vụ càng quá tải hơn.

Cách chuẩn là **lùi theo hàm mũ (exponential backoff)**: lần thử thứ $k$ chờ khoảng $0{,}5 \cdot 2^{k-1}$ giây, tức 0,5, 1, 2, 4 giây, có mức trần. Thêm **độ lệch ngẫu nhiên (jitter)**: mỗi bên chờ một khoảng ngẫu nhiên quanh mức đó, để các bên không cùng quay lại một lúc.

Mô phỏng dưới đây có 40 agent cùng gọi một dịch vụ. Dịch vụ sập hoàn toàn trong 3 giây đầu, sau đó mỗi nửa giây phục vụ được 10 yêu cầu. Mỗi agent thử tối đa 6 lần.

```sim
retry-strategies
```

Kết quả trong 15 giây đầu:

| Chiến lược | Tổng yêu cầu | Thành công | Ghi chú |
|---|---|---|---|
| Không thử lại | 40 | 0 | bỏ cuộc ngay |
| Thử lại ngay | 240 | 0 | dùng hết 6 lần trong lúc dịch vụ còn sập |
| Lùi theo hàm mũ | 190 | 20 | các agent quay lại thành từng đợt dồn cùng một lúc |
| Lùi có độ lệch ngẫu nhiên | 165 | 40 | xong hết lúc 10,5 giây, đợt lớn nhất sau đợt đầu là 31 |

Lùi theo hàm mũ không có độ lệch vẫn tạo ra những đợt dồn cục, vì cả 40 agent tính ra cùng một thời gian chờ. Độ lệch ngẫu nhiên trải chúng ra, dịch vụ phục vụ đều đặn hơn.

## Thử lại ở đâu

- **Lỗi công cụ tạm thời**: thử lại trong bộ điều phối. Mô hình không cần biết, context không bị thêm những dòng lỗi vô ích.
- **Lỗi API của mô hình** (quá tải, giới hạn tần suất): thử lại trong lớp gọi mô hình. Nếu API trả về thời gian nên chờ (header `Retry-After`), làm theo con số đó.
- **Hết số lần thử**: lúc này mới báo cho mô hình, bằng một lỗi rõ nghĩa như trong bài [Tool registry, dispatcher và tool result](/#/lesson/hns-04).

Chỉ tự thử lại những thao tác lũy đẳng. Đọc file thì thử bao nhiêu lần cũng được. Gửi email bị hết thời gian chờ thì có thể email đã đi rồi, xem [Checkpoint và resume](/#/lesson/hns-13).

## Khi thử lại không đủ

- **Phương án dự phòng (fallback)**: dùng mô hình khác, nhà cung cấp khác, hoặc kết quả đã lưu trước đó.
- **Ngắt mạch (circuit breaker)**: một dịch vụ lỗi liên tục thì tạm ngừng gọi nó một thời gian, báo ngay thay vì để mỗi lời gọi đều chờ hết timeout.
- **Chuyển cho mô hình**: để mô hình chọn cách khác, ví dụ đọc bản sao lưu của file.
- **Dừng có kết quả một phần**: báo rõ đã làm được gì, thiếu gì, vì sao. Báo cáo có ghi "thiếu TP.HCM do không đọc được file" tốt hơn nhiều so với báo cáo âm thầm thiếu một chi nhánh.

## Tự kiểm tra

**1.** Xếp loại và nêu cách xử lý: (a) HTTP 429 từ API mô hình; (b) `read_csv` báo không có file; (c) mô hình gọi `read_csv` mà thiếu tham số `path`; (d) HTTP 503 từ dịch vụ lưu trữ.

> [!solution] Lời giải
> (a) Tạm thời: chờ theo `Retry-After` nếu có, không thì lùi theo hàm mũ có độ lệch. (b) Vĩnh viễn: không thử lại, báo mô hình kèm danh sách file có thật. (c) Lỗi của mô hình: trả lỗi nói rõ thiếu `path` và đưa ví dụ. (d) Tạm thời: thử lại có lùi và độ lệch, hết số lần thì báo rõ.

**2.** Trong mô phỏng, vì sao "Lùi theo hàm mũ" chỉ được 20 trên 40 trong 15 giây, dù tổng số yêu cầu ít hơn "Thử lại ngay"?

> [!solution] Lời giải
> Cả 40 agent tính ra cùng một thời gian chờ nên quay lại cùng lúc. Khi dịch vụ đã sống lại, mỗi đợt 40 yêu cầu chỉ được phục vụ 10, số còn lại lại chờ một khoảng dài gấp đôi. Thời gian chờ tăng nhanh tới mức đợt thứ sáu rơi ra ngoài 15 giây. Độ lệch ngẫu nhiên tránh các đợt dồn cục này.

**3.** `send_email` bị hết thời gian chờ sau 30 giây. Harness có nên tự thử lại không?

> [!solution] Lời giải
> Không nên tự thử lại mù quáng. Hết thời gian chờ không có nghĩa là email chưa đi. Harness nên kiểm tra trạng thái phía hệ thống email nếu được, dùng mã chống trùng nếu hệ thống hỗ trợ, hoặc dừng và hỏi người.

> [!sources]
> - Marc Brooker, AWS Architecture Blog, [Exponential Backoff And Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/), 2015.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
