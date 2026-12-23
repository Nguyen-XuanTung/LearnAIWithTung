---
id: hns-08
title: Chia nhỏ nhiệm vụ và điều phối workflow
format: lecture
---

Nhiệm vụ doanh thu có thể giao trọn cho một agent: "đây là thư mục, tự làm đi". Nó cũng có thể được chia thành từng bước, mỗi bước giao cho đúng người làm: có bước code làm tốt hơn, có bước cần mô hình. Biết chia và biết giao là phần lớn công việc của người thiết kế harness.

## Chia nhiệm vụ mẫu thành từng bước

```pipeline
Tìm file | code: lọc tên có 2026-11
Đọc và cộng | code: đọc CSV, kiểm tra cột, cộng
*Xử lý bất thường | mô hình: cột lạ, file lỗi, dữ liệu mâu thuẫn
Viết nhận xét | mô hình: vài câu về số liệu
Ghi và kiểm tra | code: ghi đúng chỗ, tính lại tổng
caption: Một cách chia: phần chắc chắn cho code, phần cần phán đoán cho mô hình.
```

Lọc file theo tháng là một biểu thức chính quy, cộng tiền là một dòng pandas. Những bước đó, code làm đúng mọi lần, nhanh và không tốn token. Mô hình được dùng ở chỗ code khó viết trước: một file có cột tên `doanh_thu` thay vì `so_tien`, một file có dòng ghi chú lạ, hay viết vài câu nhận xét dễ đọc.

Nếu chia như vậy, lỗi đọc nhầm file tháng 10 trong bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02) không thể xảy ra, vì bước lọc file không để mô hình quyết định.

## Năm mẫu workflow hay gặp

Anthropic tổng kết năm cách ghép lời gọi mô hình mà họ thấy hiệu quả trong thực tế. Đường đi do code quyết định, mô hình làm từng bước:

- **Chuỗi (prompt chaining):** đầu ra bước này là đầu vào bước sau, có thể kiểm tra ở giữa. Ví dụ: viết dàn ý, kiểm tra dàn ý, rồi viết bài.
- **Rẽ nhánh (routing):** phân loại đầu vào rồi chuyển tới đúng xử lý. Ví dụ: câu hỏi về học phí và câu hỏi về lịch thi đi hai prompt khác nhau.
- **Song song (parallelization):** chạy nhiều lời gọi cùng lúc rồi gộp. Ví dụ: đọc ba file chi nhánh cùng lúc.
- **Điều phối và thợ (orchestrator-workers):** một mô hình chia việc động, các lời gọi khác làm từng phần. Ví dụ: sửa một lỗi cần đụng tới những file chưa biết trước.
- **Đánh giá và sửa (evaluator-optimizer):** một lời gọi làm, một lời gọi chấm, lặp tới khi đạt. Ví dụ: viết báo cáo, chấm theo tiêu chí, sửa.

Agent là mức cao hơn nữa: mô hình tự quyết toàn bộ đường đi. Ranh giới giữa workflow và agent được bàn ở bài [Workflow hay agent](/#/lesson/agt-06).

## Ai lập kế hoạch

Có ba cách, và harness thật thường trộn chúng:

- **Kế hoạch trong code.** Người thiết kế viết sẵn các bước như ở trên. Dễ kiểm soát, dễ kiểm tra, nhưng chỉ dùng được cho nhiệm vụ có hình dạng biết trước.
- **Mô hình lập kế hoạch rồi làm.** Mô hình viết danh sách việc, harness lưu danh sách đó thành trạng thái, mô hình làm và đánh dấu từng việc. Khi gặp bất ngờ, mô hình sửa kế hoạch.
- **Vừa nghĩ vừa làm.** Mô hình không viết kế hoạch đầy đủ, mỗi lượt chỉ quyết một bước dựa trên quan sát mới nhất. Đây là kiểu ReAct, hợp với nhiệm vụ mà bước sau phụ thuộc rất nhiều vào kết quả bước trước.

Nếu mô hình lập kế hoạch, harness nên giữ kế hoạch như một trạng thái có cấu trúc, đúng như file tiến độ trong bài [Working memory và persistent state](/#/lesson/hns-07), chứ không để nó trôi trong lịch sử hội thoại.

## Thứ tự và song song

Khi đã chia, vẽ ra bước nào phụ thuộc bước nào. Đọc ba file chi nhánh không phụ thuộc nhau, chạy song song được. Cộng tổng phải chờ cả ba; ghi báo cáo phải chờ tổng.

Tính tay, giả sử mỗi lần đọc mất 2 giây. Lần lượt: $3 \times 2 = 6$ giây; song song: khoảng 2 giây. Nhưng trong lần chạy mẫu, lần đọc TP.HCM đầu tiên hết 10 giây chờ, harness đợi 1 giây rồi đọc lại.

![Lần lượt mất 17 giây; song song thì Hà Nội và Đà Nẵng xong sau 2 giây nhưng TP.HCM mất 13 giây](/images/fig/harness/parallel-reads.png "Đọc ba file lần lượt và song song khi lần đọc TP.HCM đầu tiên hết chờ. Thời gian hết chờ và chờ thử lại theo mô phỏng; 2 giây mỗi lần đọc là giả định.")

Lần lượt: $2 + 2 + 10 + 1 + 2 = 17$ giây. Song song: phải chờ nhánh chậm nhất, $10 + 1 + 2 = 13$ giây. Song song chỉ rút ngắn tới độ dài của nhánh chậm nhất, nên giới hạn thời gian chờ của từng công cụ quan trọng không kém.

> [!warn] Cần lưu ý
> - Chia quá nhỏ cũng hại: mỗi bước một lần gọi mô hình là thêm độ trễ, thêm chi phí, và các bước mất ngữ cảnh của nhau. Gộp những bước luôn đi cùng nhau.
> - Chia quá thô thì quay về một prompt khổng lồ, khó biết hỏng ở đâu.
> - Mỗi chỗ nối giữa hai bước là một chỗ nên kiểm tra: đầu ra bước trước có đúng định dạng bước sau cần không.

## Tự kiểm tra

**1.** Trong nhiệm vụ mẫu, những bước nào bạn giao cho code, bước nào cho mô hình? Vì sao?

> [!solution] Lời giải
> Code: tìm file theo tên, đọc CSV, cộng tiền, ghi file đúng đường dẫn, tính lại tổng để kiểm tra. Đây là việc có quy tắc rõ, code làm chắc chắn và rẻ. Mô hình: xử lý file có cấu trúc lạ, quyết định khi dữ liệu mâu thuẫn, viết phần nhận xét bằng lời. Đây là việc cần hiểu ngữ cảnh và khó viết trước thành quy tắc.

**2.** Xếp mỗi hệ thống vào một mẫu workflow: (a) dịch một tài liệu rồi cho một lời gọi khác soát lỗi thuật ngữ, sửa tới khi không còn lỗi; (b) chatbot tuyển sinh chuyển câu hỏi về học bổng sang một prompt có sẵn quy chế học bổng; (c) tóm tắt 30 chương sách cùng lúc rồi gộp.

> [!solution] Lời giải
> (a) Đánh giá và sửa. (b) Rẽ nhánh. (c) Song song, cụ thể là chia phần rồi gộp.

**3.** Mô hình cộng được 28,5 + 13,5 + 37,95. Vậy tại sao vẫn nên để code cộng?

> [!solution] Lời giải
> Với ba số thì mô hình thường cộng đúng, nhưng không phải luôn luôn, nhất là khi có hàng trăm dòng số dài. Code cộng đúng mọi lần, kiểm tra được, và không tốn token. Giao cho mô hình việc nó giỏi hơn code, không giao việc code đã làm hoàn hảo.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Yao và cộng sự, [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR 2023.
