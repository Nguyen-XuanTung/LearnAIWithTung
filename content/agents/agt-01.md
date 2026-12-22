---
id: agt-01
title: AI Agent là gì
format: lecture
---

Thử so sánh hai việc. Bạn hỏi một chatbot "Viết giúp mình hàm sắp xếp nổi bọt bằng Python", nó trả về một đoạn code, xong. Bạn bảo Claude Code "Test `test_report.py` đang lỗi, sửa giúp mình", nó chạy test, đọc thông báo lỗi, mở hai file, sửa một dòng, chạy lại test, thấy còn lỗi khác, sửa tiếp, rồi mới báo xong.

Ở việc thứ nhất, bạn biết trước sẽ có đúng một bước. Ở việc thứ hai, không ai biết trước cần bao nhiêu bước và bước nào. Hệ thống tự nhìn kết quả rồi quyết định làm gì tiếp. Hệ thống kiểu thứ hai là **agent**.

## Ba thứ làm nên một agent

Không có định nghĩa chung cho mọi tài liệu, nhưng phần lớn đồng ý ở ba điểm:

- **Mục tiêu**, không phải câu lệnh từng bước. Bạn nói "sửa test cho qua", không nói "mở file A, sửa dòng 12".
- **Công cụ để hành động**: đọc file, chạy lệnh, tìm trên web, gọi API. Không có công cụ thì mô hình chỉ viết ra chữ, không thay đổi được gì.
- **Vòng lặp có quan sát**: làm một bước, xem kết quả, quyết định bước tiếp theo, cho tới khi đạt mục tiêu hoặc phải dừng.

```pipeline
Mục tiêu | việc cần xong
Quan sát | đọc trạng thái, kết quả bước trước
*Quyết định | mô hình chọn bước tiếp
Hành động | gọi công cụ
loop: lặp lại cho tới khi xong hoặc chạm giới hạn
caption: Hình dạng chung của một agent. Phần quyết định do mô hình làm.
```

Anthropic dùng một cách phân biệt dễ áp dụng: trong **workflow**, đường đi do lập trình viên viết sẵn bằng code, mô hình chỉ làm từng bước được giao. Trong **agent**, mô hình tự quyết đường đi và tự chọn công cụ. Câu hỏi để phân loại một hệ thống vì vậy rất đơn giản: *ai quyết định bước tiếp theo?*

## Một thang đo, không phải có hoặc không

- **Một lần gọi mô hình.** Không có bước tiếp. Ví dụ: dịch một đoạn văn, tóm tắt một file PDF.
- **Workflow.** Code viết sẵn quyết định bước tiếp. Ví dụ: email đến, mô hình phân loại, code chuyển cho đúng phòng.
- **Agent.** Mô hình quyết định bước tiếp. Ví dụ: Claude Code sửa test, Codex làm một nhiệm vụ trên kho mã.

Nhiều sản phẩm nằm ở giữa: một workflow có một bước để mô hình tự xoay xở, hoặc một agent bị giới hạn chỉ được gọi vài công cụ. Gọi tên chính xác không quan trọng bằng việc biết chỗ nào trong hệ thống mô hình được tự quyết.

## Vì sao cần agent

Hãy nhìn nhiệm vụ mẫu của khóa: *tổng hợp doanh thu tháng 11 của các chi nhánh từ thư mục `data/`, viết báo cáo, lưu vào `reports/`*. Nếu bạn biết trước thư mục có đúng ba file với tên cố định, một script Python 20 dòng làm tốt hơn mọi agent.

Nhưng giả sử bạn không biết trước. Thư mục có bốn file, trong đó một file là của tháng 10. Một file có cột tiền đặt tên khác. Một file đọc lần đầu bị lỗi mạng. Một agent tốt sẽ liệt kê thư mục, đọc tên file, nhận ra file tháng 10 không thuộc nhiệm vụ, xử lý cột lạ, thử đọc lại file lỗi, rồi mới viết báo cáo. Không ai phải viết trước nhánh `if` cho từng tình huống đó. Đó là giá trị của agent: xử lý những nhiệm vụ mà các bước phụ thuộc vào thứ chỉ thấy được khi đang làm.

## Cái giá phải trả

Mỗi vòng là một lần gọi mô hình, nên agent chậm hơn và tốn hơn một lần gọi. Khó đoán trước hơn: chạy hai lần có thể đi hai đường khác nhau. Và lỗi cộng dồn qua các bước.

Tính thử với một giả định đơn giản: mỗi bước đúng với xác suất 95%, các bước độc lập với nhau. Một nhiệm vụ 10 bước thì xác suất đúng cả 10 bước là

$$
0{,}95^{10} \approx 0{,}60
$$

Chỉ khoảng 60%.

![Hai đường xác suất cả chuỗi đúng giảm theo số bước; ở 10 bước là 0,90 với 99% mỗi bước và 0,60 với 95% mỗi bước](/images/fig/app/chain-success.png "Xác suất cả chuỗi đúng nếu mỗi bước đúng 99% hoặc 95%, độc lập, không kiểm tra lại. Vạch đứng là 10 lượt gọi mô hình của agent làm báo cáo doanh thu trong mô phỏng của khóa Harness.")

Thực tế không đơn giản như vậy, vì agent tốt có thể phát hiện và sửa lỗi của chính nó ở bước sau. Nhưng phép tính cho thấy vì sao nhiệm vụ càng dài càng cần phần mềm bao quanh biết kiểm tra, thử lại và dừng đúng lúc. Phần mềm đó là harness, chủ đề của khóa Agent Harness, bắt đầu từ bài [Model, agent, harness và những thứ hay bị gọi lẫn](/#/lesson/hns-01).

> [!warn] Cần lưu ý
> Chữ "agent" đang được dùng rất rộng trong quảng cáo. Một chatbot gắn thêm nút "tìm trên web" chưa chắc là agent. Khi đọc giới thiệu một sản phẩm, hãy hỏi: nó có tự làm nhiều bước không, có hành động thật trên môi trường không, và ai quyết định khi nào dừng?

## Gặp agent ở đâu

- Trợ lý lập trình: Claude Code, Codex, phần agent trong Antigravity hay Cursor. Môi trường của chúng là kho mã và terminal.
- Các tính năng nghiên cứu sâu (deep research) trong ChatGPT, Gemini hay Claude: tự tìm, đọc nhiều trang rồi viết báo cáo.
- Agent dùng trình duyệt hoặc máy tính: nhìn màn hình, bấm, gõ.
- Agent trong doanh nghiệp: xử lý yêu cầu hỗ trợ, tra cứu nhiều hệ thống nội bộ rồi trả lời.

Bài [Agent loop](/#/lesson/agt-02) đi vào bên trong vòng lặp, từng bước một. Còn câu hỏi khi nào nên dùng workflow thay cho agent có cả một bài riêng, [Workflow hay agent](/#/lesson/agt-06).

## Tự kiểm tra

**1.** Phân loại ba hệ thống sau thành một lần gọi, workflow hoặc agent: (a) trang web nhận file PDF, gọi mô hình một lần để tóm tắt; (b) hệ thống nhận đơn khiếu nại, mô hình đọc và gắn nhãn mức độ, code gửi đơn mức cao cho quản lý; (c) trợ lý được giao "tìm ba bài báo mới nhất về chủ đề X và tóm tắt", tự tìm, tự đọc, tự quyết khi nào đủ.

> [!solution] Lời giải
> (a) Một lần gọi. (b) Workflow: mô hình chỉ làm một bước gắn nhãn, đường đi tiếp theo do code quyết định. (c) Agent: mô hình tự quyết tìm gì, đọc bài nào và khi nào dừng.

**2.** Với giả định mỗi bước đúng 90% và các bước độc lập, một nhiệm vụ 5 bước có xác suất đúng toàn bộ là bao nhiêu? Nếu harness có thêm một bước kiểm tra cuối phát hiện được lỗi và cho làm lại, điều gì thay đổi?

> [!solution] Lời giải
> $0{,}9^5 \approx 0{,}59$, tức khoảng 59%. Bước kiểm tra không làm từng bước đúng hơn, nhưng biến một phần các lần sai thành lần làm lại thay vì giao kết quả sai cho người dùng. Đổi lại, chạy lâu hơn và tốn hơn.

**3.** Vẫn nhiệm vụ 10 bước, mỗi bước đúng 95%. Harness chia nó thành hai nửa 5 bước; cuối mỗi nửa có một bước kiểm tra phát hiện được mọi lỗi và cho làm lại nửa đó tối đa một lần. Xác suất xong đúng cả nhiệm vụ là bao nhiêu?

> [!solution] Lời giải
> Một nửa đúng ngay lần đầu: $0{,}95^5 \approx 0{,}774$, sai $0{,}226$. Sai cả hai lần: $0{,}226^2 \approx 0{,}051$, nên mỗi nửa xong đúng với xác suất khoảng $0{,}949$. Cả hai nửa: $0{,}949^2 \approx 0{,}90$, tăng từ 0,60 lên 0,90. Cái giá là có lúc phải làm lại 5 bước, và giả định bước kiểm tra bắt được mọi lỗi là lạc quan.

**3.** Một bạn nói "Hệ thống của mình gọi GPT 4 lần liên tiếp theo thứ tự cố định nên là agent". Bạn đồng ý không?

> [!solution] Lời giải
> Không. Gọi mô hình nhiều lần theo thứ tự cố định là workflow (một chuỗi prompt nối tiếp). Nó thành agent khi mô hình tự quyết bước tiếp theo dựa vào kết quả đang thấy. Workflow như vậy không kém hơn: với nhiệm vụ có các bước cố định, workflow thường rẻ hơn và dễ kiểm soát hơn.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Yao và cộng sự, [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR 2023.
