---
id: agt-10
title: Đánh giá agent
format: lecture
---

Bạn đọc tin: "Mô hình X đạt 70% trên SWE-bench Verified, vượt mô hình Y". Con số đó đo cái gì? Agent nào, harness nào, chạy mấy lần, trên tập con nào? Bài này giúp bạn đọc những con số như vậy cho đúng, và tự đánh giá một agent cho việc của mình.

## Đánh giá agent khác đánh giá mô hình

Đánh giá một mô hình trả lời câu hỏi trắc nghiệm thì so đáp án. Đánh giá agent khó hơn vì:

- **Có nhiều cách làm đúng.** So từng bước với một lời giải mẫu là chấm sai những cách đúng khác.
- **Kết quả nằm trong môi trường.** File được sửa, đơn hàng được tạo, test qua hay không.
- **Mỗi lần chạy một khác.** Cùng nhiệm vụ, lần này đúng, lần sau sai.
- **Kết quả phụ thuộc cả harness.** Cùng một mô hình, đổi công cụ và cách phản hồi là điểm thay đổi.

Vì vậy các bộ đánh giá agent nghiêm túc chấm theo **trạng thái cuối** của môi trường và chạy **nhiều lần**. SWE-bench áp bản sửa của agent vào kho mã rồi chạy test. τ-bench so cơ sở dữ liệu cuối cuộc trò chuyện với trạng thái đích. Bài [Đánh giá agent bằng trạng thái cuối](/#/lesson/hns-19) đi vào chi tiết và các số đo pass@k, pass^k.

## Đọc một con số benchmark

Khi thấy một tỉ lệ thành công, hỏi năm câu:

1. **Tập nào?** SWE-bench có bản đầy đủ và các tập con như Lite hay Verified. Con số trên các tập khác nhau không so trực tiếp được.
2. **Harness nào?** Nhóm SWE-agent cho thấy cùng mô hình GPT-4 Turbo giải được 11% SWE-bench Lite với shell thô và 18% với bộ công cụ họ thiết kế. Con số là của cả hệ thống, không chỉ của mô hình.
3. **Mấy lần thử?** Được thử nhiều lần rồi chọn lần đúng (pass@k) dễ hơn nhiều so với phải đúng ngay lần đầu.
4. **Tốn bao nhiêu?** Hai hệ thống cùng 70% nhưng một bên tốn gấp mười lần token là hai lựa chọn rất khác.
5. **Ai đo?** Kết quả nhà sản xuất tự báo cáo, trên cấu hình họ chọn, cần được đọc kèm chi tiết cách đo.

## Tự đánh giá cho việc của mình

Benchmark công khai cho biết hướng chung. Để quyết định dùng agent nào cho việc của bạn, cần bộ đánh giá của riêng bạn:

- 20 đến 50 nhiệm vụ đại diện cho việc thật, kể cả vài trường hợp khó và vài trường hợp có bẫy.
- Mỗi nhiệm vụ có cách chấm tự động theo kết quả: file đúng chỗ, số đúng, test qua, không có tác động ngoài ý muốn.
- Chạy mỗi nhiệm vụ vài lần, ghi tỉ lệ thành công, số bước, chi phí, thời gian.
- Đọc tay một số lần chạy hỏng để hiểu nguyên nhân.

> [!warn] Cần lưu ý
> Một bộ đánh giá công khai càng nổi tiếng, càng có nguy cơ dữ liệu của nó đã lọt vào dữ liệu huấn luyện, hoặc hệ thống được tinh chỉnh riêng cho nó. Điểm cao trên benchmark không bảo đảm agent làm tốt việc của bạn.

## Tự kiểm tra

**1.** Hãng A công bố 65% trên SWE-bench Verified, hãng B công bố 40% trên bản SWE-bench đầy đủ. Có kết luận A tốt hơn B được không?

> [!solution] Lời giải
> Không. Hai tập khác nhau, độ khó khác nhau. Còn phải biết harness, số lần thử, ngân sách mỗi lần chạy. Muốn so, cần cùng tập, cùng điều kiện, tốt nhất là do một bên độc lập đo.

**2.** Bạn chạy agent trên 30 nhiệm vụ của mình, mỗi nhiệm vụ một lần, đúng 24. Báo cáo "agent đúng 80%" có vấn đề gì?

> [!solution] Lời giải
> Mỗi nhiệm vụ chỉ chạy một lần nên không biết agent có ổn định không. Một nhiệm vụ đúng lần này có thể sai lần sau. Nên chạy mỗi nhiệm vụ vài lần và báo cả tỉ lệ đúng trung bình lẫn tỉ lệ nhiệm vụ đúng ở mọi lần chạy.

> [!sources]
> - Jimenez và cộng sự, [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770), ICLR 2024.
> - Yao và cộng sự, [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045), 2024.
> - Yang và cộng sự, [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793), NeurIPS 2024.
