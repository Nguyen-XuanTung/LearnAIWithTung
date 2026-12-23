---
id: hns-15
title: Ngân sách bước, token và chi phí
format: lecture
---

Một agent đọc file, gặp lỗi, thử lại với y hệt tham số, lại gặp lỗi, lại thử. Không ai đặt giới hạn. Sáng hôm sau bạn thấy 300 lượt gọi mô hình trong nhật ký và một hóa đơn API không nhỏ. Ngân sách là cầu dao của cả lần chạy: dù mọi thứ khác hỏng, nó vẫn bảo đảm agent dừng lại.

## Những thứ cần giới hạn

- **Số lượt gọi mô hình** (số bước). Giới hạn dễ hiểu nhất, chặn được vòng lặp vô hạn.
- **Số lần gọi công cụ**, tính riêng từng công cụ đắt hoặc nguy hiểm.
- **Token** vào và ra.
- **Tiền**, tính từ token và bảng giá.
- **Thời gian thực** của cả lần chạy.
- **Ngân sách cho agent con**, để một agent con không tiêu hết phần của cả nhóm, xem [Điều phối nhiều agent](/#/lesson/hns-09).

## Tính chi phí bằng tay

Trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02), harness đầy đủ dùng 10 lượt, tổng cộng 28.480 token vào và 600 token ra. Mô phỏng giả định giá 3 USD cho mỗi triệu token vào và 15 USD cho mỗi triệu token ra. Đây chỉ là giá giả định để tính, giá thật của từng mô hình thay đổi theo thời gian.

$$
\begin{aligned}
&28.480 \times \frac{3}{1.000.000} + 600 \times \frac{15}{1.000.000} \\
&\approx 0{,}0854 + 0{,}0090 = 0{,}0944 \text{ USD}
\end{aligned}
$$

Chưa tới 10 xu một lần. Chạy 1.000 lần mỗi ngày thì khoảng 94 USD mỗi ngày. Để ý: token ra đắt gấp 5 lần mỗi token, nhưng 90% tiền lại nằm ở token vào.

## Vì sao token vào tăng nhanh

Mỗi lượt gửi lại toàn bộ lịch sử, như đã nói trong bài [Lắp prompt](/#/lesson/hns-05). Giả sử phần cố định là $b$ token và mỗi lượt thêm $a$ token vào lịch sử. Lượt thứ $i$ gửi $b + a(i-1)$ token, nên sau $n$ lượt tổng token vào là

$$
T(n) = n \cdot b + a \cdot \frac{n(n-1)}{2}
$$

Với $b = 1.500$ và $a = 300$: $T(10) = 15.000 + 13.500 = 28.500$, gần với con số của mô phỏng. Còn $T(30) = 45.000 + 130.500 = 175.500$. Số lượt tăng gấp 3, token vào tăng hơn 6 lần.

![Tổng token gửi vào theo số lượt: 10 điểm của mô phỏng nằm sát đường công thức, đường công thức cong lên tới 175.500 ở lượt 30](/images/fig/harness/tokens-growth.png "Tổng token gửi vào sau n lượt. Mười điểm của lần chạy đầy đủ trong mô phỏng nằm sát đường công thức với b = 1.500 và a = 300; phần từ lượt 11 tới 30 là công thức kéo dài, không phải mô phỏng.")

Đây là lý do nhiệm vụ dài cần lưu đệm prompt, kết quả công cụ gọn và nén context, xem [Context và compaction](/#/lesson/hns-06).

## Chọn giới hạn bao nhiêu

Chạy nhiệm vụ nhiều lần, xem những lần thành công thường dùng bao nhiêu lượt. Nếu đa số xong trong khoảng 10 lượt, giới hạn 20 đến 30 lượt cho dư địa mà vẫn chặn được vòng lặp hỏng. Giới hạn quá chặt cũng gây hại: agent bị cắt ngay trước khi xong.

Thử trong mô phỏng: kéo "Giới hạn lượt gọi mô hình" về 6 với harness đầy đủ. Agent đọc xong cả bốn file. Lượt 6 nó ghi báo cáo vào `bao_cao.md`, bị chặn vì nằm ngoài `reports/`, và không còn lượt nào để ghi lại đúng chỗ. Kết quả: không có báo cáo nào, dù mọi dữ liệu cần thiết đã có trong tay.

## Khi chạm giới hạn

Harness tốt không đợi tới lượt cuối mới phản ứng:

- **Báo trước.** Khi còn vài lượt, chèn nhắc nhở vào prompt: "Còn 2 lượt. Hãy ghi kết quả hiện có vào `reports/` và ghi rõ phần còn thiếu."
- **Dừng có trật tự.** Lưu checkpoint để có thể chạy tiếp nếu người dùng cho thêm ngân sách, xem [Checkpoint và resume](/#/lesson/hns-13).
- **Báo cáo trung thực.** Lý do dừng là "hết ngân sách", không phải "xong". Kèm những gì đã làm và chưa làm.

> [!note] Giảm chi phí mà không giảm chất lượng
> Lưu đệm prompt cho phần cố định. Kết quả công cụ gọn. Để code làm phần tính toán chắc chắn. Dùng mô hình nhỏ hơn cho những bước đơn giản như phân loại, xem [Model routing](/#/lesson/app-12). Và đừng dùng agent cho việc mà một lần gọi mô hình đã làm được.

## Tự kiểm tra

**1.** Với giá giả định 3 USD mỗi triệu token vào và 15 USD mỗi triệu token ra, một lần chạy dùng 50.000 token vào và 2.000 token ra tốn bao nhiêu?

> [!solution] Lời giải
> $50.000 \times 3 / 1.000.000 = 0{,}15$ USD cho token vào, $2.000 \times 15 / 1.000.000 = 0{,}03$ USD cho token ra. Tổng 0,18 USD.

**2.** Với $b = 1.500$ và $a = 300$, nếu cắt được mỗi kết quả công cụ để $a$ giảm còn 150, tổng token vào sau 30 lượt còn bao nhiêu?

> [!solution] Lời giải
> $T(30) = 30 \times 1.500 + 150 \times 435 = 45.000 + 65.250 = 110.250$ token, giảm từ 175.500. Phần tiết kiệm đến hoàn toàn từ số hạng tăng theo bình phương.

**3.** Trong mô phỏng với giới hạn 6 lượt, agent đã đọc đủ dữ liệu nhưng không ghi được báo cáo. Một harness tốt hơn nên làm gì ở lượt 5?

> [!solution] Lời giải
> Nhắc mô hình rằng chỉ còn ít lượt và cần ghi kết quả ngay. Khi hết lượt, lưu checkpoint và báo lý do dừng là hết ngân sách, kèm số liệu đã có, để người dùng quyết định cho thêm lượt hay dùng kết quả một phần.

**4.** Một lần chạy 30 lượt với $b = 1.500$, $a = 300$ dùng 175.500 token vào. Theo giá giả định 3 USD mỗi triệu token vào, phần token vào tốn bao nhiêu, và gấp mấy lần phần token vào của lần chạy 10 lượt trong mô phỏng?

> [!solution] Lời giải
> $175.500 \times 3 / 1.000.000 \approx 0{,}53$ USD. Lần chạy 10 lượt tốn khoảng 0,0854 USD cho token vào, nên gấp khoảng 0,53 / 0,0854 ≈ 6,2 lần, đúng bằng tỉ lệ token 175.500 / 28.480.

> [!sources]
> - Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system), 13/6/2025.
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 9/2025.
