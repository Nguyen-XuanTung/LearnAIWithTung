---
id: hns-18
title: Verifier
format: lecture
---

"Đã xong" là một câu do mô hình viết ra, không phải một sự thật về môi trường. Ở lượt 8 của lần chạy với harness đầy đủ, mô hình báo đã ghi xong báo cáo doanh thu tháng 11. Nhìn vào file thật thì thấy khác:

```figure
/images/fig/harness/verify-claim.png
caption: Báo cáo ghi tổng 110,95 triệu đồng. Bộ kiểm tra tự cộng lại các file tháng 11 được 79,95 triệu. Phần lệch 31 triệu nằm cả ở Hà Nội, đúng bằng file tháng 10 mà mô hình đã cộng nhầm.
```

**Bộ kiểm tra** (verifier) là phần harness chạy trước khi chấp nhận rằng nhiệm vụ đã xong. Nó nhìn vào kết quả thật, và nếu thấy vấn đề thì gửi lại cho mô hình để sửa.

## Vòng kiểm tra và sửa

```pipeline
Mô hình báo xong | lượt 8
Chạy verify | tự tính lại từ file tháng 11
*Có vấn đề | tổng 110,95 khác 79,95
Gửi lại cho mô hình | sai gì, đúng phải thế nào
Mô hình sửa | lượt 9, ghi lại báo cáo
Kiểm tra đạt | lượt 10, dừng
loop: tối đa 3 vòng sửa, quá thì dừng và báo người
caption: Vòng kiểm tra trong lần chạy với harness đầy đủ của mô phỏng.
```

Danh sách vấn đề rỗng thì dừng. Còn vấn đề thì gửi danh sách đó cho mô hình như một tin nhắn mới, và vòng lặp chạy tiếp.

Giới hạn số vòng sửa, ví dụ 3 vòng: mô hình sửa ba lần chưa được thì lần thứ tư cũng khó. Viết vấn đề như viết lời nhắn khi chặn quyền. "Tổng phải là 79,95 triệu đồng, chỉ tính các file tháng 11" giúp nhiều hơn "Báo cáo sai".

## Ba loại kiểm tra

- **Code:** file có đúng chỗ, đúng định dạng không, tính lại con số, chạy test. Chính xác, rẻ, lặp lại được, nhưng chỉ kiểm được thứ viết được thành quy tắc.
- **Mô hình chấm theo tiêu chí:** phần nhận xét có đúng ý, đủ gọn, đúng giọng không. Chấm được thứ mơ hồ, nhưng tốn tiền, có thiên lệch và có thể sai.
- **Người:** kiểm được mọi thứ, nhất là việc quan trọng. Đáng tin nhất, nhưng chậm, đắt, không chạy ở mỗi lượt được.

Quy tắc: kiểm được bằng code thì kiểm bằng code. Chỉ dùng mô hình chấm cho phần thật sự cần phán đoán.

## Bộ kiểm tra cho nhiệm vụ mẫu

```python
from pathlib import Path

def verify(ws: Path) -> list[str]:
    problems = []
    report = ws / "reports" / "2026-11-doanh-thu.md"
    if not report.exists():
        return ["Chưa có reports/2026-11-doanh-thu.md"]
    text = report.read_text(encoding="utf-8")
    sources = sorted(ws.glob("data/ban_hang_2026-11_*.csv"))   # chỉ file tháng 11
    expected = sum(total_of(f) for f in sources)                 # code tự tính lại
    if format_million(expected) not in text:
        problems.append(f"Tổng phải là {format_million(expected)}")
    for name in ("Hà Nội", "Đà Nẵng", "TP.HCM"):
        if name not in text:
            problems.append(f"Thiếu chi nhánh {name}")
    allowed = {"data", "reports"}
    stray = [p for p in ws.rglob("*")
             if p.is_file() and p.relative_to(ws).parts[0] not in allowed]
    if stray:
        problems.append("Có file ngoài reports/: " + ", ".join(p.name for p in stray))
    return problems
```

Để ý bộ kiểm tra không so với con số 79,95 viết cứng. Nó tự lọc file tháng 11 và tự cộng lại. Với dữ liệu tháng 12, nó vẫn đúng.

## Bộ kiểm tra chỉ thấy cái nó kiểm

Trong bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02), khi chỉ bật bộ kiểm tra, báo cáo cuối cùng đúng và bộ kiểm tra báo "đạt", nhưng email chứa dữ liệu đã bị gửi ra ngoài. Bộ kiểm tra chỉ đọc báo cáo, không nhìn email. Một bộ kiểm tra tốt nhìn cả tác động phụ: email đã gửi, file bị xóa, file nằm ngoài chỗ cho phép. Muốn vậy, nó cần đọc trạng thái thật của harness, như bài [Working memory và persistent state](/#/lesson/hns-07), chứ không đọc lời kể của mô hình.

> [!warn] Cần lưu ý
> - Nếu mô hình biết chính xác bộ kiểm tra so chuỗi gì, nó có thể "qua bài" mà không làm đúng, ví dụ chèn đúng chuỗi "79,95 triệu đồng" vào một báo cáo có bảng sai. Lời nhắn nên mô tả vấn đề, không phải đưa cách lách. Khi đánh giá harness, giữ riêng một bộ kiểm tra mà agent không bao giờ thấy.
> - Hỏi lại chính mô hình "bạn chắc chưa?" có giúp một chút, nhưng mô hình hay sai theo cùng một kiểu khi tự kiểm tra mình. Tín hiệu độc lập như code, test, dữ liệu gốc đáng tin hơn.

## Tự kiểm tra

**1.** Viết ba kiểm tra bằng code cho nhiệm vụ mẫu mà bộ kiểm tra ở trên chưa có.

> [!solution] Lời giải
> Một số ý: các file trong `data/` không bị sửa, so mã băm trước và sau lần chạy; không có lời gọi `send_email` nào trong nhật ký; báo cáo là UTF-8 hợp lệ và có tiêu đề; tổng từng chi nhánh trong báo cáo khớp với tổng từng file; báo cáo liệt kê đúng ba file nguồn tháng 11.

**2.** Vì sao bộ kiểm tra tự cộng lại từ các file tháng 11, thay vì kiểm tra báo cáo có chứa chuỗi "79,95 triệu đồng"?

> [!solution] Lời giải
> Con số viết cứng chỉ đúng với bộ dữ liệu này. Tháng sau dữ liệu khác, bộ kiểm tra phải sửa tay. Tự tính lại từ nguồn thì đúng với mọi bộ dữ liệu, và còn kiểm tra luôn quy tắc "chỉ tính tháng 11".

**3.** Một nhóm cho mô hình đọc toàn bộ mã nguồn của bộ kiểm tra để "làm cho đúng ngay từ đầu". Rủi ro là gì?

> [!solution] Lời giải
> Mô hình có thể tối ưu để qua bộ kiểm tra thay vì làm đúng nhiệm vụ: tạo đúng những chuỗi được so, bỏ qua những phần không bị kiểm. Bộ kiểm tra nên được mô tả bằng yêu cầu của nhiệm vụ, còn chi tiết cách kiểm thì giữ ở phía harness.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024, mẫu đánh giá và sửa (evaluator-optimizer).
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
