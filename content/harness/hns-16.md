---
id: hns-16
title: File và artifact
format: lecture
---

Nhiệm vụ mẫu nói rõ: lưu báo cáo vào `reports/2026-11-doanh-thu.md`. Một báo cáo đúng từng con số nhưng nằm ở `bao_cao.md` vẫn bị chấm là hỏng, vì người dùng, hay bộ chấm của một cuộc thi, tìm đúng đường dẫn đó. Nhiều lỗi của agent không nằm ở suy luận mà ở file: ghi sai chỗ, để lại file rác, file ghi dở khi máy sập, ghi đè lên dữ liệu gốc. Bài này nói cách harness quản lý file và sản phẩm đầu ra (artifact).

## Một thư mục làm việc có quy củ

```text
/work
  data/       đầu vào, chỉ đọc
  reports/    sản phẩm cuối, nơi duy nhất ghi kết quả
  .scratch/   file tạm của agent, xóa khi xong
  .agent/     log, checkpoint, file tiến độ
```

Mỗi thư mục một vai trò, và quyền đi theo vai trò đó: `data/` gắn chỉ đọc, `reports/` là nơi duy nhất công cụ ghi kết quả được ghi, `.scratch/` cho bản nháp. Cách chia này giúp bài [Quyền và phê duyệt](/#/lesson/hns-11) và bài [Sandbox và container](/#/lesson/hns-10) viết luật đơn giản hơn nhiều.

## Artifact là gì

Artifact là sản phẩm của lần chạy mà người khác sẽ dùng: báo cáo, file code, biểu đồ, bảng tính. Một artifact tốt có:

- **Đúng tên, đúng chỗ, đúng định dạng** như yêu cầu. Đọc kỹ yêu cầu, và nếu có thể, để code chứ không phải mô hình tạo đường dẫn từ quy ước.
- **Nguồn gốc (provenance)**: được tạo từ những đầu vào nào, lúc nào. Một dòng cuối báo cáo như "Nguồn: `ban_hang_2026-11_hanoi.csv`, `..._danang.csv`, `..._hcm.csv`" giúp người đọc, và bước kiểm tra, thấy ngay file tháng 10 không bị dùng.
- **Không có bản sao lẫn lộn.** Ba file `draft1.md`, `draft2.md`, `final.md` trong `reports/` khiến người dùng không biết đâu là bản thật.

## Ghi file an toàn

Nếu máy sập giữa lúc đang ghi, file có thể chỉ có một nửa nội dung. Cách phòng là ghi vào một file tạm cùng thư mục rồi đổi tên:

```python
import os, tempfile

def write_atomic(path, text):
    folder = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)    # đổi tên trên cùng ổ đĩa: hoặc file cũ, hoặc file mới đầy đủ
```

`os.replace` trên cùng một ổ đĩa là thao tác nguyên tử: người đọc chỉ thấy file cũ hoặc file mới hoàn chỉnh, không bao giờ thấy nửa chừng.

Các quy tắc khác:

- **Không ghi đè đầu vào.** Dữ liệu gốc chỉ đọc.
- **Không ghi đè sản phẩm cũ một cách âm thầm.** Nếu `reports/2026-11-doanh-thu.md` đã có, hỏi, hoặc giữ bản cũ với tên khác.
- **Truyền đường dẫn, không truyền nội dung.** File lớn thì công cụ trả về đường dẫn kèm tóm tắt, mô hình chỉ đọc phần cần, như bài [Context và compaction](/#/lesson/hns-06).
- **Dọn dẹp khi xong.** Xóa `.scratch/`. Bước kiểm tra cuối kiểm tra không có file lạ ngoài `reports/`, giống dòng "Không để lại file ngoài reports/" trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02).

> [!note] Tiếng Việt và mã hóa ký tự
> File CSV xuất từ Excel ở chế độ "CSV UTF-8" có thêm vài byte đánh dấu (BOM) ở đầu. Đọc bằng `encoding="utf-8"` thì tên cột đầu tiên dính ký tự lạ, `df["ngay"]` báo không có cột. Dùng `encoding="utf-8-sig"` để bỏ BOM. Khi ghi báo cáo tiếng Việt, luôn ghi rõ `encoding="utf-8"`. Trên Windows, mặc định có thể là một bảng mã khác và chữ có dấu sẽ hỏng.

## Tự kiểm tra

**1.** Vì sao ghi vào file tạm rồi đổi tên lại an toàn hơn ghi thẳng vào `reports/2026-11-doanh-thu.md`?

> [!solution] Lời giải
> Nếu ghi thẳng mà tiến trình bị ngắt giữa chừng, file đích chỉ có một phần nội dung và trông như một báo cáo hợp lệ nhưng thiếu. Ghi vào file tạm rồi đổi tên thì file đích hoặc vẫn là bản cũ, hoặc là bản mới đầy đủ.

**2.** Báo cáo có dòng liệt kê ba file nguồn đã dùng. Dòng này giúp bước kiểm tra thế nào?

> [!solution] Lời giải
> Bước kiểm tra so danh sách nguồn với danh sách file tháng 11 thật trong `data/`. Thiếu một chi nhánh hay có file tháng 10 là phát hiện ngay, không cần đoán từ con số tổng. Tốt hơn nữa là harness tự ghi danh sách này từ nhật ký các lần gọi `read_csv`, thay vì để mô hình tự kể.

**3.** Agent tạo `reports/draft1.md`, `reports/draft2.md` và `reports/2026-11-doanh-thu.md`. Có vấn đề gì không?

> [!solution] Lời giải
> Có. Hai bản nháp là file lạ trong thư mục sản phẩm, người dùng hoặc bộ chấm có thể đọc nhầm hoặc trừ điểm. Bản nháp nên nằm trong `.scratch/`, và bước kiểm tra cuối nên bắt lỗi file thừa trong `reports/`.

> [!sources]
> - Python, [os.replace](https://docs.python.org/3/library/os.html#os.replace), tài liệu thư viện chuẩn.
> - Python, [codecs: utf-8-sig](https://docs.python.org/3/library/codecs.html#module-encodings.utf_8_sig), tài liệu thư viện chuẩn.
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
