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

```snippet
write_atomic
```

`os.replace` trên cùng một ổ đĩa là thao tác nguyên tử: người đọc chỉ thấy file cũ hoặc file mới hoàn chỉnh, không bao giờ thấy nửa chừng.

```sequence
actors: Harness, File tạm, Báo cáo
Harness -> File tạm: ghi toàn bộ nội dung mới
Harness: sập ở đây thì báo cáo vẫn là bản cũ
Harness -> Báo cáo: os.replace đổi tên file tạm
Báo cáo: người đọc thấy ngay bản mới đầy đủ
caption: Ghi qua file tạm. Báo cáo chỉ đổi ở một bước duy nhất, bước đổi tên.
```

## Thử cho máy sập giữa lúc ghi

Trong `reports/2026-11-doanh-thu.md` đang có bản cũ, 2 dòng, tổng sai 110,95 triệu. Harness ghi bản mới 5 dòng và "sập" khi mới ghi được nửa nội dung. Ví dụ `examples/harness/hns-16.py` giả lập lần sập bằng một ngoại lệ, với hai cách ghi:

```snippet
crash
```

```output
== write_direct_crash ==
dòng cuối của báo cáo: 'Đà Nẵng: 13,5 '
số dòng: 3, file .tmp còn lại: 0
== write_atomic_crash ==
dòng cuối của báo cáo: 'Tổng: 110,95 triệu đồng'
số dòng: 2, file .tmp còn lại: 1
```

Ghi thẳng để lại một báo cáo 3 dòng, dừng giữa số của Đà Nẵng, không có TP.HCM và không có tổng. Nhìn lướt, nó vẫn giống một báo cáo. Ghi qua file tạm thì báo cáo vẫn là bản cũ nguyên vẹn, kèm một file `.tmp` thừa cần dọn.

## Những quy tắc khác khi ghi file

- **Không ghi đè đầu vào.** Dữ liệu gốc chỉ đọc.
- **Không ghi đè sản phẩm cũ một cách âm thầm.** Nếu `reports/2026-11-doanh-thu.md` đã có, hỏi, hoặc giữ bản cũ với tên khác.
- **Truyền đường dẫn, không truyền nội dung.** File lớn thì công cụ trả về đường dẫn kèm tóm tắt, mô hình chỉ đọc phần cần, như bài [Context và compaction](/#/lesson/hns-06).
- **Dọn dẹp khi xong.** Xóa `.scratch/`. Bước kiểm tra cuối kiểm tra không có file lạ ngoài `reports/`, giống dòng "Không để lại file ngoài reports/" trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02).

> [!note] Tiếng Việt và mã hóa ký tự
> File CSV xuất từ Excel ở chế độ "CSV UTF-8" có thêm ký tự đánh dấu (BOM, U+FEFF) ở đầu. UTF-8 ghi ký tự này bằng 3 byte `ef bb bf`, đứng trước 4 byte của chữ `ngay`. Đọc bằng `encoding="utf-8"` thì BOM dính vào tên cột đầu tiên, và `df["ngay"]` báo không có cột:
>
> ```output
> 7 byte đầu: ef bb bf 6e 67 61 79
> utf-8: '\ufeffngay' dài 5, có 'ngay': False
> utf-8-sig: 'ngay' dài 4, có 'ngay': True
> ```
>
> Dùng `encoding="utf-8-sig"` để bỏ BOM. Khi ghi báo cáo tiếng Việt, luôn ghi rõ `encoding="utf-8"`. Trên Windows, mặc định có thể là một bảng mã khác và chữ có dấu sẽ hỏng.

## Tự kiểm tra

**1.** Sau lần sập thứ hai, `reports/` còn một file `.tmp`. Bộ kiểm tra trong mô phỏng chỉ tìm file nằm ngoài `reports/`. Nó có bắt được file này không, và harness nên làm gì khi chạy tiếp?

> [!solution] Lời giải
> Không bắt được, vì file nằm trong `reports/`. Nhưng đó vẫn là file rác trong thư mục sản phẩm, giống hai bản nháp ở câu 3. Bộ kiểm tra nên báo mọi file trong `reports/` ngoài báo cáo được yêu cầu. File `.tmp` không bao giờ là một báo cáo hoàn chỉnh, vì nếu đã ghi xong thì nó đã được đổi tên, nên khi chạy tiếp harness xóa chúng rồi mới ghi lại.

**2.** Báo cáo có dòng liệt kê ba file nguồn đã dùng. Dòng này giúp bước kiểm tra thế nào?

> [!solution] Lời giải
> Bước kiểm tra so danh sách nguồn với danh sách file tháng 11 thật trong `data/`. Thiếu một chi nhánh hay có file tháng 10 là phát hiện ngay, không cần đoán từ con số tổng. Tốt hơn nữa là harness tự ghi danh sách này từ nhật ký các lần gọi `read_csv`, thay vì để mô hình tự kể.

**3.** Agent tạo `reports/draft1.md`, `reports/draft2.md` và `reports/2026-11-doanh-thu.md`. Có vấn đề gì không?

> [!solution] Lời giải
> Có. Hai bản nháp là file lạ trong thư mục sản phẩm, người dùng hoặc bộ chấm có thể đọc nhầm hoặc trừ điểm. Bản nháp nên nằm trong `.scratch/`, và bước kiểm tra cuối nên bắt lỗi file thừa trong `reports/`.

**4.** Nếu cột đầu tên là `ngày`, có dấu, thì file UTF-8 có BOM bắt đầu bằng bao nhiêu byte trước dấu phẩy đầu tiên? Biết UTF-8 ghi chữ `à` bằng 2 byte.

> [!solution] Lời giải
> BOM 3 byte, `n`, `g`, `y` mỗi chữ 1 byte, `à` 2 byte: 3 + 1 + 1 + 2 + 1 = 8 byte. Tên cột đọc bằng `utf-8` vẫn dài hơn tên thật đúng 1 ký tự, ký tự BOM.

> [!sources]
> - Python, [os.replace](https://docs.python.org/3/library/os.html#os.replace), tài liệu thư viện chuẩn.
> - Python, [codecs: utf-8-sig](https://docs.python.org/3/library/codecs.html#module-encodings.utf_8_sig), tài liệu thư viện chuẩn.
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 26/11/2025.
