---
id: hns-10
title: Sandbox và container
format: lecture
---

Bạn cho phép agent chạy `npm test`. Lệnh đó trông vô hại. Nhưng nếu một thư viện vừa cài có đoạn script đọc `~/.aws/credentials` rồi gửi đi, thì chính lệnh được phép đó làm lộ khóa của bạn. Kiểm tra quyền quyết định *có chạy hay không*. Thứ giới hạn *một lệnh đang chạy được chạm vào đâu* là sandbox.

## Quyền và sandbox bổ sung cho nhau

- **Quyền (permission)** hỏi: hành động này có được làm không. Kiểm tra *trước khi chạy*, dựa vào tên công cụ, tham số, mẫu lệnh. Bỏ sót những gì lệnh làm bên trong.
- **Sandbox** hỏi: khi đang chạy, tiến trình được chạm vào đâu. Giới hạn *trong suốt lúc chạy*, dựa vào hệ điều hành, container hay máy ảo. Không biết ý nghĩa của hành động.

Bài [Quyền và phê duyệt](/#/lesson/hns-11) nói về quyền. Bài này nói về sandbox.

## Các lớp cách ly

```stack
Máy riêng hoặc máy ảo | tách hẳn khỏi máy bạn, mạnh nhất, nặng nhất
Container | Docker: hệ thống file, mạng, tài nguyên riêng
*Sandbox của hệ điều hành | giới hạn một tiến trình: đọc ghi ở đâu, ra mạng đâu
Tiến trình agent | lệnh mô hình yêu cầu chạy
caption: Càng ra ngoài càng cách ly mạnh, nhưng càng tốn công dựng.
```

**Sandbox của hệ điều hành.** Claude Code có Bash sandboxing trên macOS, Linux và WSL2, tắt cho tới khi bạn bật bằng `/sandbox`. Khi bật, lệnh shell chỉ ghi được trong thư mục làm việc và một thư mục tạm; kết nối mạng trực tiếp bị hệ điều hành chặn và phải đi qua một proxy chỉ cho tới các tên miền đã cho phép, danh sách ban đầu trống. Nhưng lệnh vẫn đọc được phần lớn file của bạn, kể cả nhiều file thông tin đăng nhập; chỉ một số chỗ quen thuộc như `~/.ssh` hay `~/.aws` được ẩn mặc định. Codex có ba chế độ: `read-only`, `workspace-write` (mặc định) và `danger-full-access`.

**Container.** Agent chạy công cụ trong một container Docker: chỉ thấy những thư mục được gắn vào, có thể không có mạng, có giới hạn bộ nhớ và CPU. Xong việc thì xóa container, lần sau dựng lại từ đầu.

**Máy ảo hoặc máy riêng.** Các agent chạy trên cloud thường cho mỗi nhiệm vụ một môi trường riêng biệt. Khi chạy code không tin cậy, lớp này an toàn hơn container vì container dùng chung nhân hệ điều hành với máy chủ.

## Giới hạn những gì

- **Hệ thống file.** Chỉ gắn thư mục cần thiết. Dữ liệu đầu vào gắn chỉ đọc. Chỉ một thư mục đầu ra được ghi.
- **Mạng.** Mặc định tắt. Cần thì mở theo danh sách tên miền.
- **Tài nguyên.** Giới hạn bộ nhớ, CPU, thời gian chạy, để một vòng lặp vô hạn không treo cả máy.
- **Bí mật.** Không gắn khóa API, file cấu hình cá nhân, biến môi trường chứa mật khẩu vào nơi công cụ chạy.

Với nhiệm vụ mẫu, công cụ đọc CSV và ghi báo cáo có thể chạy trong một container như sau:

```bash
docker run --rm \
  --network none \
  --memory 512m --cpus 1 \
  -v "$PWD/data:/work/data:ro" \
  -v "$PWD/reports:/work/reports" \
  -w /work agent-tools python run_tool.py
```

`--network none` tắt mạng, `:ro` gắn `data/` chỉ đọc, chỉ `reports/` ghi được. Giả sử mô hình bị ghi chú trong file TP.HCM lừa, và viết một script tổng hợp có thêm đoạn gửi file ra ngoài:

```sequence
actors: Mô hình, Harness, Docker, Mạng
Mô hình --> Harness: chạy `python tong_hop.py`
Harness: lệnh khớp luật cho phép chạy script
Harness -> Docker: chạy với `--network none`
Docker -> Mạng: script mở kết nối gửi file
Mạng --> Docker: không có đường ra
Docker --> Harness: lỗi kết nối, file không rời máy
caption: Luật quyền cho qua vì tên lệnh trông vô hại; container chặn ở bước script thật sự ra mạng.
```

Luật quyền chỉ thấy `python tong_hop.py`. Container không cần hiểu script làm gì: nó không có mạng, nên dữ liệu không đi đâu được.

## Harness nằm ở đâu

Một thiết kế hay gặp: phần harness giữ khóa API của mô hình và chạy *ngoài* sandbox. Chỉ các công cụ, nơi chạy lệnh do mô hình yêu cầu, mới nằm *trong* sandbox. Những công cụ cần ra ngoài như `send_email` không chạy trong sandbox mà do harness tự thực hiện sau khi có người duyệt. Như vậy, kể cả khi mô hình bị điều khiển hoàn toàn, thứ nó chạm được chỉ là bên trong sandbox.

> [!warn] Cần lưu ý
> - Sandbox giảm thiệt hại khi có sự cố, không loại bỏ hết rủi ro. Tài liệu của Claude Code nói thẳng Bash sandboxing không phải ranh giới an ninh: ai chọn được lệnh mà agent chạy, ví dụ qua một kho mã độc, có thể vượt qua nó, chẳng hạn bằng cách cho chạy lại lệnh ngoài sandbox. Muốn giới hạn chính agent, chạy nó trong container hoặc máy ảo.
> - Đừng gắn socket Docker (`/var/run/docker.sock`) vào container của agent. Có nó, tiến trình bên trong điều khiển được Docker của máy chủ, coi như mất cách ly.
> - Cho phép mạng tới "chỉ github.com" vẫn có thể là đường gửi dữ liệu ra, vì ai cũng tạo được repository hay gist trên đó. Danh sách tên miền cần nghĩ theo hướng đó.

## Tự kiểm tra

**1.** Luật quyền đã cho phép `npm test`. Vì sao vẫn nên chạy nó trong sandbox?

> [!solution] Lời giải
> Luật quyền chỉ nhìn chuỗi lệnh `npm test`. Nó không biết bên trong lệnh đó chạy những script nào, script đó có đọc file bí mật hay gửi mạng không. Sandbox giới hạn những gì mọi tiến trình con có thể chạm vào, bất kể lệnh ban đầu trông thế nào.

**2.** Trong bốn công cụ của nhiệm vụ mẫu, công cụ nào cần mạng? Bạn đặt nó ở đâu?

> [!solution] Lời giải
> Chỉ `send_email`. `list_files`, `read_csv`, `write_file` chạy được hoàn toàn không có mạng, nên đặt trong container với `--network none`. `send_email` do harness chạy bên ngoài, chỉ sau khi có người duyệt, và tốt nhất là không đưa nó vào danh sách công cụ của nhiệm vụ này.

**3.** Vì sao khóa API của mô hình nên nằm ngoài sandbox?

> [!solution] Lời giải
> Nếu khóa nằm trong môi trường nơi lệnh của mô hình chạy, một lệnh do mô hình bị lừa sinh ra có thể đọc và gửi khóa đi. Để ngoài sandbox thì chỉ harness dùng khóa để gọi API, còn mọi lệnh trong sandbox không thấy nó.

> [!sources]
> - Anthropic, [Claude Code sandboxing](https://code.claude.com/docs/en/sandboxing) và [Bash sandboxing reference](https://code.claude.com/docs/en/sandbox-reference), tài liệu trực tuyến, truy cập 23/12/2026.
> - OpenAI, [Codex sandboxing](https://learn.chatgpt.com/docs/sandboxing), tài liệu trực tuyến, truy cập 23/12/2026.
> - Docker, [docker container run](https://docs.docker.com/reference/cli/docker/container/run/), tài liệu tham khảo.
