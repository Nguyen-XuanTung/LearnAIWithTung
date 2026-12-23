# Dữ liệu dùng trong bài học

Tám tệp CSV trong thư mục này đều là **dữ liệu tổng hợp** do dự án tự sinh. Không dòng nào lấy từ một
người, cửa hàng hay công ty có thật; tên quận, tên kênh bán hay câu đánh giá chỉ để ví dụ đọc tự nhiên.
Dữ liệu được phát hành cùng giấy phép MIT của kho mã (tệp `LICENSE`), nên bạn dùng lại thoải mái.

## Tạo lại

```bash
python scripts/gen_datasets.py           # ghi lại cả tám tệp
python scripts/gen_datasets.py --check   # so với tệp đang có, không ghi
```

Mỗi tệp có seed riêng trong `SEEDS` của `scripts/gen_datasets.py`, nên đổi một tệp không làm lệch tệp khác.
Với cùng phiên bản NumPy và pandas đã ghim trong `requirements/base.txt`, script cho đúng từng byte;
`tests/python/test_datasets.py` kiểm tra điều đó.

| Tệp | Dòng | Seed | Cách sinh | Bài dùng |
|---|---|---|---|---|
| `telecom_churn.csv` | 800 | 2611 | Loại hợp đồng, thời gian dùng, cước, dung lượng, số lần gọi hỗ trợ, cách trả tiền, VIP được rút ngẫu nhiên. Nhãn `churn` theo mô hình logistic: hợp đồng ngắn, nhiều lần gọi hỗ trợ, mới dùng thì dễ rời mạng; cước và dung lượng gần như không ảnh hưởng. 15 ô `usage_gb` để trống ngẫu nhiên. | Phân loại, đánh giá mô hình, Kaggle, MLOps, tái lập paper |
| `housing_prices.csv` | 600 | 2612 | Quận quyết định khoảng cách tới trung tâm; diện tích theo phân phối log-chuẩn, số phòng theo diện tích. Giá là tổng tuyến tính của diện tích, phòng, khoảng cách, tuổi nhà, tầng, quận, tình trạng, cộng nhiễu, sàn 1,5 tỷ. Sáu căn rất rộng (210 đến 260 m²) vẫn theo cùng công thức giá. Để trống 12 ô khoảng cách, 18 ô tuổi nhà, 10 ô tình trạng. | Hồi quy, làm sạch dữ liệu, EDA, Python |
| `retail_sales_daily.csv` | 730 | 2613 | Doanh số ngày từ 01/01/2024: xu hướng tăng nhẹ, cuối tuần cao hơn, mùa vụ theo năm, khuyến mãi, ngày lễ cố định, nhiệt độ theo tháng, cộng nhiễu. | Chuỗi thời gian, đặc trưng thời gian, Kaggle |
| `sensor_telemetry.csv` | 600 | 2614 | Nhiệt độ, rung, áp suất, dòng điện của một máy; 27 điểm (4,5%) là lỗi thuộc một trong ba kiểu: quá nhiệt, rung mạnh, tụt áp, kèm dòng điện cao. | Phát hiện bất thường, RNN, giám sát drift |
| `customer_rfm.csv` | 500 | 2615 | Log tần suất, log số ngày từ lần mua cuối và log giá trị giỏ hàng rút từ một phân phối chuẩn nhiều chiều có tương quan; tổng chi tiêu bằng tần suất nhân giỏ hàng. | Phân cụm, giảm chiều |
| `medical_insurance.csv` | 500 | 2616 | Tuổi, BMI, số con, hút thuốc, vùng rút ngẫu nhiên. Phí bảo hiểm tăng theo tuổi và BMI; hút thuốc cộng thêm nhiều, càng nhiều khi BMI cao, và nhảy thêm khi BMI trên 30. | Hồi quy, boosting, mạng nơ-ron |
| `stock_returns_daily.csv` | 800 | 2617 | Hai trạng thái thị trường (êm và biến động) chuyển theo chuỗi Markov. Lợi suất ngày theo phân phối Student t ở trạng thái êm và chuẩn ở trạng thái biến động, nhân thêm hệ số GARCH(1,1) (α 0,10, β 0,85, giá trị thường gặp cho cổ phiếu, chọn trước khi sinh) để biến động tụ cụm cả trong từng trạng thái; `return_pct` là lợi suất log tính theo phần trăm, giá đóng cửa bằng 100 nhân e mũ tổng lợi suất log chia 100; khối lượng lớn hơn khi biến động. | Chuỗi thời gian tài chính, backtest |
| `product_reviews_vi.csv` | 300 | 42 | Hai mươi mẫu câu đánh giá viết cho khóa học (tiếng Việt không dấu), mỗi mẫu có nhóm hàng, cảm xúc và số sao; bốn mẫu có ba cách viết. Các dòng lặp theo vòng rồi được xáo bằng `DataFrame.sample(frac=1, random_state=42)`. | NLP, phân loại văn bản |

## Nguồn gốc

Bản đầu của tám tệp được thêm ở commit `9d66853` (07/12/2026) trong một phiên làm việc với trợ lý AI, nhưng
script sinh dữ liệu khi đó không được lưu lại. Ngày 23/12/2026, khi rà soát quyền sử dụng:

- `product_reviews_vi.csv` được dựng lại **đúng từng byte** bằng script trên: các dòng đi theo vòng 20 mẫu câu,
  và thứ tự xáo khớp với `RandomState(42)` của NumPy.
- Bảy tệp số còn lại không truy được seed hay script gốc, nên được **thay** bằng dữ liệu do script trên sinh ra.
  Script giữ nguyên tên cột, số dòng, số ô trống, quy ước của từng cột (ví dụ `return_pct` là lợi suất log)
  và các quan hệ chính của bản cũ, nhưng từng con số đều mới.
  Mọi bài học, hình và câu hỏi dùng các tệp này đã được chạy lại và cập nhật theo dữ liệu mới.

Vì đây là dữ liệu tổng hợp, kết luận rút ra từ nó chỉ minh họa phương pháp; đừng coi đó là sự thật về thị
trường viễn thông, nhà đất, bảo hiểm hay chứng khoán.
