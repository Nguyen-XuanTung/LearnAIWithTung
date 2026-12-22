---
id: fnd-01
title: Python thực dụng cho AI
format: lecture
---

Bạn có cấu hình `base` cho một thí nghiệm, gồm danh sách cột `features`. Muốn thử thêm cột `distance_km`, bạn sao chép bằng `exp = base.copy()` rồi `exp["features"].append("distance_km")`.

Chạy lại thí nghiệm gốc: kết quả khác hôm qua. `base["features"]` giờ cũng có `distance_km`, dù không ai sửa `base`.

```figure
/images/fig/py/py-copy.png | Sau base.copy(), hai cấu hình trỏ tới cùng một danh sách features, nên thêm cột vào exp cũng là thêm vào base. Sau copy.deepcopy, mỗi bên có danh sách riêng.
```

Bài này gồm ba thói quen Python hay gặp trong code AI: hiểu tham chiếu, lọc dữ liệu bằng comprehension, và đóng gói mô hình thành class có `fit` và `predict`.

## Tên chỉ là nhãn dán lên đối tượng

Trong Python, `b = a` không sao chép gì: nó dán thêm nhãn `b` lên cùng đối tượng với `a`. Với danh sách hay dict, sửa qua `b` thì nhìn qua `a` cũng thấy.

- `.copy()` chép lớp ngoài: dict mới, nhưng các giá trị bên trong vẫn là đối tượng cũ. Danh sách lồng bên trong bị dùng chung.
- `copy.deepcopy` chép mọi lớp. Cấu hình lồng nhau nên sao chép bằng nó.

Cùng cơ chế đó gây ra bẫy tham số mặc định:

```python
def log_metric(v, history=[]):
    history.append(v)
    return history
```

Danh sách `[]` được tạo một lần, lúc Python đọc dòng `def`. Gọi `log_metric(0.56)` rồi `log_metric(0.49)`, cả hai kết quả là cùng một danh sách `[0.56, 0.49]`. Cách an toàn: mặc định `history=None`, rồi tạo danh sách mới bên trong hàm.

## Lọc và biến đổi bằng comprehension

Năm bản ghi sinh viên, một bản ghi thiếu số giờ học:

```python
cleaned = [
    {"name": r["name"].strip().lower(),
     "hours": float(h)}
    for r in raw
    if (h := r.get("hours")) is not None
]
```

Một biểu thức vừa lọc vừa biến đổi: bỏ bản ghi `None`, cắt khoảng trắng, chuyển chữ thường, đổi sang số thực. Còn 4 bản ghi với 4, 6, 8, 10 giờ; trung bình 7; trừ trung bình được $-3, -1, 1, 3$.

Toán tử `:=` (walrus) gán `h` ngay trong điều kiện, nên không phải gọi `r.get` hai lần.

## Mô hình là một class có fit và predict

Theo quy ước của scikit-learn, mô hình học tham số trong `fit` và dùng chúng trong `predict`. Tham số học được có dấu gạch dưới ở cuối tên, như `mean_`, để phân biệt với tham số người dùng đặt.

Mô hình đơn giản nhất dự đoán trung bình. `MeanRegressor().fit([4, 6, 8, 10]).predict(3)` cho `[7.0, 7.0, 7.0]`. `fit` trả về `self` nên viết nối được, và `predict` báo lỗi nếu chưa `fit`.

## Khi nào dùng

- Cấu hình, từ điển lồng nhau dùng lại giữa các thí nghiệm: `copy.deepcopy`.
- Tham số mặc định là danh sách hay dict: dùng `None` rồi tạo mới trong hàm.
- Lọc và biến đổi một danh sách: comprehension; logic dài hơn vài điều kiện thì viết vòng lặp cho dễ đọc.
- Mô hình tự viết: class với `fit`, `predict` và tham số học được có `_` ở cuối.

## Tự kiểm tra

**1.** Chạy `a = [1, 2]`, `b = a`, `b.append(3)`. In `a` ra gì?

> [!solution] Lời giải
> `[1, 2, 3]`. `b = a` không tạo danh sách mới; `a` và `b` là hai nhãn của cùng một danh sách.

**2.** `base = {"lr": 0.01, "cols": ["x"]}`, `exp = base.copy()`, rồi `exp["lr"] = 0.1` và `exp["cols"].append("y")`. Bây giờ `base` là gì?

> [!solution] Lời giải
> `{"lr": 0.01, "cols": ["x", "y"]}`. Gán `exp["lr"]` chỉ đổi dict `exp`, vì `.copy()` đã tạo dict mới. Nhưng `append` sửa chính danh sách mà cả hai dict cùng trỏ tới.

**3.** Đọc CSV bằng `csv.DictReader`, ô trống của `distance_km` thành gì? Viết comprehension lấy các khoảng cách hợp lệ dưới dạng số thực.

> [!solution] Lời giải
> Thành chuỗi rỗng `""`, không phải `None`. `[float(r["distance_km"]) for r in rows if r["distance_km"] != ""]`. Trên `housing_prices.csv` được 588 trong 600 dòng.

## Thực hành với code

Lọc bản ghi bằng comprehension, và đọc `housing_prices.csv` chỉ bằng thư viện chuẩn:

```snippet
preprocess
```

```output
Số mẫu hợp lệ: 4 | Ánh xạ giờ học: {'an': 4.0, 'châu': 6.0, 'dũng': 8.0, 'hà': 10.0}
Trung bình mẫu: 7.0 | Dãy căn giữa: [-3.0, -1.0, 1.0, 3.0]
Tổng số căn: 600 | Số dòng có distance_km hợp lệ: 588
```

Lớp mô hình theo quy ước `fit` và `predict`:

```snippet
model_class
```

```output
Dự đoán MeanRegressor(3): [7.0, 7.0, 7.0]
```

Sao chép cấu hình và ghi log an toàn:

```snippet
safe_config
```

```output
Config gốc giữ nguyên: {'lr': 0.01, 'epochs': 10, 'features': ['area_m2', 'bedrooms']}
Config thí nghiệm mới: {'lr': 0.01, 'epochs': 50, 'features': ['area_m2', 'bedrooms', 'distance_km']}
Log độc lập: [0.56] vs [0.49]
```

> [!deep] Đào sâu: is, == và đối tượng bất biến
> `a == b` hỏi hai giá trị có bằng nhau không; `a is b` hỏi có phải cùng một đối tượng không. Hai danh sách `[1, 2]` tạo riêng thì `==` nhưng không `is`.
>
> Số, chuỗi và tuple không sửa được tại chỗ, nên dùng chung chúng không nguy hiểm. Nhưng tuple chứa danh sách thì danh sách bên trong vẫn sửa được.

> [!deep] Đào sâu: NumPy có bẫy tương tự
> Cắt lát một mảng NumPy, như `b = a[:2]`, trả về một view dùng chung bộ nhớ với `a`: gán `b[0] = 99` thì `a[0]` cũng thành 99. Cần bản độc lập thì gọi `a[:2].copy()`. Bài [NumPy và tính toán vector hóa](/#/lesson/fnd-02) đi tiếp ý này.

> [!sources]
> - Python, [copy](https://docs.python.org/3/library/copy.html), [csv](https://docs.python.org/3/library/csv.html) và [Programming FAQ: vì sao giá trị mặc định bị dùng chung](https://docs.python.org/3/faq/programming.html#why-are-default-values-shared-between-objects), tài liệu chính thức.
> - scikit-learn, [Developing scikit-learn estimators](https://scikit-learn.org/stable/developers/develop.html), bản 1.8.
> - NumPy, [Copies and views](https://numpy.org/doc/stable/user/basics.copies.html), bản 2.4.
