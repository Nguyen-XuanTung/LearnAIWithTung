---
id: fnd-07
slug: optimization-basics
course: data-science
order: 8
title: Chuyên sâu: Tối ưu hóa và Gradient Descent
englishTitle: Optional Deep Dive: Optimization Basics
difficulty: intermediate
estimatedMinutes: 12
prerequisites: [fnd-02]
tags: [optimization, gradient-descent, convexity]
sources: [mml, d2l]
libraries: [numpy]
objectives:
  - Quan sát ảnh hưởng của learning rate đến hội tụ, dao động và phân kỳ.
  - Phân biệt bài toán tối ưu lồi và không lồi trong huấn luyện mô hình.
playground: gradient-descent-1d2d
isSupplementary: true
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** Tối ưu hóa liên tục là tập hợp phương pháp tìm bộ tham số $\theta^*$ sao cho hàm mất mát $L(\theta)$ đạt giá trị nhỏ nhất.

**Dùng để làm gì?** Với mô hình phi tuyến hay mạng neural có hàng triệu tham số, phương trình $\nabla_\theta L(\theta) = 0$ không có nghiệm đóng. Tối ưu hóa cung cấp thuật toán lặp giúp mô hình tự dò dần xuống điểm có sai số thấp nhất.

**Bản chất hoạt động:** Thuật toán **Gradient Descent** đo độ dốc gradient tại điểm hiện tại rồi bước dần xuống thung lũng mất mát theo hướng ngược dấu $-\nabla_\theta L$. Trên hàm lồi dạng cái bát, mọi cực tiểu địa phương đều là cực tiểu toàn cục; còn trên hàm không lồi, thuật toán có thể đi qua điểm yên ngựa nơi một hướng dốc lên và hướng kia dốc xuống.

![Sơ đồ tối ưu hóa cơ bản: Gradient Descent 1D, 2D và tính lồi](/diagrams/fnd-07.svg)

**Quan sát hình:** Khối 1 vẽ các bước đỏ đi xuống đáy `w* = 3` (ổn định khi `eta = 0.2`, phân kỳ khi `eta > 1.0`); khối 2 trên đường đồng mức 2D đối chiếu đường mượt xanh (`lr = 0.1`) với đường zig-zag đỏ (`lr = 0.2`); khối 3 phân biệt hàm lồi một đáy với điểm yên ngựa uốn ngược chiều.

**Công thức quan trọng nhất:** Tại mỗi bước lặp $t$, **Gradient Descent** cập nhật tham số theo quy tắc:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)
$$

Ở đây $\nabla_\theta L(\theta_t)$ chỉ hướng tăng mất mát nên dấu trừ đưa ta đi xuống dốc, còn tốc độ học $\eta > 0$ kiểm soát độ dài bước nhảy để vừa đủ nhanh vừa không vọt qua đáy gây phân kỳ.

**Khi nào nên sử dụng?** Dùng Batch Gradient Descent trên dữ liệu vừa phải khi muốn quỹ đạo ổn định và làm nền tảng học SGD, Mini-batch hay Adam. Nếu bài toán là hồi quy tuyến tính ít đặc trưng, giải trực tiếp bằng `np.linalg.solve` hay `lstsq` sẽ nhanh và chính xác hơn.

**Ví dụ đơn giản nhất:** Với hàm lồi `L(w) = (w - 3)^2 + 1` có đáy `w* = 3`, xuất phát từ `w_0 = 8.0` (`L = 26.0`) và `eta = 0.2`, bước đầu giảm `0.2 * 10 = 2.0` xuống `w_1 = 6.0`; sau 3 bước ta đi qua `8.0 -> 6.0 -> 4.8 -> 4.08`, kéo mất mát xuống `2.17`.

## Tổng kết nhanh

- Gradient Descent cập nhật $\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)$ để giảm hàm mất mát qua từng bước lặp.
- Tính lồi ($\nabla^2 L \succeq 0$) bảo đảm mọi cực tiểu địa phương đều là cực tiểu toàn cục; điểm dừng trên hàm không lồi cần phân loại bằng trị riêng Hessian.
- Tốc độ học ổn định trên hàm bậc hai lồi chặt đòi hỏi $0 < \eta < \frac{2}{\lambda_{\max}}$, và chuẩn hóa đặc trưng giúp giảm hệ số điều kiện $\kappa$.

<!-- tier:practice -->

## Cơ chế hoạt động

Để biết thuật toán hạ gradient có dừng đúng đáy mong muốn hay không, ta xét điểm dừng nơi $\nabla_\theta L(\theta_c) = \mathbf{0}_d$ và phân loại nó qua trị riêng của ma trận đạo hàm bậc hai đối xứng **Hessian** $H(\theta_c) = \nabla^2_\theta L(\theta_c) \in \mathbb{R}^{d \times d}$:

| Điều kiện trị riêng của $H(\theta_c)$ | Tên gọi | Ý nghĩa hình học |
| --- | --- | --- |
| Mọi $\lambda_i > 0$ (xác định dương) | Cực tiểu địa phương chặt | Đáy thung lũng lồi lên theo mọi hướng |
| Mọi $\lambda_i < 0$ (xác định âm) | Cực đại địa phương chặt | Đỉnh đồi dốc xuống theo mọi hướng |
| Có cả $\lambda_i > 0$ và $\lambda_j < 0$ | Điểm yên ngựa (saddle point) | Hướng đi lên, hướng đi xuống; phổ biến trong mạng neural |
| Có $\lambda_i = 0$, số còn lại cùng dấu | Chưa kết luận được | Vùng phẳng dọc theo phương có trị riêng bằng `0` |

Một vòng lặp Gradient Descent thực tế gồm năm bước: định nghĩa hàm loss và gradient khớp chiều, khởi tạo $\theta_0$ cùng $\eta > 0$, kiểm tra dừng sớm khi chuẩn gradient $\lVert \nabla L(\theta_t) \rVert_2 < \text{tol}$, cập nhật tham số kèm kiểm tra `np.isfinite` tránh tràn số, và theo dõi đường cong mất mát qua từng bước.

## Công thức cần nhớ

Bài toán tối ưu không ràng buộc tìm vector tham số $\theta^* \in \mathbb{R}^d$ (`d >= 1`) cực tiểu hóa hàm mất mát khả vi $L: \mathbb{R}^d \to \mathbb{R}$:

$$
\theta^* = \arg\min_{\theta \in \mathbb{R}^d} L(\theta)
$$

Hàm `L` xác định trên tập lồi $\mathcal{C} \subseteq \mathbb{R}^d$ được gọi là **hàm lồi** nếu với mọi $\theta_1, \theta_2 \in \mathcal{C}$ và $\alpha \in [0, 1]$, đoạn thẳng nối hai điểm luôn nằm trên hoặc trùng đồ thị (tương đương $\nabla^2_\theta L(\theta) \succeq 0$ khi khả vi hai lần):

$$
L(\alpha \theta_1 + (1 - \alpha)\theta_2) \le \alpha L(\theta_1) + (1 - \alpha) L(\theta_2)
$$

Tính lồi đảm bảo mọi cực tiểu địa phương đều là cực tiểu toàn cục, giúp thuật toán không bị kẹt ở thung lũng kém. Quy tắc cập nhật lặp của **Gradient Descent** tại bước `t` là:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)
$$

Trong đó $\eta > 0$ là tốc độ học (siêu tham số) và $\nabla_\theta L(\theta_t) \in \mathbb{R}^d$ cùng kích thước với $\theta_t$. Đối với hàm bậc hai lồi chặt $L(\theta) = \frac{1}{2} \theta^\top H \theta - b^\top \theta$ có trị riêng nhỏ nhất $\lambda_{\min} > 0$ và lớn nhất $\lambda_{\max} > 0$, điều kiện cần và đủ để hội tụ từ mọi điểm xuất phát là:

$$
0 < \eta < \frac{2}{\lambda_{\max}}
$$

Tỷ số $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ gọi là **hệ số điều kiện**. Khi $\kappa$ lớn, thung lũng bị kéo dẹt thành elip hẹp khiến $\eta$ bị kìm chặt bởi chiều cong gắt $\lambda_{\max}$ trong khi chiều phẳng $\lambda_{\min}$ tiến rất chậm.

## Ví dụ cụ thể

1. **Hàm lồi 1D**: Với `L(w) = (w - 3)^2 + 1`, ta có `L'(w) = 2(w - 3)` và `L''(w) = 2`, nên ngưỡng ổn định là `eta < 2 / 2 = 1.0`. Từ `w_0 = 8.0` với `eta = 0.2`: bước 0 có `L'(8) = 10`, ra `w_1 = 8 - 0.2*10 = 6.0`; bước 1 ra `4.8`; bước 2 ra `4.08`. Với `eta = 0.5 = 1 / L''(w)` nhảy đúng đáy `w_1 = 3.0` sau 1 bước; còn `eta = 1.1 > 1.0` nhảy sang `w_1 = -3.0` với `L = 37.0 > 26.0` (phân kỳ).
2. **Đường đồng mức 2D dị hướng**: Với `L(w1, w2) = 0.5 * (w1^2 + 9 * w2^2)`, Hessian có `lambda_min = 1`, `lambda_max = 9` ($\kappa = 9.0$), nên `eta < 2/9 ≈ 0.2222`. Xuất phát tại `[4.0, 2.0]` với `eta = 0.1` cho quỹ đạo mượt `[4.0, 2.0] -> [3.6, 0.2] -> [3.24, 0.02]`; nếu tăng lên `eta = 0.2`, tọa độ `w2` bị nhân với `(1 - 9*0.2) = -0.8` liên tục đổi dấu (`2.0 -> -1.6 -> 1.28`), tạo dao động zig-zag.

## Code minh họa

Đoạn trích từ `examples/data-science/fnd-07.py` cài đặt Gradient Descent tổng quát cho vector nhiều chiều có dừng sớm và bảo vệ tràn số:

```python
def gradient_descent_nd(
    loss_fn, grad_fn, w0: np.ndarray, lr: float, n_steps: int, tol: float = 1e-8
) -> dict[str, object]:
    w = np.asarray(w0, dtype=np.float64).copy()
    trajectory, losses = [w.copy()], [float(loss_fn(w))]
    diverged = False
    for _ in range(n_steps):
        grad = np.asarray(grad_fn(w), dtype=np.float64)
        if float(np.linalg.norm(grad, ord=2)) < tol:
            break
        w_next = w - lr * grad
        if not np.all(np.isfinite(w_next)) or float(np.linalg.norm(w_next)) > 1e12:
            diverged = True
            break
        w = w_next
        trajectory.append(w.copy())
        losses.append(float(loss_fn(w)))
    return {"w_final": w, "loss_final": losses[-1], "diverged": diverged}
```

## Giải thích code mẫu theo khối

Code đầy đủ trong `examples/data-science/fnd-07.py` được chia thành ba khối hàm rõ ràng:

1. **Khối `gd_1d` (`gradient_descent_1d`):** Minh họa tác động của `lr` lên hàm lồi 1 chiều, hỗ trợ dừng sớm khi `abs(grad_val) < tol` và cờ `diverged` khi `w_next` vượt biên hoặc sinh `inf`/`nan`.
2. **Khối `gd_nd` (`gradient_descent_nd`):** Mở rộng lên vector nhiều chiều với `w0.copy()`, ghi lại `trajectory` và `losses` để vẽ đường đồng mức hoặc kiểm tra zig-zag.
3. **Khối `hessian_check` (`classify_critical_point`):** Tính trị riêng bằng `np.linalg.eigvalsh(H)` cho ma trận Hessian đối xứng, tính hệ số điều kiện `kappa` và tốc độ học ổn định tối đa `2.0 / max_ev`.

## Đọc kết quả thực tế

Khi chạy `examples/data-science/fnd-07.py` với `SEED = 42`, output thực tế thu được như sau:

1. **Gradient Descent 1D (`L(w) = (w - 3)^2 + 1`):**
   - Với `lr = 0.2`, sau 3 bước `w` giảm từ `8.0000 -> 6.0000 -> 4.8000 -> 4.0800` (`L = 2.1664`), sau 10 bước đạt `w = 3.030233`, `L = 1.000914`.
   - Với `lr = 0.02` tiến chậm (sau 5 bước chỉ tới `7.0769`), `lr = 0.5` nhảy trúng đáy `3.0000` ngay sau 1 bước, còn `lr = 1.1 > 1.0` phân kỳ sang `w = -9.4416` (`L = 155.7934`).
2. **Quỹ đạo 2D dị hướng (`kappa = 9.0`):** Với `lr = 0.1`, sau 15 bước đạt `w = [0.823565, 0.0]`, `L = 0.339129`. Với `lr = 0.2` xuất hiện dao động zig-zag ở tọa độ thứ hai: `[[4.0, 2.0], [3.2, -1.6], [2.56, 1.28], [2.048, -1.024], [1.6384, 0.8192]]`.
3. **Phân loại Hessian và ứng dụng MSE (`n = 40`):** `H_convex` có `eigvals = [1.0, 9.0]`, `lr` tối đa ổn định `0.2222`; `H_saddle` có `eigvals = [-2.0, 2.0]` là điểm yên ngựa. Khi tối ưu MSE hồi quy 1 biến, 80 bước Gradient Descent (`lr = 0.1`) kéo loss từ `8.4235` xuống `0.0196`, học được `[w, b] = [2.4706, -0.9934]` sát cặp thật `[2.5, -1.0]`.

## Khi nào nên dùng và sai lầm thường gặp

Batch Gradient Descent phù hợp cho dữ liệu vừa phải khi muốn quỹ đạo ổn định và làm nền tảng để học SGD, Mini-batch hay Adam ở khóa sau. Tuy nhiên, nếu bài toán là hồi quy tuyến tính ít đặc trưng, giải trực tiếp bằng `np.linalg.solve` hoặc `lstsq` nhanh và chính xác hơn; còn với hàng triệu mẫu, cần chuyển sang Mini-batch Gradient Descent.

- **Chọn `lr` quá lớn**: Loss tăng vọt thành `inf` hoặc `nan`; hãy giảm tốc độ học đi `5` đến `10` lần.
- **Nhầm dấu thành `w + lr * grad`**: Biến thuật toán thành leo đồi (Gradient Ascent) làm loss tăng ngay từ bước đầu.
- **Không chuẩn hóa đặc trưng khác thang đo**: Làm hệ số điều kiện $\kappa$ tăng vọt, gây zig-zag và hội tụ cực chậm.
- **Nhầm vùng phẳng yên ngựa là cực tiểu toàn cục**: Trên hàm không lồi, $\lVert \nabla L \rVert_2$ nhỏ có thể chỉ đang đi qua điểm yên ngựa.

## AI Coding Practice

```text
Tôi muốn mô phỏng Gradient Descent cho hàm bậc hai lồi chặt L(w) = 0.5 * w^T A w - b^T w để minh họa ảnh hưởng của learning rate và điều chuẩn đặc trưng.
Hãy viết script Python dùng NumPy:
1. Kiểm tra A đối xứng, tính trị riêng bằng np.linalg.eigvalsh để tìm ngưỡng lr_max = 2 / lambda_max.
2. Chạy vòng lặp Gradient Descent có tol=1e-6, kiểm tra np.isfinite để phát hiện phân kỳ.
3. So sánh số bước hội tụ khi giữ nguyên điều kiện số kappa lớn và khi chuẩn hóa thang đo.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có dùng `np.linalg.eigvalsh` cho ma trận Hessian đối xứng thay vì `eig` không?
- [ ] Vòng lặp cập nhật có trừ gradient (`w - lr * grad`) và kiểm tra `np.isfinite` để tránh kẹt vô cực không?
- [ ] Hàm có gọi `.copy()` trên `w0` để không sửa trực tiếp mảng đầu vào của người gọi không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn): Lồi chặt, lồi mạnh và chứng minh ngưỡng hội tụ $2 / \lambda_{\max}$

Một hàm lồi ($\nabla^2 L \succeq 0$) đảm bảo không có cực tiểu địa phương tách biệt xấu hơn cực tiểu toàn cục, nhưng chưa chắc có nghiệm duy nhất (ví dụ hàm hằng hoặc đáy thung lũng phẳng dài). Khi hàm **lồi chặt** (chẳng hạn $\nabla^2 L(\theta) \succ 0$ trên toàn miền), cực tiểu toàn cục nếu tồn tại sẽ là duy nhất. Mạnh hơn nữa, hàm **lồi mạnh** với hệ số $\mu > 0$ ($\nabla^2 L(\theta) \succeq \mu I_d$) đảm bảo cực tiểu toàn cục luôn tồn tại, duy nhất và Gradient Descent hội tụ theo tốc độ hàm mũ.

Để thấy nguồn gốc ngưỡng $0 < \eta < \frac{2}{\lambda_{\max}}$, xét hàm bậc hai thuần nhất $L(w) = \frac{1}{2} w^\top H w$ với cực tiểu tại $w^* = 0$ và $H$ đối xứng xác định dương ($H = Q \Lambda Q^\top$). Quy tắc cập nhật là:

$$
w_{t+1} = w_t - \eta H w_t = (I - \eta H) w_t
$$

Chuyển sang hệ tọa độ các vector riêng của $H$ ($\tilde{w}_t = Q^\top w_t$), mỗi tọa độ thứ $i$ biến đổi độc lập theo $\tilde{w}_{t+1, i} = (1 - \eta \lambda_i) \tilde{w}_{t, i}$. Để dãy tiến về `0` khi $t \to \infty$, hệ số nhân phải có giá trị tuyệt đối nhỏ hơn `1` ở mọi trục: $\lvert 1 - \eta \lambda_i \rvert < 1 \iff 0 < \eta \lambda_i < 2$. Điều kiện chặt nhất rơi vào trị riêng lớn nhất $\lambda_{\max}$, cho ra đúng bất đẳng thức $0 < \eta < \frac{2}{\lambda_{\max}}$. Trong mạng neural không lồi nhiều chiều, xác suất mọi trị riêng tại điểm dừng đều cùng dấu dương rất thấp nên đa số điểm dừng thực chất là điểm yên ngựa, lý giải vì sao nhiễu từ Mini-batch SGD lại giúp thoát khỏi điểm yên ngựa hiệu quả.

## Tài liệu chính thức và tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (`mml`), *Mathematics for Machine Learning*, Chương 7: Continuous Optimization, Mục 7.1 và 7.3.
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (`d2l`), *Dive into Deep Learning*, Chương 11: Optimization Algorithms, Mục 11.1 (Optimization and Deep Learning), Mục 11.2 (Convexity) và Mục 11.3 (Gradient Descent).
- NumPy Developers (`numpy-docs`), *Linear algebra (`numpy.linalg`)*: `eigvalsh`, `norm`.
