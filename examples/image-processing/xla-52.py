"""XLA-52: Từ MATLAB sang Python (giáo trình phụ lục B, tr.254-275).

Mỗi ví dụ MATLAB B.1-B.16 của sách được viết lại bằng NumPy, SciPy, OpenCV và scikit-image, trên ảnh
camera (Lav Varshney, CC0) và ảnh coffee (Rachel Michetti, CC0). Những chỗ MATLAB và Python khác nhau được
đo bằng mã. Quy tắc của MATLAB lấy từ tài liệu MathWorks (nguồn matlab-docs): số nguyên làm tròn về số gần
nhất, nửa thì ra xa 0, và bão hòa ở hai đầu; imfilter mặc định là tương quan, đệm 0, trả về cùng kiểu với
ảnh vào. Chúng tôi không chạy MATLAB; các hàm matlab_* dưới đây mô phỏng các quy tắc đó.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage import color  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CAMERA = ROOT / "public/images/xla/camera.png"
COFFEE = ROOT / "public/images/xla/samples/coffee.png"


def matlab_round(x: np.ndarray) -> np.ndarray:
    """Làm tròn về số nguyên gần nhất, nửa thì ra xa 0, như MATLAB khi đổi sang kiểu số nguyên."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def matlab_uint8(x: np.ndarray) -> np.ndarray:
    """uint8(x) của MATLAB: làm tròn rồi bão hòa về 0..255."""
    return np.clip(matlab_round(np.asarray(x, dtype=float)), 0, 255).astype(np.uint8)


def matlab_imfilter(f: np.ndarray, h: np.ndarray) -> np.ndarray:
    """imfilter(f, h) mặc định: tương quan, ngoài ảnh coi là 0, ảnh uint8 vào thì uint8 ra."""
    g = ndimage.correlate(f.astype(float), np.asarray(h, dtype=float), mode="constant", cval=0.0)
    return matlab_uint8(g) if f.dtype == np.uint8 else g


f = np.asarray(Image.open(CAMERA).convert("L"))           # uint8, như imread của MATLAB


# === SNIPPET: matrix | Ví dụ B.1: biến và ma trận ===
x, y, z = 10, 20, 30
A = np.array([[5, 10, 15]])                               # A = [5 10 15], hàng 1 x 3
B = np.array([[x, y, z]]).T                               # B = [x y z]', cột 3 x 1
C = np.vstack([[3, 2, 8], B.T, A])                        # C = [3 2 8; B'; A]
D = A @ B                                                 # D = A*B, nhân ma trận
E = B @ A                                                 # E = B*A
F = 2 * E
G = F * E                                                 # G = F.*E, nhân từng phần tử
print("C =")
print(C)
print(f"D = A @ B = {D}, cỡ {D.shape}")
print(f"E = B @ A có cỡ {E.shape}")
print(f"G[0, 0] = {G[0, 0]} = 2 x 50 x 50")


# === SNIPPET: index | Chỉ số từ 0 và thứ tự đọc ma trận ===
M = np.array([[1, 2, 3], [4, 5, 6]])
print(f"M(2,3) của MATLAB là M[1, 2] = {M[1, 2]}")
print(f"M(end,end) là M[-1, -1] = {M[-1, -1]}")
print(f"M(:) đọc theo cột: {M.ravel(order='F')}")
print(f"M.ravel() đọc theo hàng: {M.ravel()}")
print(f"ảnh camera: cỡ {f.shape}, kiểu {f.dtype}")


# === SNIPPET: uint8 | Ví dụ B.5: số học trên ảnh uint8 ===
v = np.array([3, 4, 255], dtype=np.uint8)
print(f"v = {v}")
print(f"v / 2  (Python):  {v / 2}")
print(f"v // 2 (Python):  {v // 2}")
print(f"v./2   (MATLAB):  {matlab_uint8(v / 2)}")
w = np.array([1.9, 2.5, 300.0, -3.0])
print(f"uint8(w) (MATLAB): {matlab_uint8(w)}")
print(f"np.clip + astype:  {np.clip(w, 0, 255).astype(np.uint8)}")
print(f"np.round([0.5, 1.5, 2.5]) = {np.round([0.5, 1.5, 2.5])}")
print(f"matlab_round(...)        = {matlab_round(np.array([0.5, 1.5, 2.5]))}")
u = np.array([250, 100], dtype=np.uint8)
print(f"u + 10 (Python):   {u + 10}")
print(f"u + 10 (MATLAB):   {matlab_uint8(u.astype(float) + 10)}")
half_py, half_ml = f // 2, matlab_uint8(f / 2)
print(f"f//2 khác f./2 ở {np.mean(half_py != half_ml):.1%} số điểm")
bright_wrap = f + np.uint8(60)                             # tràn số: quay vòng
bright_sat = matlab_uint8(f.astype(float) + 60)           # bão hòa ở 255
print(f"cộng 60: {np.mean(bright_wrap < f):.1%} số điểm bị tối đi")


# === SNIPPET: read | Ví dụ B.4: đọc và hiện ảnh ===
rgb_pil = np.asarray(Image.open(COFFEE).convert("RGB"))
bgr_cv = cv2.imread(str(COFFEE))                          # OpenCV đọc theo thứ tự B, G, R
print(f"Pillow: cỡ {rgb_pil.shape}, kênh 0 là R")
print(f"OpenCV kênh 0 = Pillow kênh 2: {np.array_equal(bgr_cv[..., 0], rgb_pil[..., 2])}")
print(f"cvtColor BGR2RGB = Pillow: {np.array_equal(cv2.cvtColor(bgr_cv, cv2.COLOR_BGR2RGB), rgb_pil)}")
low = (f.astype(float) * 0.3 + 90).astype(np.uint8)       # ảnh tối màu, xám 90..166
fig, ax = plt.subplots()
print(f"plt.imshow tự co giãn: clim = {ax.imshow(low, cmap='gray').get_clim()}")
print(f"ghi vmin, vmax: clim = {ax.imshow(low, cmap='gray', vmin=0, vmax=255).get_clim()}")
plt.close(fig)


# === SNIPPET: stretch | Ví dụ B.6: kéo giãn tương phản ===
r1, s1, r2, s2 = 0.35, 0.05, 0.65, 0.95                  # hai điểm uốn (r1, s1), (r2, s2)
nf = low / 255.0                                           # double(f)/255
ng = (nf - r1) / (r2 - r1) * (s2 - s1) + s1                # đoạn giữa, như mã MATLAB
ng[nf < r1] = nf[nf < r1] * s1 / r1                        # ng(nf<r1) = ...
ng[nf > r2] = (nf[nf > r2] - r2) * (1 - s2) / (1 - r2) + s2
ng_interp = np.interp(nf, [0, r1, r2, 1], [0, s1, s2, 1]) # cùng việc, một dòng
stretched = matlab_uint8(ng * 255)                         # uint8(ng*255)
print(f"ảnh vào:  xám {low.min()}..{low.max()}")
print(f"np.interp cho cùng kết quả: {np.allclose(ng, ng_interp)}")
print(f"ảnh ra:   xám {stretched.min()}..{stretched.max()}")


# === SNIPPET: slice | Ví dụ B.7: tách ngưỡng hai mức ===
TA, TB = 100, 160
sliced = np.zeros_like(f)                                  # g = uint8(zeros(size(f)))
sliced[f < TB] = 255                                       # g(f<B) = 255
sliced[f < TA] = 10                                        # g(f<A) = 10
for level in (10, 255, 0):
    print(f"giá trị {level:3d}: {np.mean(sliced == level):6.1%} số điểm")


# === SNIPPET: filter | Ví dụ B.3, B.8: cửa sổ lọc và imfilter ===
h_avr9 = np.ones((3, 3)) / 9                               # 1/9*[1 1 1;1 1 1;1 1 1]
k = np.exp(-(np.arange(5) - 2) ** 2 / 2.0)                 # fspecial('gaussian', 5, 1)
h_gauss = np.outer(k, k) / np.outer(k, k).sum()
print(f"Gaussian 5 x 5, tâm {h_gauss[2, 2]:.4f}, tổng {h_gauss.sum():.4f}")
ml = matlab_imfilter(f, h_avr9)
cv = cv2.filter2D(f, -1, h_avr9)                           # mặc định phản xạ ở biên
sp = matlab_uint8(ndimage.correlate(f.astype(float), h_avr9, mode="reflect"))
print(f"imfilter, ở góc: {ml[0, 0]}; cv2.filter2D: {cv[0, 0]}")
print(f"bên trong: khác tối đa {np.abs(ml[1:-1, 1:-1].astype(int) - cv[1:-1, 1:-1]).max()}")
cv_const = cv2.filter2D(f, -1, h_avr9, borderType=cv2.BORDER_CONSTANT)
print(f"BORDER_CONSTANT = imfilter: {np.array_equal(cv_const, ml)}")
h11 = np.ones((11, 11)) / 121
frame_zero = matlab_imfilter(f, h11)
frame_reflect = cv2.filter2D(f, -1, h11)
print("cửa sổ 11 x 11, trung bình cột đầu:")
print(f"  đệm 0 {frame_zero[:, 0].mean():.1f}, phản xạ {frame_reflect[:, 0].mean():.1f}")


# === SNIPPET: sobel | Ví dụ B.9: Sobel và kiểu uint8 ===
hc = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
hr = hc.T
Gc = ndimage.correlate(f.astype(float), hc, mode="nearest")    # tính bằng số thực từ đầu
Gr = ndimage.correlate(f.astype(float), hr, mode="nearest")
mag = matlab_uint8(np.sqrt(Gc ** 2 + Gr ** 2))
Gc8 = matlab_imfilter(f, hc).astype(float)                     # double(imfilter(f,hc)): âm đã thành 0
Gr8 = matlab_imfilter(f, hr).astype(float)
mag8 = matlab_uint8(np.sqrt(Gc8 ** 2 + Gr8 ** 2))
edge = mag > 100
print(f"điểm cạnh mạnh (> 100): {edge.sum()}")
print(f"  giữ được khi lọc trên uint8: {np.mean(mag8[edge] > 100):.1%}")
print(f"Gc âm ở {np.mean(Gc < 0):.1%} số điểm")
conv = ndimage.convolve(f.astype(float), hc, mode="nearest")
print(f"tích chập = -tương quan: {np.allclose(conv, -Gc)}")


# === SNIPPET: morph | Ví dụ B.10: opening rồi closing ===
T = 100
bf = np.where(f > T, 255, 0).astype(np.uint8)              # bf(f>T)=255; bf(f<=T)=0
rng = np.random.default_rng(7)
noisy = bf.copy()
flip = rng.random(f.shape) < 0.03                          # đảo 3% số điểm làm nhiễu
noisy[flip] = 255 - noisy[flip]
se = np.ones((3, 3), dtype=np.uint8)
cleaned = cv2.morphologyEx(cv2.morphologyEx(noisy, cv2.MORPH_OPEN, se), cv2.MORPH_CLOSE, se)
print("tỉ lệ điểm khác ảnh nhị phân gốc:")
print(f"  có nhiễu {np.mean(noisy != bf):.1%}, sau lọc {np.mean(cleaned != bf):.1%}")


# === SNIPPET: histeq | Ví dụ B.11: cân bằng lược đồ xám ===
eq_cv = cv2.equalizeHist(low)
hist = np.bincount(low.ravel(), minlength=256)
cdf = np.cumsum(hist)
lut = matlab_round((cdf - cdf[hist > 0][0]) / (cdf[-1] - cdf[hist > 0][0]) * 255).astype(np.uint8)
print(f"ảnh vào: {len(np.unique(low))} mức xám, {low.min()}..{low.max()}")
print(f"cv2.equalizeHist: {len(np.unique(eq_cv))} mức, {eq_cv.min()}..{eq_cv.max()}")
print(f"trừ cdf nhỏ nhất, khác cv2: {np.abs(lut[low].astype(int) - eq_cv).max()}")
lut_course = matlab_round(cdf / cdf[-1] * 255).astype(np.uint8)     # s = round((L-1) T(r))
print(f"không trừ: mức tối nhất thành {lut_course[low.min()]}")


# === SNIPPET: freq | Ví dụ B.12: lọc Butterworth trong miền tần số ===
Fs = np.fft.fftshift(np.fft.fft2(f))                       # fftshift(fft2(f))
Mh, Nh = f.shape
u, w_ = np.ogrid[0:Mh, 0:Nh]
D = np.sqrt((u - Mh // 2) ** 2 + (w_ - Nh // 2) ** 2)    # gốc tần số ở chỉ số M//2 (tính từ 0)
H = 1 / (1 + (D / 30) ** (2 * 2))                         # D0 = 30, n = 2
back = np.fft.ifft2(np.fft.ifftshift(Fs * H))
# Phần ảo còn lại chỉ là sai số làm tròn của FFT float64, cỡ 1e-13; chữ số cụ thể đổi theo máy,
# nên so với ngưỡng 1e-9, vẫn nhỏ hơn rất xa một mức xám.
print(f"phần ảo lớn nhất nhỏ hơn 1e-9: {bool(np.abs(back.imag).max() < 1e-9)}")
smooth = matlab_uint8(back.real)                            # uint8(real(...))
D1 = np.sqrt((u + 1 - Mh / 2) ** 2 + (w_ + 1 - Nh / 2) ** 2)    # tâm đặt ở M/2 theo chỉ số từ 1
back1 = np.fft.ifft2(np.fft.ifftshift(Fs / (1 + (D1 / 30) ** 4)))
print(f"tâm lệch một mẫu: phần ảo tới {np.abs(back1.imag).max():.1f}")
print(f"ảnh ra khác nhau tối đa {np.abs(matlab_uint8(back1.real).astype(int) - smooth).max()} mức")
print(f"độ lệch chuẩn: vào {f.std():.1f}, ra {smooth.std():.1f}")


# === SNIPPET: color | Ví dụ B.13, B.14: tách kênh và làm mượt ảnh màu ===
fR, fG, fB = rgb_pil[..., 0], rgb_pil[..., 1], rgb_pil[..., 2]   # f(:,:,1), f(:,:,2), f(:,:,3)
print(f"ndim = {rgb_pil.ndim}")
print(f"trung bình R, G, B: {fR.mean():.0f}, {fG.mean():.0f}, {fB.mean():.0f}")
h25 = np.ones((5, 5)) / 25
smooth_rgb = np.stack([matlab_imfilter(c, h25) for c in (fR, fG, fB)], axis=-1)
smooth_cv = cv2.blur(rgb_pil, (5, 5))                     # cả ba kênh một lần, biên phản xạ
inner = (slice(2, -2), slice(2, -2))
print(f"từng kênh = cv2.blur: {np.abs(smooth_rgb[inner].astype(int) - smooth_cv[inner]).max() <= 1}")


# === SNIPPET: hsv | Ví dụ B.15, B.16: làm việc trong HSV ===
pure = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
print("skimage H: " + ", ".join(f"{h:.4f}" for h in color.rgb2hsv(pure)[0, :, 0]))
print("cv2 H:     " + ", ".join(str(h) for h in cv2.cvtColor(pure, cv2.COLOR_RGB2HSV)[0, :, 0]))
print(f"cv2 S, V của đỏ: {cv2.cvtColor(pure, cv2.COLOR_RGB2HSV)[0, 0, 1:]}")
hsv = color.rgb2hsv(rgb_pil)                               # như rgb2hsv: mọi kênh trong [0, 1]
hsv_dark = hsv.copy()
hsv_dark[..., 2] /= 2                                      # gHSV(:,:,3) = fHSV(:,:,3)./2
dark = matlab_uint8(color.hsv2rgb(hsv_dark) * 255)
print(f"giảm V: trung bình {rgb_pil.mean():.1f} thành {dark.mean():.1f}")
colourful = hsv[..., 1] > 0.2                             # bỏ các điểm gần xám, H không có nghĩa
dh = np.abs(color.rgb2hsv(dark)[..., 0] - hsv[..., 0])[colourful]
dh = np.minimum(dh, 1 - dh)                                # H là góc: 0 và 1 là cùng một màu
print(f"H lệch dưới 0.02: {np.mean(dh < 0.02):.1%} số điểm")


# === SNIPPET: check | Tự kiểm tra ===
p200 = np.array([200], dtype=np.uint8)
print(f"câu 1: Python {p200 + 100}, MATLAB {matlab_uint8(p200.astype(float) + 100)}")
g15 = np.clip(np.floor(f.astype(float) * 1.5 + 0.5), 0, 255).astype(np.uint8)
print(f"câu 2: khớp uint8(double(f)*1.5): {np.array_equal(g15, matlab_uint8(f * 1.5))}")
cup = rgb_pil[200, 100]                                    # một điểm trên đĩa lót màu đỏ
print(f"câu 3: điểm {tuple(int(c) for c in cup)} hiện thành {tuple(int(c) for c in bgr_cv[200, 100])}")
