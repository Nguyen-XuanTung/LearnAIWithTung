"""Lời giải bài tập CV-10: Chuẩn hóa ảnh BGR->RGB theo ImageNet và cấu hình Transfer Learning."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def bgr_uint8_to_imagenet_tensor(
    images_bgr: np.ndarray,
    mean: tuple[float, float, float] | np.ndarray = IMAGENET_MEAN,
    std: tuple[float, float, float] | np.ndarray = IMAGENET_STD,
) -> torch.Tensor:
    """Chuyển ảnh BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang tensor RGB (N, 3, H, W) float32 chuẩn ImageNet."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("images_bgr phải có kiểu uint8 trong đoạn [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có dạng (3,) và mọi phần tử std > 0.")

    # Đảo thứ tự kênh BGR -> RGB mà không phụ thuộc thứ tự gọi hàm bên ngoài
    rgb_float = arr[..., ::-1].astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    normalized = (nchw - mean_arr.reshape(1, 3, 1, 1)) / std_arr.reshape(1, 3, 1, 1)
    return torch.from_numpy(normalized)


def configure_transfer_model(
    model: nn.Module,
    unfreeze_prefixes: tuple[str, ...] | list[str] = (),
    head_prefix: str = "head",
    lr_backbone: float = 5e-4,
    lr_head: float = 5e-3,
) -> dict[str, object]:
    """Đóng băng/mở khóa theo tiền tố tầng, khóa BatchNorm đóng băng ở eval() và tạo param_groups."""
    if not isinstance(model, nn.Module):
        raise ValueError("model phải là một thực thể torch.nn.Module.")
    if lr_backbone <= 0 or lr_head <= 0:
        raise ValueError("lr_backbone và lr_head phải > 0.")

    prefixes = tuple(str(p).rstrip(".") for p in unfreeze_prefixes if str(p).strip())
    head_key = str(head_prefix).rstrip(".")
    named_params = list(model.named_parameters())
    head_params: list[nn.Parameter] = []
    backbone_params: list[nn.Parameter] = []

    for name, param in named_params:
        is_head = name == head_key or name.startswith(head_key + ".")
        is_unfrozen_bb = any(name == pfx or name.startswith(pfx + ".") for pfx in prefixes)
        if is_head:
            param.requires_grad = True
            head_params.append(param)
        elif is_unfrozen_bb:
            param.requires_grad = True
            backbone_params.append(param)
        else:
            param.requires_grad = False

    if not head_params:
        raise ValueError(f"Không tìm thấy tham số nào khớp với head_prefix='{head_prefix}'.")

    # Đặt các lớp BatchNorm không có tham số trainable sang chế độ eval() để tránh trôi running stats
    frozen_bn_eval_count = 0
    model.train()
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            mod_params = list(mod.parameters())
            if not any(p.requires_grad for p in mod_params):
                mod.eval()
                frozen_bn_eval_count += 1

    param_groups: list[dict[str, object]] = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": float(lr_backbone)})
    param_groups.append({"params": head_params, "lr": float(lr_head)})

    total_params = sum(p.numel() for _, p in named_params)
    trainable_params = sum(p.numel() for _, p in named_params if p.requires_grad)

    return {
        "param_groups": param_groups,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_bn_eval_count": int(frozen_bn_eval_count),
    }


if __name__ == "__main__":
    patch_bgr = np.full((5, 5, 3), fill_value=[90, 140, 50], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([40, 200, 180], dtype=np.uint8)
    tensor_out = bgr_uint8_to_imagenet_tensor(patch_bgr)

    demo_net = nn.Sequential()
    demo_net.add_module("stem", nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU()))
    demo_net.add_module("block2", nn.Sequential(nn.Conv2d(8, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU()))
    demo_net.add_module("pool", nn.AdaptiveAvgPool2d((1, 1)))
    demo_net.add_module("flat", nn.Flatten())
    demo_net.add_module("head", nn.Linear(16, 3))

    cfg_lp = configure_transfer_model(demo_net, unfreeze_prefixes=(), head_prefix="head")
    cfg_partial = configure_transfer_model(demo_net, unfreeze_prefixes=("block2",), head_prefix="head")

    print("tensor_shape:", tuple(tensor_out.shape))
    print("center_norm_rgb:", [round(float(v), 4) for v in tensor_out[0, :, 2, 2]])
    print("linear_probe:", {k: cfg_lp[k] for k in ("total_params", "trainable_params", "frozen_bn_eval_count")})
    print("partial_ft:", {k: cfg_partial[k] for k in ("total_params", "trainable_params", "frozen_bn_eval_count")})
    print("partial_lrs:", [g["lr"] for g in cfg_partial["param_groups"]])


def fixed_frozen_bn_epoch_step(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    opt: torch.optim.Optimizer,
) -> float:
    """Thực hiện bước train nhưng giữ các BatchNorm đóng băng ở .eval() để running_mean không bị trôi."""
    model.train()
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if not any(p.requires_grad for p in mod.parameters()):
                mod.eval()
    opt.zero_grad()
    loss = nn.functional.cross_entropy(model(x_batch), y_batch)
    loss.backward()
    opt.step()
    first_bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    return round(float(torch.linalg.vector_norm(first_bn.running_mean).item()), 6)


def select_transfer_strategy(n_train_per_class: int, domain_shift: str) -> dict[str, object]:
    """Chọn chế độ Transfer Learning chuẩn theo quy mô dữ liệu đích và độ lệch miền."""
    if domain_shift not in {"low", "high"}:
        raise ValueError("domain_shift phải thuộc {'low', 'high'}.")
    if n_train_per_class < 200 and domain_shift == "low":
        return {"regime": "linear_probe", "freeze_backbone": True, "lr_backbone": 0.0}
    if n_train_per_class < 200 and domain_shift == "high":
        return {"regime": "partial_ft", "freeze_backbone": False, "lr_backbone": 5e-4}
    return {"regime": "full_ft", "freeze_backbone": False, "lr_backbone": 2e-4}


if __name__ == "__main__":
    torch.manual_seed(42)
    cfg_lp2 = configure_transfer_model(demo_net, unfreeze_prefixes=(), head_prefix="head")
    opt_lp2 = torch.optim.AdamW(cfg_lp2["param_groups"])
    bn_drift = fixed_frozen_bn_epoch_step(demo_net, torch.ones((2, 3, 8, 8)) * 5.0, torch.tensor([0, 1]), opt_lp2)
    print("ex2_bn_mean_norm:", bn_drift)
    print("ex3:", select_transfer_strategy(80, "high"), select_transfer_strategy(1200, "low"))
