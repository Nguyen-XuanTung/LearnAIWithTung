"""NLP-11: Fine-tuning mô hình ngôn ngữ (Full vs LoRA) và Tìm kiếm ngữ nghĩa."""

from __future__ import annotations

import time
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    return rng


# === SNIPPET: lora_linear_layer | Cài đặt LoRALinear và gộp trọng số khi suy luận ===
class LoRALinear(nn.Module):
    """Lớp tuyến tính áp dụng Low-Rank Adaptation (LoRA).

    Giữ nguyên trọng số gốc W_0 (đóng băng), học phần bù hạng thấp:
    h = W_0 x + (alpha / r) * B @ A @ x
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 8.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank của LoRA phải là số nguyên dương.")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.merged = False

        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            lora_delta = (x @ self.lora_A.t()) @ self.lora_B.t()
            out = out + self.scaling * lora_delta
        return out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Gộp (alpha / r) * B @ A vào W_0 để suy luận không tăng độ trễ."""
        if not self.merged:
            delta_w = self.scaling * (self.lora_B @ self.lora_A)
            self.base.weight.add_(delta_w)
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        """Tách lại trọng số LoRA nếu cần tiếp tục huấn luyện."""
        if self.merged:
            delta_w = self.scaling * (self.lora_B @ self.lora_A)
            self.base.weight.sub_(delta_w)
            self.merged = False


def verify_lora_hand_example() -> None:
    """Kiểm chứng ví dụ tính tay LoRA với d_in=4, d_out=4, r=1, alpha=2."""
    layer = LoRALinear(in_features=4, out_features=4, rank=1, alpha=2.0, bias=False)
    with torch.no_grad():
        layer.base.weight.copy_(torch.eye(4))
        x = torch.tensor([[2.0, 1.0, 0.0, 2.0]])
        init_diff = (layer(x) - layer.base(x)).abs().max().item()

        layer.lora_A.copy_(torch.tensor([[1.0, 0.0, -1.0, 0.5]]))
        layer.lora_B.copy_(torch.tensor([[0.5], [-0.5], [0.0], [1.0]]))
        out_unmerged = layer(x).clone()

        layer.merge_weights()
        out_merged = layer(x).clone()
        merge_diff = (out_unmerged - out_merged).abs().max().item()
        layer.unmerge_weights()

    frozen_params = sum(p.numel() for p in layer.base.parameters())
    trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    print(f"[Hand Check LoRA] Step-0 diff (B=0): {init_diff:.6f}")
    print(f"[Hand Check LoRA] Output h: {out_unmerged.squeeze(0).tolist()}")
    print(f"[Hand Check LoRA] Merge max_abs_diff: {merge_diff:.8f}")
    print(f"[Hand Check LoRA] Frozen params={frozen_params}, Trainable LoRA params={trainable_params}")

    d_model, r_std = 768, 8
    full_w = d_model * d_model
    lora_w = r_std * (d_model + d_model)
    print(
        f"[Scale Check d=768, r=8] Full W_0={full_w:,} | LoRA (A+B)={lora_w:,} "
        f"({100.0 * lora_w / full_w:.2f}%)"
    )


# === SNIPPET: masked_pooling_and_infonce | Masked Mean Pooling, Cosine Similarity và InfoNCE ===
def masked_mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Tính trung bình cộng có mặt nạ trên các token thật, bỏ qua [PAD].

    token_embeddings: (N, T, d)
    attention_mask:   (N, T) với 1 cho token thật, 0 cho [PAD]
    """
    mask_expanded = attention_mask.unsqueeze(-1).type_as(token_embeddings)
    summed = torch.sum(token_embeddings * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return summed / counts


def infonce_loss(
    query_embeds: torch.Tensor,
    doc_embeds: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """Hàm mất mát InfoNCE (Multiple Negatives Ranking Loss) theo cặp trong batch."""
    if temperature <= 0.0:
        raise ValueError("temperature phải > 0.")
    q_norm = F.normalize(query_embeds, p=2, dim=-1)
    d_norm = F.normalize(doc_embeds, p=2, dim=-1)
    logits = (q_norm @ d_norm.t()) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def compute_retrieval_metrics(
    sim_matrix: np.ndarray,
    gold_doc_indices: list[int],
    ks: tuple[int, ...] = (1, 3),
) -> dict[str, float]:
    """Tính Recall@k và MRR trên ma trận độ tương đồng (num_queries, num_docs)."""
    n_queries = sim_matrix.shape[0]
    ranked_indices = np.argsort(-sim_matrix, axis=1)
    recalls = {f"R@{k}": 0.0 for k in ks}
    mrr_total = 0.0

    for i, gold_idx in enumerate(gold_doc_indices):
        ranking = ranked_indices[i]
        rank_pos = int(np.where(ranking == gold_idx)[0][0]) + 1
        mrr_total += 1.0 / rank_pos
        for k in ks:
            if rank_pos <= k:
                recalls[f"R@{k}"] += 1.0

    metrics = {k: v / n_queries for k, v in recalls.items()}
    metrics["MRR"] = mrr_total / n_queries
    return metrics


def verify_pooling_and_infonce_hand_example() -> None:
    """Kiểm chứng ví dụ tính tay Masked Mean Pooling và InfoNCE."""
    tok_emb = torch.tensor([[[1.0, 0.0], [1.0, 2.0], [2.0, -2.0], [2.0, -2.0]]])
    mask = torch.tensor([[1, 1, 0, 0]])
    unmasked = tok_emb.mean(dim=1).squeeze(0).tolist()
    masked = masked_mean_pool(tok_emb, mask).squeeze(0).tolist()

    u = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v = torch.tensor([[0.8, 0.6], [0.0, 1.0]])
    loss_val = infonce_loss(u, v, temperature=0.5).item()
    print(f"[Hand Check Pooling] Unmasked={unmasked}, Masked={masked}")
    print(f"[Hand Check InfoNCE] B=2, tau=0.5 -> loss={loss_val:.4f}")


# === SNIPPET: bi_encoder_and_mlm | Chuẩn hóa tiếng Việt, MiniBertEncoder và tiền huấn luyện MLM ===
def normalize_vi_text(text: str) -> list[str]:
    """Chuẩn hóa NFC, viết thường và tách token đơn giản cho thử nghiệm nội bộ."""
    text = unicodedata.normalize("NFC", text.lower().strip())
    for ch in ",.!?;:()[]\"'":
        text = text.replace(ch, " ")
    return [tok for tok in text.split() if tok]


def build_vietnamese_faq_dataset() -> tuple[
    list[str],
    list[tuple[str, int]],
    list[tuple[str, int]],
    list[tuple[str, int]],
    list[str],
    list[str],
    list[str],
]:
    """Tạo bộ tài liệu học vụ tiếng Việt, ngữ liệu MLM không nhãn, cùng tập Train/Val/Test và OOS."""
    # Mỗi mục: (tài liệu chuẩn, [3 câu train], [1 câu val chọn ngưỡng], [2 câu test đồng nghĩa])
    records = [
        ("sinh_viên quên mật_khẩu cổng thông_tin cần xác_thực email để cấp lại",
         ["mất password hệ_thống phải khôi_phục thế_nào", "không nhớ mã_khóa truy_cập tài_khoản thì lấy lại ở đâu", "đặt lại mật_khẩu mới qua hòm thư điện_tử"],
         ["cách khôi_phục mã_khóa truy_cập khi quên password"],
         ["tôi bị kẹt ngoài tài_khoản vì mất password", "xin hỗ_trợ mở khóa truy_cập do không nhớ mã đăng_nhập"]),
        ("thời_hạn nộp học_phí học_kỳ mới qua chuyển_khoản ngân_hàng trước tuần ba",
         ["hạn cuối đóng tiền học kỳ này là lúc nào", "thanh_toán lệ_phí đào_tạo trực_tuyến qua app ngân_hàng", "bao_giờ hết hạn chuyển khoản tiền trường"],
         ["nộp lệ_phí đào_tạo qua app ngân_hàng hạn chót khi nào"],
         ["trễ ngày đóng tiền học có bị khóa lớp không", "lịch thu chi_phí đào_tạo đầu kỳ kết_thúc khi nào"]),
        ("thủ_tục bảo_lưu kết_quả học_tập yêu_cầu đơn xin nghỉ có xác_nhận cố_vấn",
         ["muốn tạm dừng học một năm để giữ điểm đã thi", "xin tạm hoãn tiến_độ đào_tạo cần chữ_ký thầy chủ_nhiệm", "quy_trình nghỉ tạm thời vẫn giữ nguyên kết_quả"],
         ["tạm hoãn tiến_độ đào_tạo có cần chữ_ký cố_vấn không"],
         ["làm hồ_sơ tạm nghỉ một năm vẫn giữ điểm cũ", "tôi muốn hoãn chương_trình học mà không mất thành_tích"]),
        ("đăng_ký tín_chỉ môn tự_chọn mở trên trang web vào tối thứ năm",
         ["mấy giờ cổng chọn học_phần bắt_đầu mở", "lịch ghi_danh các lớp tự_chọn diễn ra tối nào", "vào hệ_thống ghép thời_khóa_biểu giữ chỗ lớp học"],
         ["lịch mở cổng chọn học_phần tự_chọn diễn ra buổi tối nào"],
         ["tối nay vào ghi_danh giữ chỗ các lớp học_phần được chưa", "khi nào cổng ghép thời_khóa_biểu mở cho khóa mới"]),
        ("quy_định dự thi cuối kỳ bắt_buộc tham_gia tối_thiểu tám_mươi phần_trăm buổi học",
         ["nghỉ học quá nhiều buổi có bị cấm làm bài kiểm_tra không", "điều_kiện chuyên_cần để đủ tư_cách vào phòng thi hết môn", "vắng mặt bao_nhiêu tiết thì mất quyền thi kết_thúc"],
         ["nghỉ quá nhiều tiết có mất quyền vào phòng thi hết môn"],
         ["vắng mặt nhiều tiết trên lớp có bị cấm kiểm_tra hết môn", "tỷ_lệ chuyên_cần tối_thiểu để được vào phòng kiểm_tra"]),
        ("nhận bảng điểm chính_thức có dấu đỏ tại phòng đào_tạo tầng hai",
         ["lấy bản in tổng_kết kết_quả các môn có mộc đỏ ở đâu", "xin phiếu chứng_nhận điểm số bản cứng nộp hồ_sơ", "văn_phòng tầng hai cấp giấy xác_nhận kết_quả học"],
         ["phòng nào cấp bản cứng xác_nhận điểm số có dấu đỏ"],
         ["cần in giấy tổng_kết điểm các môn có mộc đỏ xin việc", "lên đâu lấy bản cứng phiếu chứng_nhận thành_tích học"]),
        ("mạng wifi ký_túc_xá sử_dụng mã_số sinh_viên làm tên truy_cập nội_bộ",
         ["kết_nối internet không dây ở khu nội_trú bằng tài_khoản gì", "bắt sóng mạng trong tòa nhà ở nội_trú cần nhập gì", "tên đăng_nhập mạng không dây phòng ở sinh_viên"],
         ["nhập tên truy_cập gì để kết_nối internet không dây khu nội_trú"],
         ["về khu nội_trú muốn bắt sóng internet không dây cần nhập gì", "tài_khoản dùng để vào mạng ở tòa nhà phòng ở"]),
        ("báo_cáo thực_tập doanh_nghiệp cần kèm giấy đánh_giá của người hướng_dẫn",
         ["đi làm thực_tế ở công_ty xong phải xin nhận_xét nộp khoa", "cuốn thu_hoạch nghề_nghiệp thiếu xác_nhận của mentor có sao không", "hồ_sơ tổng_kết kỳ làm_việc tại hãng phần_mềm"],
         ["hồ_sơ tổng_kết kỳ làm_việc tại công_ty cần nhận_xét của ai"],
         ["hoàn_thành kỳ làm_việc ở công_ty cần xin nhận_xét từ mentor", "nộp cuốn thu_hoạch thực_tế nghề_nghiệp cho bộ_môn gồm gì"]),
        ("đồ_án tốt_nghiệp phải nộp mã nguồn lên kho lưu_trữ git trước ngày bảo_vệ",
         ["trước hôm thuyết_trình khóa_luận cần đẩy source code lên đâu", "hạn chót bàn_giao chương_trình lập_trình cho hội_đồng chấm", "gửi mã phần_mềm khóa_luận cuối khóa lên máy_chủ"],
         ["nộp mã phần_mềm khóa_luận cuối khóa lên máy_chủ nào trước bảo_vệ"],
         ["trước lúc thuyết_trình khóa_luận cần gửi source code ở đâu", "bàn_giao chương_trình đã lập_trình cho hội_đồng chấm điểm"]),
        ("thư_viện cho phép mượn tối_đa năm giáo_trình trong vòng hai tuần",
         ["được cầm bao_nhiêu quyển sách tham_khảo về nhà đọc", "quá hạn mười bốn ngày chưa trả tài_liệu giấy có bị phạt", "giới_hạn số cuốn tài_liệu giấy được mang về từ kho sách"],
         ["được mang về tối_đa bao_nhiêu quyển sách tham_khảo từ kho sách"],
         ["mang tối_đa mấy quyển tài_liệu giấy về nhà trong mười bốn ngày", "quá hai tuần chưa trả lại sách tham_khảo từ kho sách"]),
        ("học_bổng khuyến_khích xét dựa trên điểm trung_bình tích_lũy và rèn_luyện",
         ["cần đạt gpa và hạnh_kiểm thế_nào để nhận tiền thưởng thành_tích", "tiêu_chí cấp trợ_cấp xuất_sắc mỗi kỳ tính sao", "cách xét thưởng tài_chính dựa vào gpa và hoạt_động"],
         ["tiền thưởng thành_tích học_kỳ xét theo gpa và hạnh_kiểm nào"],
         ["đạt mức gpa và hạnh_kiểm nào thì nhận trợ_cấp thành_tích cao", "tiêu_chí xét tiền thưởng xuất_sắc mỗi học_kỳ"]),
        ("đơn phúc_khảo bài thi viết nộp trong bảy ngày sau khi công_bố điểm",
         ["thấy điểm chấm thấp muốn nhờ giảng_viên xem lại bài làm", "trong vòng một tuần sau khi biết kết_quả có xin chấm lại được", "quy_trình đề_nghị kiểm_tra lại bài tự_luận"],
         ["trong một tuần sau khi công_bố điểm có đề_nghị chấm lại được"],
         ["muốn nhờ chấm lại bài tự_luận trong vòng một tuần được không", "thủ_tục xin xem xét lại kết_quả bài làm sau bảy ngày"]),
    ]

    docs = [r[0] for r in records]
    train_pairs = [(q, idx) for idx, (_, tr_list, _, _) in enumerate(records) for q in tr_list]
    val_pairs = [(q, idx) for idx, (_, _, va_list, _) in enumerate(records) for q in va_list]
    test_pairs = [(q, idx) for idx, (_, _, _, te_list) in enumerate(records) for q in te_list]

    # Ngữ liệu không nhãn phục vụ pretraining MLM giúp mô hình học ngữ cảnh đồng nghĩa
    unlabeled_contexts = [
        "quên mật_khẩu và mất password đều cần khôi_phục tài_khoản qua email",
        "mã_khóa truy_cập hay mật_khẩu đăng_nhập dùng để vào cổng thông_tin",
        "nộp học_phí và đóng tiền học hoặc lệ_phí đào_tạo qua ngân_hàng",
        "chi_phí đào_tạo đầu kỳ thanh_toán bằng chuyển_khoản trước hạn cuối",
        "bảo_lưu kết_quả học_tập nghĩa là tạm dừng học hoặc tạm hoãn để giữ điểm",
        "đơn xin nghỉ tạm thời cần chữ_ký cố_vấn hoặc thầy chủ_nhiệm",
        "đăng_ký tín_chỉ môn tự_chọn giống với ghi_danh giữ chỗ lớp học_phần",
        "ghép thời_khóa_biểu trên trang web diễn ra vào buổi tối",
        "dự thi cuối kỳ đòi_hỏi chuyên_cần không vắng mặt quá nhiều tiết",
        "cấm kiểm_tra hết môn nếu nghỉ học vượt quá quy_định buổi học",
        "bảng điểm có dấu đỏ chính là giấy tổng_kết điểm có mộc đỏ bản cứng",
        "phòng đào_tạo cấp phiếu chứng_nhận thành_tích học và kết_quả các môn",
        "wifi ký_túc_xá là internet không dây trong khu nội_trú tòa nhà ở",
        "bắt sóng mạng nội_bộ dùng mã_số sinh_viên làm tên đăng_nhập",
        "báo_cáo thực_tập doanh_nghiệp tức là cuốn thu_hoạch thực_tế công_ty",
        "giấy đánh_giá của người hướng_dẫn giống nhận_xét từ mentor hãng phần_mềm",
        "đồ_án tốt_nghiệp hay khóa_luận cuối khóa phải bàn_giao mã nguồn source code",
        "đẩy chương_trình lập_trình lên git trước hôm thuyết_trình hội_đồng chấm",
        "thư_viện kho sách cho mượn giáo_trình sách tham_khảo tài_liệu giấy",
        "thời_hạn hai tuần tương_đương mười bốn ngày phải trả lại sách",
        "học_bổng khuyến_khích là tiền thưởng trợ_cấp thành_tích xuất_sắc",
        "xét theo điểm trung_bình tích_lũy gpa cùng điểm rèn_luyện hạnh_kiểm",
        "đơn phúc_khảo bài thi viết là xin chấm lại xem xét lại bài tự_luận",
        "thời_hạn bảy ngày tức một tuần sau khi biết điểm bài làm",
        "dự_báo thời_tiết cuối tuần mưa nắng ở hà_nội và sài_gòn",
        "quán bún chả canh chua cá lóc là món ăn ngon tại nhà",
        "tỷ_số trận bóng_đá giữa hai đội tuyển tối qua",
        "giá vé máy_bay du_lịch đà_nẵng và cách trồng cây sen đá ban_công",
    ]

    val_oos = [
        "nhiệt_độ ngày_mai ở đà_lạt có lạnh và mưa phùn không",
        "công_thức nấu phở bò gia_truyền tại nhà ngon nhất",
        "kết_quả giải ngoại_hạng anh vòng đấu cuối tuần trước",
        "lịch tàu hỏa từ hà_nội vào huế dịp lễ sắp tới",
    ]
    out_of_scope = [
        "dự_báo thời_tiết cuối tuần này tại hà_nội có mưa không",
        "quán bún chả nào ngon và rẻ gần ngã tư sở",
        "tỷ_số trận bóng_đá tối qua giữa hai đội tuyển là bao_nhiêu",
        "cách nấu canh chua cá lóc đơn_giản tại nhà",
        "giá vé máy_bay từ sài_gòn ra đà_nẵng tháng sau",
        "hướng_dẫn trồng cây sen đá trên ban_công ít nắng",
    ]
    return docs, train_pairs, val_pairs, test_pairs, unlabeled_contexts, val_oos, out_of_scope


class TransformerBlockWithLoRA(nn.Module):
    """Khối Transformer Encoder Pre-LN tích hợp LoRALinear ở Attention và FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, lora_rank: int = 4, lora_alpha: float = 8.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)
        self.k_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)
        self.v_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)
        self.out_proj = LoRALinear(d_model, d_model, rank=lora_rank, alpha=lora_alpha)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = LoRALinear(d_model, d_ff, rank=lora_rank, alpha=lora_alpha)
        self.fc2 = LoRALinear(d_ff, d_model, rank=lora_rank, alpha=lora_alpha)

    def _self_attention(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / np.sqrt(self.d_k)
        key_mask = (attn_mask == 0).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_mask, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        ctx = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(ctx)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self._self_attention(self.norm1(x), attn_mask)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class MiniBertEncoder(nn.Module):
    """Mô hình Transformer Encoder thu gọn hỗ trợ MLM pretraining và Bi-Encoder fine-tuning."""

    def __init__(
        self,
        vocab_size: int,
        max_len: int = 24,
        d_model: int = 48,
        n_heads: int = 4,
        d_ff: int = 96,
        n_layers: int = 1,
        lora_rank: int = 6,
        lora_alpha: float = 12.0,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [
                TransformerBlockWithLoRA(d_model, n_heads, d_ff, lora_rank=lora_rank, lora_alpha=lora_alpha)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.mlm_head = nn.Linear(d_model, vocab_size)

    def encode_tokens(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        h = self.token_emb(input_ids) + self.pos_emb(pos_ids)
        for block in self.blocks:
            h = block(h, attention_mask)
        return self.final_norm(h)

    def encode_sentence(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_h = self.encode_tokens(input_ids, attention_mask)
        pooled = masked_mean_pool(token_h, attention_mask)
        return F.normalize(pooled, p=2, dim=-1)


def encode_texts_to_tensors(
    texts: list[str], vocab: dict[str, int], max_len: int = 24
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chuyển danh sách câu thành (input_ids, attention_mask) có đệm [PAD]=0."""
    pad_id = vocab["[PAD]"]
    unk_id = vocab["[UNK]"]
    cls_id = vocab["[CLS]"]
    ids_batch: list[list[int]] = []
    mask_batch: list[list[int]] = []
    for text in texts:
        toks = [cls_id] + [vocab.get(t, unk_id) for t in normalize_vi_text(text)][: max_len - 1]
        pad_len = max_len - len(toks)
        ids_batch.append(toks + [pad_id] * pad_len)
        mask_batch.append([1] * len(toks) + [0] * pad_len)
    return torch.tensor(ids_batch, dtype=torch.long), torch.tensor(mask_batch, dtype=torch.long)


def pretrain_mlm(
    corpus: list[str],
    vocab: dict[str, int],
    rng: np.random.Generator,
    epochs: int = 180,
) -> dict[str, torch.Tensor]:
    """Tiền huấn luyện ngắn bằng MLM (rút gọn 100% [MASK] trên 25% token thật sau [CLS])."""
    torch.manual_seed(SEED)
    model = MiniBertEncoder(vocab_size=len(vocab))
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" not in name

    input_ids, attn_mask = encode_texts_to_tensors(corpus, vocab, max_len=24)
    mask_tok_id = vocab["[MASK]"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3, weight_decay=1e-2)

    for _ in range(epochs):
        corrupted = input_ids.clone()
        prob = torch.tensor(rng.random(input_ids.shape))
        # Khác với quy tắc 80/10/10 đầy đủ ở NLP-10, đoạn pretraining ngắn này dùng 100% [MASK]
        # trên 25% token thật sau [CLS] để tập trung minh họa pha chuyển giao sang Bi-Encoder.
        mlm_positions = (attn_mask == 1) & (torch.arange(input_ids.size(1)).unsqueeze(0) > 0) & (prob < 0.25)
        if not mlm_positions.any():
            continue
        corrupted[mlm_positions] = mask_tok_id

        hidden = model.encode_tokens(corrupted, attn_mask)
        logits = model.mlm_head(hidden[mlm_positions])
        loss = F.cross_entropy(logits, input_ids[mlm_positions])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# === SNIPPET: finetune_full_vs_lora | Tinh chỉnh Bi-Encoder theo chế độ Full Fine-tuning và LoRA ===
def configure_finetune_mode(model: MiniBertEncoder, mode: str) -> tuple[int, int]:
    """Thiết lập chế độ đóng băng tham số cho 'full' hoặc 'lora'."""
    for p in model.parameters():
        p.requires_grad = False

    if mode == "full":
        for name, p in model.named_parameters():
            if not name.startswith("mlm_head.") and "lora_" not in name:
                p.requires_grad = True
    elif mode == "lora":
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.requires_grad = True
    else:
        raise ValueError(f"Chế độ không hợp lệ: {mode}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_base = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("mlm_head.") and "lora_" not in name
    )
    return trainable, backbone_base


def finetune_bi_encoder(
    pretrained_state: dict[str, torch.Tensor],
    docs: list[str],
    train_pairs: list[tuple[str, int]],
    vocab: dict[str, int],
    mode: str,
    rng: np.random.Generator,
    epochs: int = 80,
    batch_size: int = 12,
    lr: float = 5e-3,
    temperature: float = 0.12,
) -> tuple[MiniBertEncoder, int, int, float]:
    """Fine-tune Bi-Encoder bằng InfoNCE theo chế độ 'full' hoặc 'lora'."""
    torch.manual_seed(SEED)
    model = MiniBertEncoder(vocab_size=len(vocab))
    model.load_state_dict(pretrained_state)
    trainable, backbone_total = configure_finetune_mode(model, mode=mode)

    doc_ids, doc_mask = encode_texts_to_tensors(docs, vocab, max_len=24)
    q_texts = [q for q, _ in train_pairs]
    q_doc_idx = np.array([d_idx for _, d_idx in train_pairs], dtype=np.int64)
    q_ids, q_mask = encode_texts_to_tensors(q_texts, vocab, max_len=24)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    t0 = time.perf_counter()

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(train_pairs))
        for start in range(0, len(train_pairs), batch_size):
            batch_idx = perm[start : start + batch_size]
            seen_docs: set[int] = set()
            unique_idx: list[int] = []
            for idx_item in batch_idx:
                d_id = int(q_doc_idx[idx_item])
                if d_id not in seen_docs:
                    seen_docs.add(d_id)
                    unique_idx.append(int(idx_item))
            if len(unique_idx) < 2:
                continue

            b_q_ids = q_ids[unique_idx]
            b_q_mask = q_mask[unique_idx]
            b_d_ids = doc_ids[q_doc_idx[unique_idx]]
            b_d_mask = doc_mask[q_doc_idx[unique_idx]]

            q_emb = model.encode_sentence(b_q_ids, b_q_mask)
            d_emb = model.encode_sentence(b_d_ids, b_d_mask)
            loss = infonce_loss(q_emb, d_emb, temperature=temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    elapsed = time.perf_counter() - t0
    if mode == "lora":
        for block in model.blocks:
            for mod in (block.q_proj, block.k_proj, block.v_proj, block.out_proj, block.fc1, block.fc2):
                mod.merge_weights()
    model.eval()
    return model, trainable, backbone_total, elapsed


# === SNIPPET: retrieval_and_oos_eval | Đánh giá truy hồi đồng nghĩa và chọn ngưỡng trên Validation ===
def _threshold_stats(max_in: np.ndarray, max_oos: np.ndarray, gamma: float) -> tuple[int, int, int, float, float, float]:
    tp = int((max_in >= gamma).sum())
    fn = int((max_in < gamma).sum())
    fp = int((max_oos >= gamma).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return tp, fp, fn, prec, rec, f1


def evaluate_threshold_oos(
    sim_val_in: np.ndarray,
    sim_val_oos: np.ndarray,
    sim_test_in: np.ndarray,
    sim_test_oos: np.ndarray,
    thresholds: list[float],
) -> float:
    """Quét 4 ngưỡng gamma trên Validation để chọn ngưỡng tối ưu rồi kiểm tra một lần trên Test/OOS."""
    val_in_max = sim_val_in.max(axis=1)
    val_oos_max = sim_val_oos.max(axis=1)
    print("\n=== Quét ngưỡng tương đồng Cosine trên tập Validation (liên hệ bài ML-17) ===")
    print(f"Val Mean max-sim (In-scope): {val_in_max.mean():.4f} | Val Mean max-sim (OOS): {val_oos_max.mean():.4f}")

    best_gamma = thresholds[0]
    best_f1 = -1.0
    for gamma in thresholds:
        tp, fp, fn, prec, rec, f1 = _threshold_stats(val_in_max, val_oos_max, gamma)
        print(f"  [Val] gamma={gamma:.2f} -> TP={tp:2d}, FP={fp:2d}, FN={fn:2d} | P={prec:.4f}, R={rec:.4f}, F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_gamma = gamma

    test_in_max = sim_test_in.max(axis=1)
    test_oos_max = sim_test_oos.max(axis=1)
    tp, fp, fn, prec, rec, f1 = _threshold_stats(test_in_max, test_oos_max, best_gamma)
    print(
        f"-> Chọn gamma*={best_gamma:.2f} trên Validation (Val F1={best_f1:.4f}); "
        f"Test OOS (n_in={len(test_in_max)}, n_oos={len(test_oos_max)}): "
        f"TP={tp}, FP={fp}, FN={fn} | P={prec:.4f}, R={rec:.4f}, F1={f1:.4f}"
    )
    return best_gamma


def run_semantic_retrieval_experiment() -> None:
    """Chạy toàn bộ thực nghiệm so sánh TF-IDF, Frozen Pretrained, Full FT và LoRA FT."""
    rng = set_seed(SEED)
    docs, train_pairs, val_pairs, test_pairs, unlabeled_contexts, val_oos, oos_queries = (
        build_vietnamese_faq_dataset()
    )

    vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[MASK]": 3}
    corpus_for_vocab = docs + unlabeled_contexts + [q for q, _ in train_pairs]
    for text in corpus_for_vocab:
        for tok in normalize_vi_text(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)

    print("\n=== Bộ dữ liệu Hỏi-Đáp tiếng Việt ===")
    print(
        f"Docs={len(docs)}, Train={len(train_pairs)}, Val={len(val_pairs)}, "
        f"Test={len(test_pairs)}, Val_OOS={len(val_oos)}, Test_OOS={len(oos_queries)}, Vocab={len(vocab)}"
    )

    vectorizer = TfidfVectorizer(tokenizer=normalize_vi_text, token_pattern=None, lowercase=False)
    doc_tfidf = vectorizer.fit_transform(docs)
    test_q_texts = [q for q, _ in test_pairs]
    test_gold = [d for _, d in test_pairs]
    q_tfidf = vectorizer.transform(test_q_texts)
    sim_tfidf = sk_cosine_similarity(q_tfidf, doc_tfidf)
    m_tfidf = compute_retrieval_metrics(sim_tfidf, test_gold)

    mlm_corpus = docs + unlabeled_contexts + [q for q, _ in train_pairs]
    pretrained_state = pretrain_mlm(mlm_corpus, vocab, rng, epochs=180)

    doc_ids, doc_mask = encode_texts_to_tensors(docs, vocab, max_len=24)
    q_val_ids, q_val_mask = encode_texts_to_tensors([q for q, _ in val_pairs], vocab, max_len=24)
    val_oos_ids, val_oos_mask = encode_texts_to_tensors(val_oos, vocab, max_len=24)
    q_test_ids, q_test_mask = encode_texts_to_tensors(test_q_texts, vocab, max_len=24)
    oos_ids, oos_mask = encode_texts_to_tensors(oos_queries, vocab, max_len=24)

    frozen_model = MiniBertEncoder(vocab_size=len(vocab))
    frozen_model.load_state_dict(pretrained_state)
    frozen_model.eval()
    with torch.no_grad():
        sim_frozen = (
            frozen_model.encode_sentence(q_test_ids, q_test_mask)
            @ frozen_model.encode_sentence(doc_ids, doc_mask).t()
        ).numpy()
    m_frozen = compute_retrieval_metrics(sim_frozen, test_gold)

    full_model, full_train_p, full_total_p, full_sec = finetune_bi_encoder(
        pretrained_state, docs, train_pairs, vocab, mode="full", rng=np.random.default_rng(SEED), epochs=90, lr=4e-3
    )
    with torch.no_grad():
        sim_full = (
            full_model.encode_sentence(q_test_ids, q_test_mask)
            @ full_model.encode_sentence(doc_ids, doc_mask).t()
        ).numpy()
    m_full = compute_retrieval_metrics(sim_full, test_gold)

    lora_model, lora_train_p, lora_total_p, lora_sec = finetune_bi_encoder(
        pretrained_state, docs, train_pairs, vocab, mode="lora", rng=np.random.default_rng(SEED), epochs=110, lr=1e-2
    )
    with torch.no_grad():
        d_emb_lora = lora_model.encode_sentence(doc_ids, doc_mask)
        sim_val_lora = (lora_model.encode_sentence(q_val_ids, q_val_mask) @ d_emb_lora.t()).numpy()
        sim_val_oos_lora = (lora_model.encode_sentence(val_oos_ids, val_oos_mask) @ d_emb_lora.t()).numpy()
        sim_lora = (lora_model.encode_sentence(q_test_ids, q_test_mask) @ d_emb_lora.t()).numpy()
        sim_oos_lora = (lora_model.encode_sentence(oos_ids, oos_mask) @ d_emb_lora.t()).numpy()
    m_lora = compute_retrieval_metrics(sim_lora, test_gold)

    print(f"\n=== So sánh các phương pháp trên tập Test đồng nghĩa ({len(test_pairs)} truy vấn) ===")
    print(f"TF-IDF Lexical      | R@1={m_tfidf['R@1']:.4f} | R@3={m_tfidf['R@3']:.4f} | MRR={m_tfidf['MRR']:.4f}")
    print(f"Pretrained Frozen   | R@1={m_frozen['R@1']:.4f} | R@3={m_frozen['R@3']:.4f} | MRR={m_frozen['MRR']:.4f}")
    print(
        f"Full Fine-tuning    | R@1={m_full['R@1']:.4f} | R@3={m_full['R@3']:.4f} | MRR={m_full['MRR']:.4f} "
        f"| Trainable={full_train_p:,}/{full_total_p:,} (100.0%) | Time={full_sec:.2f}s"
    )
    print(
        f"LoRA Fine-tuning    | R@1={m_lora['R@1']:.4f} | R@3={m_lora['R@3']:.4f} | MRR={m_lora['MRR']:.4f} "
        f"| Trainable={lora_train_p:,}/{lora_total_p:,} ({100.0 * lora_train_p / lora_total_p:.1f}%) | Time={lora_sec:.2f}s"
    )

    sample_idx = next(
        (i for i, g in enumerate(test_gold) if int(np.argmax(sim_tfidf[i])) != g and int(np.argmax(sim_lora[i])) == g),
        0,
    )
    tfidf_top1 = int(np.argmax(sim_tfidf[sample_idx]))
    lora_top1 = int(np.argmax(sim_lora[sample_idx]))
    print("\n=== Minh họa truy vấn đồng nghĩa ===")
    print(f"Query    : '{test_q_texts[sample_idx]}'")
    print(f"Gold Doc : [{test_gold[sample_idx]}] '{docs[test_gold[sample_idx]]}'")
    print(f"TF-IDF #1: [{tfidf_top1}] (sim={sim_tfidf[sample_idx, tfidf_top1]:.4f}) '{docs[tfidf_top1]}'")
    print(f"LoRA   #1: [{lora_top1}] (sim={sim_lora[sample_idx, lora_top1]:.4f}) '{docs[lora_top1]}'")

    evaluate_threshold_oos(sim_val_lora, sim_val_oos_lora, sim_lora, sim_oos_lora, thresholds=[0.35, 0.50, 0.65, 0.80])


if __name__ == "__main__":
    verify_lora_hand_example()
    verify_pooling_and_infonce_hand_example()
    run_semantic_retrieval_experiment()
