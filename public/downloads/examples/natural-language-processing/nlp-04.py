"""NLP-04: Mô hình ngôn ngữ N-gram, làm mịn Add-k/Laplace và Perplexity."""

from __future__ import annotations

import math
import random
from collections import Counter

SEED = 42
BOS = "<s>"
EOS = "</s>"
UNK = "<UNK>"


# === SNIPPET: ngram_model_scratch | Cài đặt mô hình ngôn ngữ N-gram với làm mịn Add-k từ đầu ===
class AddKNGramLanguageModel:
    """Mô hình ngôn ngữ N-gram sử dụng làm mịn Add-k (k=0 là MLE, k=1 là Laplace)."""

    def __init__(self, n: int = 2, k: float = 1.0, use_unk: bool = False, min_freq: int = 1) -> None:
        if n < 1:
            raise ValueError("Bậc N-gram (n) phải >= 1.")
        if k < 0.0:
            raise ValueError("Hệ số làm mịn k phải >= 0.0.")
        if min_freq < 1:
            raise ValueError("min_freq phải >= 1.")
        self.n = n
        self.k = float(k)
        self.use_unk = use_unk
        self.min_freq = min_freq

        self.vocab: set[str] = set()
        self.vocab_list: list[str] = []
        self.ngram_counts: Counter[tuple[str, ...]] = Counter()
        self.context_counts: Counter[tuple[str, ...]] = Counter()
        self.total_tokens: int = 0
        self.fitted: bool = False

    def _tokenize(self, sentence: str) -> list[str]:
        tokens = sentence.strip().split()
        if not tokens:
            return []
        return tokens

    def _map_tokens(self, tokens: list[str]) -> list[str]:
        if not self.use_unk:
            return tokens
        return [tok if tok in self.vocab else UNK for tok in tokens]

    def _pad_sentence(self, tokens: list[str]) -> list[str]:
        # Với N >= 2 cần (N - 1) token mở đầu <s>; với Unigram (N = 1) không cần <s>
        prefix = [BOS] * (self.n - 1)
        return prefix + tokens + [EOS]

    def fit(self, sentences: list[str]) -> "AddKNGramLanguageModel":
        """Học bảng đếm N-gram và ngữ cảnh (N-1)-gram trên tập huấn luyện."""
        raw_sentences = [self._tokenize(s) for s in sentences if self._tokenize(s)]
        if not raw_sentences:
            raise ValueError("Tập huấn luyện không được rỗng.")

        raw_counts = Counter(tok for sent in raw_sentences for tok in sent)
        if self.use_unk:
            self.vocab = {tok for tok, cnt in raw_counts.items() if cnt >= self.min_freq}
            self.vocab.add(UNK)
        else:
            self.vocab = set(raw_counts.keys())
        self.vocab.add(EOS)
        self.vocab_list = sorted(self.vocab)

        self.ngram_counts.clear()
        self.context_counts.clear()
        self.total_tokens = 0

        for raw_tokens in raw_sentences:
            mapped = self._map_tokens(raw_tokens)
            padded = self._pad_sentence(mapped)
            # Chỉ đếm số token được dự đoán (gồm các từ và </s>, không đếm <s>)
            self.total_tokens += len(mapped) + 1
            for idx in range(self.n - 1, len(padded)):
                ngram = tuple(padded[idx - self.n + 1 : idx + 1])
                context = ngram[:-1]
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1

        self.fitted = True
        return self

    def prob(self, token: str, context: tuple[str, ...]) -> float:
        """Tính xác suất có điều kiện P_{+k}(token | context)."""
        if not self.fitted:
            raise RuntimeError("Cần gọi fit() trước khi tính xác suất.")
        if len(context) != self.n - 1:
            raise ValueError(f"Ngữ cảnh phải có đúng {self.n - 1} token.")

        if not self.use_unk and token not in self.vocab:
            return 0.0
        target = token if (token in self.vocab or not self.use_unk) else UNK
        mapped_ctx = tuple(
            c if (c == BOS or c in self.vocab or not self.use_unk) else UNK
            for c in context
        )
        c_ngram = self.ngram_counts[mapped_ctx + (target,)]
        c_ctx = self.context_counts[mapped_ctx]
        v_size = len(self.vocab)

        denom = c_ctx + self.k * v_size
        if denom == 0.0:
            return 0.0
        return (c_ngram + self.k) / denom

    def sentence_log_prob(self, sentence: str) -> tuple[float, int]:
        """Tính tổng ln P(w_i | context) và số token dự đoán (gồm </s>) cho một câu."""
        tokens = self._tokenize(sentence)
        if not tokens:
            return 0.0, 0
        mapped = self._map_tokens(tokens)
        padded = self._pad_sentence(mapped)
        log_p = 0.0
        n_pred = len(mapped) + 1
        for idx in range(self.n - 1, len(padded)):
            context = tuple(padded[idx - self.n + 1 : idx])
            target = padded[idx]
            p = self.prob(target, context)
            if p <= 0.0:
                return -math.inf, n_pred
            log_p += math.log(p)
        return log_p, n_pred

    def perplexity(self, sentences: list[str]) -> float:
        """Tính Perplexity trên danh sách câu theo log-space để tránh tràn số dưới."""
        total_log_p = 0.0
        total_n = 0
        for sent in sentences:
            lp, n_pred = self.sentence_log_prob(sent)
            total_n += n_pred
            if math.isinf(lp):
                return math.inf
            total_log_p += lp
        if total_n == 0:
            raise ValueError("Tập đánh giá không có token hợp lệ.")
        return math.exp(-total_log_p / total_n)

    def generate(self, rng: random.Random, max_tokens: int = 16) -> str:
        """Sinh câu ngẫu nhiên từ phân phối N-gram đã làm mịn (loại trừ UNK khi sinh)."""
        if not self.fitted:
            raise RuntimeError("Cần gọi fit() trước khi sinh văn bản.")
        context = [BOS] * (self.n - 1)
        generated: list[str] = []
        candidates = [w for w in self.vocab_list if w != UNK]
        for _ in range(max_tokens):
            ctx_tuple = tuple(context)
            weights = [self.prob(w, ctx_tuple) for w in candidates]
            chosen = rng.choices(candidates, weights=weights, k=1)[0]
            if chosen == EOS:
                break
            generated.append(chosen)
            if self.n > 1:
                context = context[1:] + [chosen]
        return " ".join(generated)


# === SNIPPET: hand_example | Đối chiếu ví dụ tính bằng tay 3 câu tiếng Việt ===
def run_hand_worked_example() -> None:
    """Chạy ví dụ 3 câu tiếng Việt ở phần tính bằng tay với k=0 (MLE), k=1 (Laplace) và k=0.1."""
    train_mini = [
        "tôi thích học_máy",
        "tôi học toán",
        "bạn thích toán",
    ]
    test_seen = "tôi thích toán"
    test_unseen = "bạn học toán"

    print("=== 1. Đối chiếu ví dụ tính bằng tay (3 câu huấn luyện, |V| = 7) ===")
    for k_val, label in [(0.0, "MLE (k=0)"), (1.0, "Laplace (k=1)"), (0.1, "Add-k (k=0.1)")]:
        model = AddKNGramLanguageModel(n=2, k=k_val, use_unk=False).fit(train_mini)
        if k_val == 0.0:
            print(f"Từ vựng V ({len(model.vocab)} token): {model.vocab_list}")
        lp_seen, n_seen = model.sentence_log_prob(test_seen)
        pp_seen = model.perplexity([test_seen])
        lp_unseen, n_unseen = model.sentence_log_prob(test_unseen)
        pp_unseen = model.perplexity([test_unseen])
        p_seen = 0.0 if math.isinf(lp_seen) else math.exp(lp_seen)
        p_unseen = 0.0 if math.isinf(lp_unseen) else math.exp(lp_unseen)
        print(
            f"{label:14s} | '{test_seen}' (N={n_seen}): P={p_seen:.6f}, PP={pp_seen:.4f} "
            f"| '{test_unseen}' (N={n_unseen}): P={p_unseen:.6f}, PP={pp_unseen:.4f}"
        )

    # In chi tiết từng xác suất Bigram của câu chưa gặp ("bạn học toán") với Laplace k=1
    laplace = AddKNGramLanguageModel(n=2, k=1.0, use_unk=False).fit(train_mini)
    pairs_unseen = [(BOS, "bạn"), ("bạn", "học"), ("học", "toán"), ("toán", EOS)]
    details = [f"P({w} | {ctx})={laplace.prob(w, (ctx,)):.4f}" for ctx, w in pairs_unseen]
    sum_after_ban = sum(laplace.prob(w, ("bạn",)) for w in laplace.vocab_list)
    print("Chi tiết Laplace (k=1) trên 'bạn học toán':", " | ".join(details))
    print(f"Kiểm tra tổng phân phối P(+1)(w | bạn) trên toàn bộ V: {sum_after_ban:.6f}")


# === SNIPPET: underflow_demo | Minh họa tràn số dưới (underflow) khi nhân xác suất trực tiếp ===
def run_underflow_demo() -> None:
    """So sánh nhân xác suất trực tiếp với cộng log-xác suất trên chuỗi 150 token."""
    p_step = 0.005
    seq_len = 150

    direct_prod = 1.0
    for _ in range(seq_len):
        direct_prod *= p_step

    total_log_p = seq_len * math.log(p_step)
    pp_from_log = math.exp(-total_log_p / seq_len)

    print("\n=== 2. Tránh tràn số dưới (underflow) bằng log-space ===")
    print(f"Chuỗi dài N={seq_len} bước, mỗi bước p={p_step}:")
    print(f"Nhân trực tiếp P(W) trong float64 = {direct_prod} (bị underflow về 0.0)")
    print(f"Cộng log tự nhiên ln P(W) = {total_log_p:.4f} -> Perplexity = {pp_from_log:.4f}")


# === SNIPPET: corpus_perplexity_experiment | Thực nghiệm N-gram (N=1,2,3) và tinh chỉnh k ===
def build_vietnamese_corpus() -> tuple[list[str], list[str], list[str]]:
    """Tạo tập ngữ liệu tiếng Việt tách từ sẵn (30 train, 6 val, 6 test) về chủ đề học AI."""
    train = [
        "sinh_viên năm ba bắt_đầu học môn xử_lý ngôn_ngữ tự_nhiên",
        "tôi thích học_máy và giải các bài_tập toán xác_suất",
        "mô_hình ngôn_ngữ học cách dự_đoán từ tiếp_theo trong câu",
        "giảng_viên hướng_dẫn sinh_viên cài_đặt mô_hình bằng python",
        "dữ_liệu huấn_luyện càng lớn thì ước_lượng xác_suất càng ổn_định",
        "tôi thường đọc tài_liệu và làm bài_tập tại thư_viện trường",
        "bạn học_máy rất chăm_chỉ và thích viết mã nguồn sạch",
        "mô_hình bigram chỉ xét một từ đứng ngay trước từ hiện_tại",
        "mô_hình trigram xét hai từ đứng trước để dự_đoán từ tiếp_theo",
        "kỹ_thuật làm mịn giúp tránh xác_suất bằng không trên cặp từ lạ",
        "sinh_viên sử_dụng thư_viện numpy để kiểm_tra kết_quả tính tay",
        "chúng_ta đánh_giá mô_hình ngôn_ngữ bằng chỉ_số perplexity trên tập kiểm_thử",
        "perplexity càng thấp thì mô_hình dự_đoán chuỗi càng tự_tin",
        "tôi thích lập_trình python và phân_tích dữ_liệu thực_tế",
        "bài_tập lập_trình giúp sinh_viên hiểu sâu công_thức toán_học",
        "giảng_viên giải_thích rõ sự khác_biệt giữa mle và laplace",
        "khoa công_nghệ thông_tin tổ_chức thực_hành xử_lý văn_bản tiếng việt",
        "tiền xử_lý văn_bản tiếng việt cần tách từ ghép chính_xác",
        "tôi và bạn cùng ôn_tập kiến_thức xác_suất thống_kê",
        "mô_hình thống_kê đơn_giản chạy rất nhanh trên cpu",
        "dữ_liệu kiểm_thử phải tách_biệt hoàn_toàn với dữ_liệu huấn_luyện",
        "không được dùng tập kiểm_thử để chọn siêu_tham_số làm mịn",
        "tập xác_thực giúp chọn giá_trị hệ_số k tối_ưu cho mô_hình",
        "trong không_gian log phép nhân xác_suất trở_thành phép cộng đơn_giản",
        "sinh_viên cần nắm vững giả_định markov trước khi học mạng nơ_ron",
        "tôi thích nghiên_cứu mô_hình ngôn_ngữ và ứng_dụng thực_tiễn",
        "bạn cùng lớp chia_sẻ ghi_chú bài giảng môn học_máy",
        "máy_tính xử_lý hàng nghìn câu văn trong vài giây",
        "công_thức tính perplexity gắn trực_tiếp với hàm entropy chéo",
        "khi dữ_liệu thưa thớt làm mịn add_k hiệu_quả hơn laplace",
    ]
    val = [
        "sinh_viên thích học_máy và cài_đặt mô_hình bằng python",
        "tôi đánh_giá mô_hình bigram bằng chỉ_số perplexity",
        "tập xác_thực giúp chọn hệ_số làm mịn k tối_ưu",
        "giảng_viên hướng_dẫn sinh_viên làm bài_tập toán xác_suất",
        "làm mịn giúp tránh xác_suất bằng không trên từ lạ",
        "mô_hình ngôn_ngữ dự_đoán từ tiếp_theo trong câu văn",
    ]
    test = [
        "sinh_viên năm ba thích lập_trình python và học_máy",
        "mô_hình trigram xét hai từ trước để dự_đoán từ mới",
        "perplexity càng thấp thì mô_hình dự_đoán càng chính_xác",
        "tôi và bạn đọc tài_liệu môn xử_lý ngôn_ngữ tự_nhiên",
        "không được dùng tập kiểm_thử để tinh_chỉnh tham_số",
        "phép cộng trong không_gian log tránh tràn số dưới",
    ]
    return train, val, test


def run_corpus_experiment() -> None:
    """So sánh Unigram, Bigram, Trigram theo Add-k trên val/test và sinh câu mẫu."""
    train, val, test = build_vietnamese_corpus()
    k_grid = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]

    print("\n=== 3. Thực nghiệm trên ngữ liệu tiếng Việt (30 train / 6 val / 6 test) ===")
    best_by_order: dict[int, tuple[float, float, AddKNGramLanguageModel]] = {}

    for n in (1, 2, 3):
        best_val_pp = math.inf
        best_k = k_grid[0]
        best_model: AddKNGramLanguageModel | None = None
        row_logs: list[str] = []
        for k_val in k_grid:
            model = AddKNGramLanguageModel(n=n, k=k_val, use_unk=True, min_freq=2).fit(train)
            val_pp = model.perplexity(val)
            row_logs.append(f"k={k_val:g}:{val_pp:.2f}")
            if val_pp < best_val_pp:
                best_val_pp = val_pp
                best_k = k_val
                best_model = model
        assert best_model is not None
        best_by_order[n] = (best_k, best_val_pp, best_model)
        test_pp = best_model.perplexity(test)
        print(
            f"N={n} (|V|={len(best_model.vocab):2d}) | Val PP: [{', '.join(row_logs)}] "
            f"-> Best k={best_k} (Val PP={best_val_pp:.2f}, Test PP={test_pp:.2f})"
        )

    # Sinh câu mẫu với Bigram và Trigram tối ưu
    rng = random.Random(SEED)
    print("\n=== 4. Sinh câu tiếng Việt từ mô hình N-gram đã làm mịn ===")
    for n in (2, 3):
        _, _, model = best_by_order[n]
        for idx in range(2):
            sample = model.generate(rng, max_tokens=14)
            print(f"N={n} mẫu {idx + 1}: {sample}")


def main() -> None:
    run_hand_worked_example()
    run_underflow_demo()
    run_corpus_experiment()


if __name__ == "__main__":
    main()
