"""NLP-03: Phân loại văn bản truyền thống với Multinomial Naive Bayes và Logistic Regression."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42


# === SNIPPET: scratch_mnb | Tự cài đặt Multinomial Naive Bayes trong không gian log ===
def logsumexp_rows(logits: np.ndarray) -> np.ndarray:
    """Tính log(sum(exp(x))) ổn định số học theo từng hàng của ma trận 2D."""
    max_val = np.max(logits, axis=1, keepdims=True)
    return max_val + np.log(np.sum(np.exp(logits - max_val), axis=1, keepdims=True))


class MultinomialNaiveBayesScratch:
    """Multinomial Naive Bayes làm mịn Laplace/Lidstone, tính toán trong không gian log."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError("Tham số làm mịn alpha phải lớn hơn 0.")
        self.alpha = float(alpha)
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> MultinomialNaiveBayesScratch:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X phải là ma trận (n, V) khác rỗng với V >= 1 và y phải là vector (n,) khớp số mẫu.")
        if np.any(X_arr < 0.0):
            raise ValueError("MultinomialNB yêu cầu ma trận đặc trưng không âm.")

        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) < 2:
            raise ValueError("Cần ít nhất 2 lớp khác nhau để huấn luyện.")

        n_samples, n_features = X_arr.shape
        n_classes = len(classes)

        self.classes_ = classes
        self.class_log_prior_ = np.log(counts / n_samples)

        feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)
        for idx, cls in enumerate(classes):
            feature_counts[idx] = np.sum(X_arr[y_arr == cls], axis=0)

        smoothed_counts = feature_counts + self.alpha
        class_totals = np.sum(smoothed_counts, axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_counts) - np.log(class_totals)
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.class_log_prior_ is None or self.feature_log_prob_ is None:
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.feature_log_prob_.shape[1]:
            raise ValueError("Số chiều đặc trưng của X không khớp với tập huấn luyện.")
        joint_log_likelihood = X_arr @ self.feature_log_prob_.T + self.class_log_prior_
        return joint_log_likelihood - logsumexp_rows(joint_log_likelihood)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]


# === SNIPPET: dataset_pipeline | Pipeline phân loại phản hồi tiếng Việt với BoW và TF-IDF ===
def build_vietnamese_feedback_dataset() -> tuple[list[str], np.ndarray, list[str]]:
    """Tạo tập 150 câu phản hồi khách hàng tiếng Việt gồm 3 lớp cân bằng."""
    class_names = ["Tiêu cực", "Trung lập", "Tích cực"]

    negative = [
        "sản phẩm bị lỗi ngay khi mở hộp rất thất vọng",
        "giao hàng quá chậm trễ hẹn ba ngày liền",
        "chất lượng kém không tốt như mô tả trên trang",
        "đóng gói sơ sài làm hộp bị móp méo và hỏng",
        "nhân viên hỗ trợ thái độ kém thiếu nhiệt tình",
        "máy chạy nóng bất thường và rất hay bị lỗi",
        "vải mỏng dễ rách chất lượng kém quá thất vọng",
        "mua về không dùng được phải gửi trả lại vì lỗi",
        "giá đắt mà chất lượng không tốt chút nào",
        "pin yếu hết quá nhanh mới dùng đã hỏng nguồn",
        "âm thanh rè nghe rất tệ không đáng tiền mua",
        "gửi nhầm màu rồi giao chậm làm mất thời gian",
        "phần mềm hay lỗi văng ứng dụng liên tục rất tệ",
        "mùi nhựa nồng khó chịu chất lượng quá kém",
        "đặt hàng tuần trước mà giờ vẫn giao chậm chưa tới",
        "bảo hành chậm chạp hẹn nhiều lần không giải quyết",
        "màn hình bị lỗi sọc mờ nhìn rất khó chịu",
        "khóa kéo bị hỏng kẹt cứng không dùng được",
        "tư vấn sai thông số làm khách hàng mua nhầm cỡ",
        "không hài lòng chút nào chất lượng quá tệ",
        "dây sạc lỏng lẻo bị lỗi không nhận điện",
        "hàng cũ có vết trầy xước chất lượng rất kém",
        "chất liệu cứng mặc khó chịu không tốt như quảng cáo",
        "giao thiếu phụ kiện đóng gói quá sơ sài",
        "kết nối chập chờn hay bị lỗi mất tín hiệu",
        "đặt bản màu đen lại giao nhầm hàng lỗi",
        "lỗi phần mềm làm mất dữ liệu rất bực mình",
        "nước sơn bong tróc chỉ sau vài ngày sử dụng quá tệ",
        "không ổn chút nào máy kêu to rất khó chịu",
        "đổi trả chậm chạp thủ tục rườm rà mất thời gian",
        "giao nhanh nhưng sản phẩm bên trong bị lỗi nặng",
        "hình thức đẹp nhưng pin hỏng không sạc được",
        "tư vấn nhiệt tình nhưng hàng gửi tới chất lượng kém",
        "giá rẻ mà dùng hai hôm đã hỏng hoàn toàn",
        "thiết kế gọn nhưng nút bấm bị hỏng không phản hồi",
        "quảng cáo tốt mà dùng thực tế quá thất vọng",
        "chưa hài lòng vì giao hàng chậm và thái độ kém",
        "hàng không tốt như kỳ vọng rất thất vọng",
        "máy chạy rất chậm mở ứng dụng hay bị treo",
        "đèn báo lỗi nhấp nháy liên tục rồi tắt hẳn",
        "sạc rất chậm dây cáp bị hỏng sau một tuần",
        "hàng giả kém chất lượng không giống ảnh chút nào",
        "cảm giác cầm ọp ẹp chất lượng quá tệ so với giá",
        "đặt hàng hai lần đều gặp lỗi đóng gói sơ sài",
        "âm lượng nhỏ rè nghe rất chán không hài lòng",
        "nhân viên giao hàng thái độ kém giao trễ giờ",
        "sản phẩm mới mua đã hỏng hoàn toàn quá thất vọng",
        "pin tụt nhanh máy nóng ran sử dụng rất tệ",
        "chất lượng không ổn dùng vài ngày đã phát sinh lỗi",
        "giao sai mẫu mã liên hệ hỗ trợ trả lời rất chậm",
    ]

    neutral = [
        "hàng nhận được đúng mẫu như hình đăng tải",
        "chất lượng tạm ổn trong tầm giá phổ thông",
        "giao hàng đúng hẹn đóng gói ở mức vừa phải",
        "sản phẩm dùng tạm được nhưng không quá nổi bật",
        "tạm chấp nhận được chưa thấy lỗi gì lớn",
        "kích thước đúng như bảng thông số trên trang",
        "màu sắc thực tế hơi nhạt hơn ảnh một chút",
        "nhân viên giao hàng gọi trước khi tới nhận",
        "máy chạy bình thường đáp ứng nhu cầu cơ bản",
        "độ bền cần dùng thêm thời gian mới đánh giá rõ",
        "hướng dẫn sử dụng in hơi nhỏ nhưng vẫn đọc được",
        "giá cả hợp lý chất liệu ở mức trung bình",
        "hộp đựng nguyên vẹn đầy đủ phiếu bảo hành",
        "tốc độ xử lý vừa đủ cho công việc văn phòng",
        "không quá xuất sắc nhưng dùng bình thường ổn",
        "pin dùng một ngày là vừa đủ cần sạc mỗi tối",
        "âm lượng ở mức vừa phải phù hợp phòng nhỏ",
        "chính sách đổi trả rõ ràng theo quy định chung",
        "vải mặc bình thường không quá dày cũng không mỏng",
        "đóng gói đơn giản bên trong đủ phụ kiện cơ bản",
        "sản phẩm không tệ nhưng thiết kế hơi bình thường",
        "giao hơi chậm một ngày nhưng hàng vẫn nguyên vẹn",
        "thử sơ qua thấy hoạt động ổn định bình thường",
        "cần trải nghiệm thêm vài tuần để đánh giá kỹ hơn",
        "cửa hàng phản hồi tin nhắn trong mức thời gian vừa phải",
        "mức giá tương xứng với chất lượng bình thường",
        "chức năng chính chạy đúng mô tả kỹ thuật cơ bản",
        "trọng lượng hơi nặng tay nhưng cầm tạm ổn",
        "mẫu mã đơn giản phù hợp nhu cầu dùng hằng ngày",
        "hệ thống gửi mã vận đơn đầy đủ sau khi đặt",
        "chưa thấy điểm nào nổi bật so với bản cũ",
        "màn hình đủ sáng trong nhà ra nắng hơi mờ",
        "bảo hành điện tử kích hoạt đúng quy trình cơ bản",
        "tính năng cơ bản đầy đủ đóng gói tạm ổn",
        "chất âm trung bình nghe tin tức thì hợp lý",
        "giao hàng đúng khung giờ đã chọn trước đó",
        "sản phẩm bình thường đúng với mức giá phổ thông",
        "lúc mới dùng hơi cứng sau vài hôm thấy bình thường",
        "chưa rõ độ bền lâu dài tạm thời thấy ổn",
        "đơn hàng xác nhận đúng tiến độ như dự kiến",
        "chất lượng trung bình phù hợp với sinh viên",
        "mọi thứ ở mức vừa đủ chưa có điểm gì đặc biệt",
        "giao hàng đúng ngày đóng gói cơ bản nguyên vẹn",
        "hiệu năng ở mức trung bình đủ dùng cơ bản",
        "màu sắc tạm ổn đúng với mô tả cơ bản trên trang",
        "thời gian giao hàng bình thường không nhanh không chậm",
        "sản phẩm đúng mô tả dùng tạm ổn cho nhu cầu nhẹ",
        "phụ kiện đi kèm vừa đủ theo tiêu chuẩn cơ bản",
        "trải nghiệm ở mức trung bình chưa thấy vấn đề gì",
        "tốc độ phản hồi bình thường tạm chấp nhận được",
    ]

    positive = [
        "sản phẩm rất tốt vượt xa mong đợi của tôi",
        "giao hàng cực nhanh đặt sáng chiều đã nhận được",
        "chất liệu cao cấp cầm chắc tay rất đáng tiền",
        "đóng gói cẩn thận nhiều lớp chống sốc rất an toàn",
        "nhân viên tư vấn nhiệt tình rất chu đáo dễ thương",
        "máy chạy rất mượt mà êm ái không hề bị nóng",
        "vải mềm mịn mặc rất thoáng mát và vừa vặn",
        "rất hài lòng với chất lượng và dịch vụ cửa hàng",
        "giá hợp lý mà chất lượng rất tốt ngoài mong đợi",
        "pin rất trâu dùng liên tục hai ngày vẫn còn dư",
        "âm thanh trong trẻo nghe nhạc cực hay rất thích",
        "màu sắc sang trọng gia công tỉ mỉ rất đẹp",
        "ứng dụng kết nối nhanh giao diện đẹp rất dễ dùng",
        "rất hài lòng sẽ giới thiệu bạn bè tiếp tục ủng hộ",
        "bảo hành chính hãng đầy đủ dùng rất yên tâm",
        "màn hình sắc nét màu đẹp nhìn rất thích mắt",
        "phụ kiện tặng kèm hữu ích đóng gói rất cẩn thận",
        "đổi cỡ miễn phí nhanh chóng hỗ trợ rất nhiệt tình",
        "thiết kế tinh tế gọn nhẹ dùng rất tiện lợi",
        "hoàn thiện xuất sắc chất lượng tuyệt vời không có lỗi",
        "cảm ơn cửa hàng giao hàng rất nhanh đúng dịp cần",
        "tốc độ phản hồi cực nhanh làm việc rất hiệu quả",
        "chất lượng ổn định mua lần thứ ba vẫn rất hài lòng",
        "quạt chạy siêu êm ban đêm dùng rất thích",
        "không hề thất vọng rất đáng tiền từng đồng bỏ ra",
        "bàn phím gõ êm tay chất lượng hoàn thiện rất cao",
        "chống ồn rất tốt giúp tập trung làm việc hiệu quả",
        "hàng chính hãng nguyên tem chất lượng rất tuyệt vời",
        "dù giao hơi chậm nhưng nhân viên hỗ trợ rất nhiệt tình",
        "hộp hơi móp nhẹ bên ngoài nhưng máy bên trong rất tuyệt",
        "không có lỗi gì cả dùng cực kỳ mượt và rất bền",
        "đẹp hơn cả trong ảnh chất lượng tuyệt vời lắm",
        "sạc cực nhanh đầy pin chỉ trong nửa tiếng rất tiện",
        "tư vấn nhiệt tình đúng nhu cầu rất hài lòng",
        "trải nghiệm mua sắm tuyệt vời đóng gói rất cẩn thận",
        "độ sáng cao màn hình sắc nét rất đáng mua",
        "sản phẩm rất đáng tiền chất lượng vượt mong đợi",
        "kết nối nhanh ổn định dùng rất mượt mà",
        "chất lượng tuyệt vời giao hàng nhanh rất hài lòng",
        "hỗ trợ kỹ thuật nhanh gọn giải quyết rất chuyên nghiệp",
        "máy rất bền chạy mượt mà không gặp bất kỳ lỗi nào",
        "giao hàng siêu nhanh đóng gói cẩn thận rất ưng ý",
        "chất lượng xuất sắc màu rất đẹp đúng hàng chính hãng",
        "rất thích sản phẩm này dùng cực kỳ mượt và êm",
        "dịch vụ chăm sóc khách hàng rất tốt rất hài lòng",
        "pin bền sạc nhanh thiết kế rất đẹp và gọn nhẹ",
        "giá tốt mà chất lượng tuyệt vời sẽ ủng hộ tiếp",
        "hiệu năng mạnh mẽ màn hình đẹp dùng rất sướng",
        "đóng gói đẹp giao hàng nhanh sản phẩm rất chất lượng",
        "hoàn toàn hài lòng chất lượng tốt hơn mong đợi nhiều",
    ]

    texts = negative + neutral + positive
    labels = np.array([0] * len(negative) + [1] * len(neutral) + [2] * len(positive), dtype=np.int64)
    return texts, labels, class_names


def build_pipelines() -> dict[str, Pipeline]:
    """Tạo bốn pipeline phân loại văn bản truyền thống để đối chiếu."""
    return {
        "Count + MNB (1-gram)": Pipeline([
            ("vec", CountVectorizer(ngram_range=(1, 1), token_pattern=r"(?u)\b\w+\b")),
            ("clf", MultinomialNB(alpha=1.0)),
        ]),
        "TF-IDF + MNB (1,2-gram)": Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "TF-IDF + LogReg (1,2-gram)": Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LogisticRegression(C=3.0, max_iter=1000, random_state=SEED)),
        ]),
        "TF-IDF + LinearSVC (1,2-gram)": Pipeline([
            ("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LinearSVC(C=1.5, random_state=SEED)),
        ]),
    }


# === SNIPPET: comparison_interpret | So sánh mô hình, diễn giải từ khóa và phân tích lỗi ===
def verify_hand_example() -> None:
    """Đối chiếu ví dụ tính tay với MultinomialNaiveBayesScratch và scikit-learn."""
    train_docs = [
        "giao nhanh hàng tốt",
        "hàng đẹp giao tốt",
        "giao chậm hàng lỗi",
        "hàng tệ giao lỗi",
    ]
    train_y = np.array([1, 1, 0, 0], dtype=np.int64)
    test_doc = ["giao nhanh nhưng lỗi"]

    vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X_train = vec.fit_transform(train_docs).toarray()
    X_test = vec.transform(test_doc).toarray()

    scratch = MultinomialNaiveBayesScratch(alpha=1.0).fit(X_train, train_y)
    sk_mnb = MultinomialNB(alpha=1.0).fit(X_train, train_y)

    p_scratch = scratch.predict_proba(X_test)[0]
    p_sklearn = sk_mnb.predict_proba(X_test)[0]

    print("=== Đối chiếu ví dụ tính tay (|V| =", len(vec.vocabulary_), ") ===")
    print("Từ vựng:", sorted(vec.vocabulary_.keys()))
    print("X_test:", X_test[0].tolist(), "(từ 'nhưng' ngoài từ vựng bị bỏ qua)")
    print(f"Scratch predict_proba: P(0|d)={p_scratch[0]:.6f}, P(1|d)={p_scratch[1]:.6f}")
    print(f"Sklearn predict_proba: P(0|d)={p_sklearn[0]:.6f}, P(1|d)={p_sklearn[1]:.6f}")
    if not np.allclose(p_scratch, p_sklearn, atol=1e-12):
        raise AssertionError("Sai khác giữa bản tự cài đặt và sklearn MultinomialNB.")


def evaluate_and_interpret() -> None:
    """Huấn luyện, so sánh các mô hình trên tập phản hồi tiếng Việt và phân tích lỗi."""
    texts, labels, class_names = build_vietnamese_feedback_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, stratify=labels, random_state=SEED
    )

    print(f"\n=== So sánh mô hình trên tập dữ liệu tiếng Việt (train={len(X_train)}, test={len(X_test)}) ===")
    pipelines = build_pipelines()
    results: dict[str, tuple[float, float, np.ndarray]] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        results[name] = (acc, macro_f1, y_pred)
        print(f"{name:<32} | Accuracy={acc:.4f} | Macro-F1={macro_f1:.4f}")

    logreg_pipe = pipelines["TF-IDF + LogReg (1,2-gram)"]
    y_pred_lr = results["TF-IDF + LogReg (1,2-gram)"][2]
    cm = confusion_matrix(y_test, y_pred_lr)
    print("\n=== Ma trận nhầm lẫn (TF-IDF + LogReg) ===")
    print("Lớp theo hàng/cột:", class_names)
    print(cm)

    vec = logreg_pipe.named_steps["vec"]
    clf = logreg_pipe.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())

    print("\n=== Top 5 đặc trưng có trọng số cao nhất theo từng lớp (LogReg) ===")
    for idx, cname in enumerate(class_names):
        top_idx = np.argsort(clf.coef_[idx])[::-1][:5]
        pairs = [f"{feature_names[j]} ({clf.coef_[idx, j]:+.3f})" for j in top_idx]
        print(f"Lớp '{cname}': {', '.join(pairs)}")

    print("\n=== Phân tích một số mẫu dự đoán sai (TF-IDF + LogReg) ===")
    errors_found = 0
    for text, true_lbl, pred_lbl in zip(X_test, y_test, y_pred_lr):
        if true_lbl != pred_lbl:
            errors_found += 1
            print(f"- Thật: [{class_names[true_lbl]}] | Dự đoán: [{class_names[pred_lbl]}] | Câu: \"{text}\"")
    if errors_found == 0:
        print("Không có lỗi trên tập test.")


def main() -> None:
    verify_hand_example()
    evaluate_and_interpret()


if __name__ == "__main__":
    main()
