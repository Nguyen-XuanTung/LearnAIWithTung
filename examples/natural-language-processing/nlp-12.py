"""NLP-12: Dự án NLP hoàn chỉnh - Phân loại văn bản và tìm kiếm ngữ nghĩa tiếng Việt."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
import time
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)


# === SNIPPET: preprocessing_segmentation | Chuẩn hóa Unicode NFC, tách từ ghép và subword ===
COMPOUND_WORDS: set[str] = {
    # Công nghệ & AI
    "trí tuệ nhân tạo", "xử lý ngôn ngữ tự nhiên", "thị giác máy tính",
    "mạng nơ ron", "mạng tích chập", "học máy", "học sâu", "học tăng cường",
    "dữ liệu", "thuật toán", "mô hình", "mã nguồn", "mã nguồn mở", "phần mềm",
    "hệ thống", "bảo mật", "an ninh mạng", "điện toán đám mây", "lập trình",
    "lập trình viên", "cơ sở dữ liệu", "tìm kiếm", "ngữ nghĩa", "phân loại",
    "nhận diện", "nhận dạng", "dự đoán", "dự báo", "tối ưu hóa", "đặc trưng",
    "huấn luyện", "suy luận", "trợ lý ảo", "ứng dụng", "giao diện", "máy chủ",
    "tốc độ", "công nghệ", "tự động", "bộ nhớ", "trình biên dịch", "cảm xúc",
    # Y tế & Sức khỏe
    "bệnh viện", "bác sĩ", "y tá", "bệnh nhân", "người bệnh", "sức khỏe",
    "y tế", "khám bệnh", "chẩn đoán", "điều trị", "xét nghiệm", "tiêm chủng",
    "vắc xin", "huyết áp", "tim mạch", "nhịp tim", "tiểu đường", "đường huyết",
    "dinh dưỡng", "thuốc men", "phòng khám", "cấp cứu", "hồi phục",
    "triệu chứng", "miễn dịch", "phẫu thuật", "bảo hiểm y tế", "y khoa",
    "bệnh lý", "chế độ ăn", "tập luyện", "giấc ngủ", "kháng sinh",
    "vật lý trị liệu", "răng miệng", "thị lực", "tiêu hóa", "hô hấp",
    # Tài chính & Ngân hàng
    "ngân hàng", "tài chính", "lãi suất", "tín dụng", "trái phiếu",
    "cổ phiếu", "thanh toán", "chuyển khoản", "tài khoản", "khoản vay",
    "đầu tư", "nhà đầu tư", "tiết kiệm", "lạm phát", "tỷ giá", "chứng khoán",
    "ví điện tử", "thẻ tín dụng", "bảo hiểm", "lợi nhuận", "rủi ro",
    "thu nhập", "chi tiêu", "ngân sách", "kiểm toán", "giao dịch",
    "thị trường", "tài sản", "vốn hóa", "giải ngân", "thế chấp", "nợ xấu",
    "cổ tức", "lãi kép", "thanh khoản", "ngoại tệ", "doanh thu", "kế toán",
    # Giáo dục & Học đường
    "sinh viên", "giảng viên", "học sinh", "giáo viên", "đại học",
    "giáo dục", "học bổng", "giáo trình", "nghiên cứu", "thực tập",
    "tốt nghiệp", "luận văn", "đồ án", "khóa học", "bài giảng", "kỳ thi",
    "tuyển sinh", "thư viện", "phòng thí nghiệm", "học phí", "tín chỉ",
    "kiến thức", "kỹ năng", "học tập", "điểm số", "học đường", "bài tập",
    "chuyên ngành", "hội thảo", "đào tạo", "ngoại ngữ", "học bạ", "học phần",
    "phòng máy", "cố vấn học tập", "tạp chí khoa học", "nghiệm thu",
}


def normalize_vietnamese(text: str) -> str:
    """Chuẩn hóa về Unicode NFC, hạ chữ thường và làm sạch dấu câu."""
    nfc = unicodedata.normalize("NFC", text).lower()
    cleaned = re.sub(r"[^\w\s]", " ", nfc, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def segment_vietnamese(
    text: str,
    lexicon: set[str] = COMPOUND_WORDS,
    max_ngram: int | None = None,
) -> list[str]:
    """Tách từ tiếng Việt bằng Longest Matching từ trái sang phải."""
    cleaned = normalize_vietnamese(text)
    if not cleaned:
        return []
    norm_lex = {unicodedata.normalize("NFC", w).strip().lower() for w in lexicon}
    effective_max = (
        max_ngram
        if max_ngram is not None
        else max((len(p.split()) for p in norm_lex), default=1)
    )
    syllables = cleaned.split(" ")
    tokens: list[str] = []
    i = 0
    n = len(syllables)
    while i < n:
        matched = False
        upper = min(effective_max, n - i)
        for length in range(upper, 1, -1):
            phrase = " ".join(syllables[i : i + length])
            if phrase in norm_lex:
                tokens.append(phrase.replace(" ", "_"))
                i += length
                matched = True
                break
        if not matched:
            tokens.append(syllables[i])
            i += 1
    return tokens


def extract_word_and_subword_tokens(text: str) -> list[str]:
    """Kết hợp từ ghép đã tách và các mảnh subword 3 ký tự để giảm tỷ lệ OOV."""
    words = segment_vietnamese(text)
    features: list[str] = []
    for w in words:
        features.append(w)
        # Tách các âm tiết trong từ ghép để giữ chia sẻ nghĩa bộ phận (ví dụ: học_máy -> học, máy)
        if "_" in w:
            for part in w.split("_"):
                if len(part) >= 2:
                    features.append(f"syl:{part}")
        # Subword character 3-gram cho từng từ (kiểu FastText)
        padded = f"<{w.replace('_', '')}>"
        if len(padded) >= 4:
            for idx in range(len(padded) - 2):
                features.append(f"sub:{padded[idx : idx + 3]}")
    return features


def segmented_text(text: str) -> str:
    """Trả về chuỗi token phân tách bởi khoảng trắng cho TfidfVectorizer."""
    return " ".join(segment_vietnamese(text))


# === SNIPPET: dataset_and_split | Tập dữ liệu tiếng Việt 240 câu (4 chủ đề) và chia tập không rò rỉ ===
def build_vietnamese_topic_dataset() -> tuple[list[str], np.ndarray, list[str]]:
    """Tạo 240 câu tiếng Việt thuộc 4 chủ đề cân bằng (60 câu mỗi lớp)."""
    class_names = [
        "Công nghệ & AI",
        "Y tế & Sức khỏe",
        "Tài chính & Ngân hàng",
        "Giáo dục & Học đường",
    ]

    tech_ai = [
        "Mô hình học sâu đạt độ chính xác cao khi phân loại hình ảnh và văn bản.",
        "Thuật toán tối ưu hóa giúp mạng nơ ron hội tụ nhanh hơn trên CPU.",
        "Hệ thống xử lý ngôn ngữ tự nhiên hỗ trợ tìm kiếm tài liệu tiếng Việt.",
        "Kỹ sư phần mềm triển khai dịch vụ tìm kiếm ngữ nghĩa bằng vector.",
        "Cơ sở dữ liệu lưu trữ hàng triệu bản ghi và truy vấn trong vài mili giây.",
        "Công nghệ điện toán đám mây cho phép mở rộng máy chủ linh hoạt.",
        "Chuyên gia an ninh mạng phát hiện lỗ hổng bảo mật trong mã nguồn.",
        "Trí tuệ nhân tạo tự động tóm tắt văn bản dài thành các ý chính.",
        "Mạng tích chập nhận diện biển số xe trong điều kiện thiếu sáng.",
        "Lập trình viên viết kiểm thử đơn vị để đảm bảo phần mềm ổn định.",
        "Bộ tách từ con BPE giảm tỷ lệ từ ngoài từ vựng trong mô hình ngôn ngữ.",
        "Hệ thống gợi ý phân tích hành vi người dùng để đề xuất nội dung số phù hợp.",
        "Nén mô hình bằng lượng tử hóa giúp suy luận nhanh trên thiết bị di động.",
        "Giao diện lập trình ứng dụng trả về kết quả định dạng JSON chuẩn hóa.",
        "Đội ngũ kỹ thuật thiết kế kiến trúc hệ thống phân tán chịu lỗi cao.",
        "Học máy giúp dự đoán nhu cầu lưu lượng mạng theo từng khung giờ.",
        "Thuật toán tìm kiếm xấp xỉ láng giềng gần nhất tăng tốc truy vấn vector.",
        "Phiên bản phần mềm mới vá lỗi tràn bộ nhớ ở tầng xử lý dữ liệu.",
        "Trợ lý ảo hiểu câu hỏi tiếng Việt có dấu lẫn không dấu nhờ chuẩn hóa.",
        "Công cụ kiểm soát phiên bản ghi lại toàn bộ lịch sử chỉnh sửa mã nguồn.",
        "Kỹ thuật tinh chỉnh tham số hiệu quả giúp giảm chi phí huấn luyện AI.",
        "Cơ chế chú ý cho phép mô hình liên kết các từ cách xa nhau trong câu.",
        "Hệ thống giám sát ghi nhận tốc độ phản hồi máy chủ giảm mạnh buổi tối.",
        "Thị giác máy tính đo lường kích thước linh kiện trên dây chuyền sản xuất.",
        "Mô hình phân tích cảm xúc nhận biết bình luận tiêu cực trên diễn đàn.",
        "Quy trình làm sạch dữ liệu loại bỏ bản ghi trùng lặp trước khi huấn luyện.",
        "Nền tảng lưu trữ đám mây mã hóa toàn bộ tệp tin của người dùng.",
        "Học tăng cường điều khiển cánh tay robot gắp vật thể chính xác.",
        "Bộ nhớ đệm giúp giảm tải truy vấn lặp lại lên cơ sở dữ liệu chính.",
        "Trình biên dịch tối ưu mã máy để phần mềm chạy nhanh và ít tốn RAM.",
        "Kiến trúc Transformer xử lý song song các chuỗi token thay vì tuần tự.",
        "Kỹ sư dữ liệu xây dựng đường ống tổng hợp log theo thời gian thực.",
        "Ứng dụng di động tích hợp nhận dạng giọng nói tiếng Việt ba miền.",
        "Thuật toán phân cụm nhóm các bài báo có nội dung tương đồng tự động.",
        "Xác thực hai lớp nâng cao mức độ bảo mật cho hệ thống mạng nội bộ.",
        "Hệ thống phát hiện bất thường cảnh báo sớm truy cập trái phép vào máy chủ.",
        "Thư viện mã nguồn mở giúp cộng đồng tái lập thí nghiệm học máy dễ dàng.",
        "Mô hình dự báo thời tiết xử lý dữ liệu vệ tinh có độ phân giải lớn.",
        "Giao thức truyền tải bảo mật mã hóa gói tin giữa trình duyệt và máy chủ.",
        "Bộ lọc thư rác kết hợp biểu diễn TF-IDF và hồi quy tuyến tính.",
        "Kỹ thuật giảm chiều dữ liệu trực quan hóa không gian embedding hai chiều.",
        "Hệ thống cân bằng tải phân phối lưu lượng đều cho cụm máy chủ web.",
        "Công nghệ nhận dạng ký tự quang học số hóa tài liệu giấy nhanh chóng.",
        "Cập nhật chỉ mục tìm kiếm theo thời gian thực khi có dữ liệu mới.",
        "Phần mềm quản lý dự án theo dõi tiến độ từng tính năng lập trình.",
        "Hàm mất mát tương phản kéo các câu đồng nghĩa lại gần nhau trong không gian vector.",
        "Đánh giá mô hình phân loại cần xem xét cả Macro-F1 bên cạnh độ chính xác.",
        "Ứng dụng trí tuệ nhân tạo hỗ trợ tự động hóa quy trình kiểm tra sản phẩm.",
        "Kho dữ liệu mở cung cấp bộ ngữ liệu chuẩn cho nghiên cứu ngôn ngữ.",
        "Kỹ sư hệ thống đo độ trễ suy luận của mô hình mạng nơ ron trên CPU.",
        "Mạng nơ ron học biểu diễn embedding giúp tìm kiếm văn bản không cần khớp từ khóa.",
        "Hệ thống sao lưu tự động bảo vệ cơ sở dữ liệu trước sự cố phần cứng.",
        "Thuật toán phân loại văn bản trích xuất đặc trưng n-gram từ tập huấn luyện.",
        "Giao diện web tải nhanh nhờ nén tài nguyên tĩnh và lưu bộ nhớ đệm trình duyệt.",
        "Công cụ phân tích mã nguồn tĩnh phát hiện lỗi bảo mật trước khi phát hành.",
        "Đường ống huấn luyện mô hình lưu checkpoint tốt nhất trên tập kiểm định.",
        "Trí tuệ nhân tạo tạo sinh cần kiểm chứng thông tin để hạn chế bịa đặt.",
        "Ứng dụng tìm kiếm ngữ nghĩa dùng tích vô hướng trên vector chuẩn hóa L2.",
        "Kỹ sư phần mềm tối ưu truy vấn SQL để giảm thời gian phản hồi hệ thống.",
        "Mô hình học máy hỗ trợ bác sĩ phân tích dữ liệu bệnh án tại bệnh viện.",  # giao thoa y tế
    ]

    healthcare = [
        "Bác sĩ đo huyết áp và kiểm tra nhịp tim cho bệnh nhân cao tuổi.",
        "Bệnh viện mở rộng phòng khám chuyên khoa tim mạch để giảm quá tải.",
        "Tiêm chủng vắc xin định kỳ giúp tăng cường hệ miễn dịch cho trẻ nhỏ.",
        "Xét nghiệm máu lúc đói hỗ trợ phát hiện sớm nguy cơ tiểu đường.",
        "Chế độ ăn nhiều rau xanh và ít muối rất tốt cho sức khỏe tim mạch.",
        "Người bệnh cần uống thuốc theo đúng đơn kê của bác sĩ điều trị.",
        "Tập luyện thể dục đều đặn ba mươi phút mỗi ngày cải thiện giấc ngủ.",
        "Phòng cấp cứu tiếp nhận bệnh nhân bị chấn thương phần mềm do tai nạn.",
        "Y tá hướng dẫn người nhà theo dõi thân nhiệt và triệu chứng sau phẫu thuật.",
        "Chẩn đoán sớm ung thư phổi giúp nâng cao đáng kể cơ hội hồi phục.",
        "Khám sức khỏe tổng quát định kỳ sáu tháng một lần bảo vệ cơ thể.",
        "Thiếu ngủ kéo dài làm suy giảm trí nhớ và rối loạn chuyển hóa.",
        "Bệnh nhân tiểu đường cần kiểm soát lượng đường huyết sau mỗi bữa ăn.",
        "Dinh dưỡng hợp lý kết hợp vận động giúp duy trì sức khỏe ổn định.",
        "Bác sĩ chuyên khoa hô hấp khuyến cáo đeo khẩu trang khi trời trở lạnh.",
        "Siêu âm ổ bụng là phương pháp chẩn đoán hình ảnh an toàn không xâm lấn.",
        "Phòng khám đa khoa cung cấp dịch vụ đặt lịch khám bệnh trực tuyến.",
        "Người cao tuổi nên bổ sung canxi và vitamin D để phòng loãng xương.",
        "Sốt xuất huyết có triệu chứng sốt cao đột ngột và đau nhức cơ thể.",
        "Rửa tay bằng xà phòng thường xuyên hạn chế lây nhiễm vi khuẩn đường ruột.",
        "Phẫu thuật nội soi giúp vết mổ nhỏ và rút ngắn thời gian nằm bệnh viện.",
        "Căng thẳng tâm lý kéo dài ảnh hưởng xấu đến dạ dày và tiêu hóa.",
        "Bảo hiểm y tế chi trả phần lớn chi phí điều trị nội trú tại bệnh viện.",
        "Bác sĩ khuyên hạn chế thực phẩm chế biến sẵn để bảo vệ gan thận.",
        "Theo dõi chỉ số đường huyết tại nhà giúp điều chỉnh liều thuốc kịp thời.",
        "Phục hồi chức năng sau tai biến đòi hỏi kiên trì tập vật lý trị liệu.",
        "Trẻ em bị ho kéo dài kèm khó thở cần được đưa tới cơ sở y tế ngay.",
        "Uống đủ nước mỗi ngày hỗ trợ quá trình trao đổi chất của cơ thể.",
        "Thuốc kháng sinh chỉ trị nhiễm khuẩn chứ không điều trị cảm cúm do virus.",
        "Trung tâm y tế dự phòng tổ chức chiến dịch tiêm chủng vắc xin mùa đông.",
        "Đo điện tâm đồ giúp phát hiện rối loạn nhịp tim và bệnh lý tim mạch.",
        "Bác sĩ dinh dưỡng thiết kế thực đơn giảm mỡ máu cho bệnh nhân béo phì.",
        "Chăm sóc sức khỏe răng miệng đúng cách ngăn ngừa viêm nướu hiệu quả.",
        "Bệnh viện tuyến tỉnh nâng cấp thiết bị chụp cộng hưởng từ chẩn đoán bệnh.",
        "Người bị dị ứng thời tiết thường hắt hơi và nghẹt mũi vào sáng sớm.",
        "Hiến máu nhân đạo cứu sống nhiều ca cấp cứu nguy kịch tại bệnh viện.",
        "Kiểm tra thị lực định kỳ giúp phát hiện sớm tật cận thị và suy giảm thị giác.",
        "Sử dụng thuốc giảm đau quá liều có thể gây tổn thương niêm mạc dạ dày.",
        "Môi trường phòng bệnh sạch sẽ giúp giảm nguy cơ nhiễm khuẩn bệnh viện.",
        "Bác sĩ sản khoa tư vấn bổ sung sắt và axit folic cho phụ nữ mang thai.",
        "Bệnh nhân sau ghép tạng phải tuân thủ phác đồ điều trị chống thải ghép.",
        "Tầm soát huyết áp định kỳ ngăn ngừa biến chứng đột quỵ nguy hiểm.",
        "Vật lý trị liệu kết hợp xoa bóp giúp giảm đau mỏi vai gáy mãn tính.",
        "Ngộ độc thực phẩm gây buồn nôn, đau bụng và mất nước cấp tính.",
        "Giữ tinh thần lạc quan hỗ trợ hệ miễn dịch hoạt động hiệu quả hơn.",
        "Thảo dược tự nhiên hỗ trợ điều hòa giấc ngủ và giảm căng thẳng nhẹ.",
        "Phòng xét nghiệm đạt chuẩn đảm bảo độ chính xác của kết quả sinh hóa.",
        "Bác sĩ đọc phim chụp phổi để đánh giá mức độ tổn thương hô hấp.",
        "Vận động nhẹ nhàng sau bữa ăn giúp ổn định tiêu hóa và đường huyết.",
        "Khám bệnh định kỳ giúp phát hiện sớm các bệnh lý tim mạch tiềm ẩn.",
        "Tiêm phòng cúm hàng năm bảo vệ người cao tuổi và người có bệnh nền.",
        "Bệnh nhân suy thận cần tuân thủ chế độ ăn giảm đạm và muối theo chỉ định.",
        "Dịch vụ cấp cứu ngoại viện sơ cứu kịp thời trước khi đưa tới bệnh viện.",
        "Giữ ấm cổ họng và uống nước ấm giúp giảm triệu chứng viêm họng cấp.",
        "Bác sĩ nhi khoa theo dõi cân nặng, chiều cao và lịch tiêm chủng của trẻ.",
        "Xét nghiệm tổng phân tích nước tiểu hỗ trợ phát hiện viêm đường tiết niệu.",
        "Tập thở sâu mỗi sáng cải thiện dung tích phổi và sức khỏe hô hấp.",
        "Phòng ngừa tiểu đường bắt đầu từ việc giảm đồ uống nhiều đường tinh luyện.",
        "Điều trị bệnh lý mãn tính đòi hỏi bệnh nhân tái khám đúng lịch hẹn bác sĩ.",
        "Trợ lý ảo y tế nhắc lịch uống thuốc và lịch tái khám cho bệnh nhân.",  # giao thoa công nghệ
    ]

    finance = [
        "Ngân hàng nhà nước điều chỉnh lãi suất điều hành để kiểm soát lạm phát.",
        "Khách hàng mở tài khoản tiết kiệm trực tuyến để hưởng lãi suất ưu đãi.",
        "Thị trường chứng khoán biến động mạnh sau báo cáo kết quả kinh doanh quý.",
        "Thanh toán không dùng tiền mặt qua ví điện tử ngày càng phổ biến.",
        "Nhà đầu tư phân bổ vốn vào cổ phiếu và trái phiếu để giảm rủi ro.",
        "Khoản vay thế chấp mua nhà có thời hạn trả góp lên tới hai mươi năm.",
        "Thẻ tín dụng cho phép chi tiêu trước và thanh toán sao kê sau bốn lăm ngày.",
        "Tỷ giá ngoại tệ tăng nhẹ do nhu cầu nhập khẩu nguyên liệu cuối năm.",
        "Chuyên viên tài chính lập kế hoạch ngân sách chi tiêu hàng tháng.",
        "Doanh nghiệp phát hành trái phiếu để huy động vốn mở rộng sản xuất.",
        "Chuyển khoản liên ngân hàng nhanh hoạt động suốt cả ngày lẫn đêm.",
        "Rủi ro tín dụng tăng cao khi nhiều khách hàng chậm trả khoản vay đúng hạn.",
        "Quỹ đầu tư chỉ số phù hợp với người mới tích lũy tài sản dài hạn.",
        "Kiểm toán độc lập xác minh tính minh bạch của báo cáo tài chính.",
        "Lợi nhuận ròng của ngân hàng thương mại tăng trưởng nhờ thu phí dịch vụ.",
        "Lạm phát làm giảm sức mua của đồng tiền nếu thu nhập không tăng.",
        "Người gửi tiền so sánh lãi suất tiết kiệm kỳ hạn sáu tháng giữa các ngân hàng.",
        "Bảo hiểm nhân thọ kết hợp tích lũy tài chính bảo vệ rủi ro cho gia đình.",
        "Giao dịch mua bán cổ phiếu được khớp lệnh tự động trên sàn chứng khoán.",
        "Ngân hàng số rút ngắn thời gian giải ngân khoản vay tiêu dùng cá nhân.",
        "Đa dạng hóa danh mục đầu tư giúp hạn chế thua lỗ khi thị trường giảm.",
        "Thuế thu nhập cá nhân được khấu trừ trực tiếp trước khi chi trả lương.",
        "Chính sách miễn phí chuyển khoản thu hút nhiều người mở tài khoản ngân hàng.",
        "Vốn hóa thị trường của nhiều doanh nghiệp tăng trưởng mạnh trong quý này.",
        "Tín dụng xanh ưu tiên cấp vốn cho các dự án năng lượng sạch.",
        "Khách hàng kích hoạt cảnh báo biến động số dư để theo dõi mọi giao dịch.",
        "Lãi kép giúp khoản tiết kiệm nhỏ tăng trưởng đáng kể sau nhiều năm.",
        "Báo cáo tài chính phản ánh khả năng thanh khoản và lợi nhuận của công ty.",
        "Tỷ lệ nợ xấu được ngân hàng kiểm soát dưới ngưỡng an toàn quy định.",
        "Ví điện tử liên kết trực tiếp với tài khoản ngân hàng để thanh toán hóa đơn.",
        "Nhà đầu tư định giá cổ phiếu dựa trên dòng tiền và lợi nhuận tương lai.",
        "Quản lý chi tiêu cá nhân bắt đầu từ việc lập ngân sách hàng tháng.",
        "Ngân hàng trung ương giữ ổn định tỷ giá nhằm hỗ trợ xuất khẩu.",
        "Hạn mức thẻ tín dụng phụ thuộc vào thu nhập và lịch sử tín dụng.",
        "Quỹ dự phòng tài chính tương đương sáu tháng chi tiêu thiết yếu.",
        "Thanh toán bằng mã QR giúp cửa hàng đối soát doanh thu cuối ngày nhanh.",
        "Lãi suất thả nổi thay đổi theo biến động thị trường tài chính.",
        "Công ty bảo hiểm thẩm định hồ sơ bồi thường thiệt hại tài sản.",
        "Đầu tư vàng thường được chọn làm kênh trú ẩn khi lạm phát tăng cao.",
        "Giao dịch ngoại tệ tiềm ẩn rủi ro tỷ giá với nhà đầu tư mới.",
        "Hệ thống chấm điểm tín dụng đánh giá khả năng trả nợ của người vay.",
        "Doanh nghiệp sử dụng thư tín dụng để đảm bảo thanh toán thương mại quốc tế.",
        "Cổ tức bằng tiền mặt được chuyển thẳng vào tài khoản chứng khoán.",
        "Chiết khấu thương mại giúp tăng doanh thu nhưng cần cân đối lợi nhuận.",
        "Ngân hàng yêu cầu xác thực giao dịch đối với các khoản chuyển tiền lớn.",
        "Bảng cân đối kế toán liệt kê đầy đủ tài sản và nợ phải trả của doanh nghiệp.",
        "Tiền gửi tiết kiệm có kỳ hạn mang lại lãi suất ổn định ít rủi ro.",
        "Sàn chứng khoán công bố thông tin minh bạch bảo vệ quyền lợi nhà đầu tư.",
        "Phần mềm kế toán tự động xuất hóa đơn và tính nghĩa vụ thuế doanh nghiệp.",
        "Ngân hàng cung cấp gói vay ưu đãi lãi suất thấp cho doanh nghiệp vừa và nhỏ.",
        "Phí chuyển khoản quốc tế và chênh lệch tỷ giá ảnh hưởng chi phí nhập khẩu.",
        "Thẻ tín dụng hoàn tiền ưu đãi khi thanh toán hóa đơn siêu thị và đi lại.",
        "Nhà đầu tư theo dõi chỉ số lạm phát và lãi suất trước khi mua trái phiếu.",
        "Quản trị rủi ro tài chính giúp doanh nghiệp tránh khủng hoảng thanh khoản.",
        "Tiết kiệm tự động hàng tháng giúp tích lũy vốn cho kế hoạch mua nhà.",
        "Báo cáo kiểm toán quý khẳng định tình hình tài sản và doanh thu ổn định.",
        "Giao dịch ví điện tử cần mật khẩu và mã xác thực để tránh mất tiền.",
        "Lãi suất huy động tăng khiến dòng tiền quay trở lại kênh gửi tiết kiệm.",
        "Khoản vay tín chấp giải ngân nhanh dựa trên bảng lương hàng tháng.",
        "Khoa tài chính ngân hàng tổ chức hội thảo phân tích thị trường chứng khoán.",  # giao thoa giáo dục
    ]

    education = [
        "Sinh viên năm ba chuẩn bị đề cương nghiên cứu khoa học cùng giảng viên.",
        "Trường đại học công bố danh sách học bổng khuyến khích học tập học kỳ mới.",
        "Giáo trình nhập môn lập trình hướng dẫn chi tiết kiến thức nền tảng.",
        "Kỳ thi tốt nghiệp trung học phổ thông diễn ra nghiêm túc tại các điểm thi.",
        "Thư viện đại học mở cửa đến tối muộn phục vụ sinh viên ôn tập kỳ thi.",
        "Khóa học trực tuyến giúp học viên bổ sung kiến thức ngoại ngữ linh hoạt.",
        "Giảng viên tổ chức thảo luận nhóm để rèn luyện kỹ năng phản biện trên lớp.",
        "Phòng thí nghiệm vật lý trang bị thêm nhiều bộ dụng cụ thực hành mới.",
        "Hội đồng bảo vệ luận văn đánh giá cao tính thực tiễn của đề tài tốt nghiệp.",
        "Sinh viên đăng ký tín chỉ học phần chuyên ngành qua cổng đào tạo.",
        "Thực tập tại doanh nghiệp giúp sinh viên áp dụng kiến thức vào thực tế.",
        "Giáo viên đổi mới phương pháp giảng dạy bằng bài tập tương tác trực quan.",
        "Chính sách miễn giảm học phí hỗ trợ học sinh vùng khó khăn tiếp tục học tập.",
        "Tân sinh viên tham gia tuần sinh hoạt đầu khóa để làm quen môi trường đại học.",
        "Hội thảo hướng nghiệp kết nối nhà tuyển dụng với sinh viên sắp tốt nghiệp.",
        "Điểm số đánh giá học phần gồm chuyên cần, bài tập lớn và thi cuối kỳ.",
        "Nghiên cứu sinh trình bày kết quả thử nghiệm tại hội thảo khoa học trẻ.",
        "Câu lạc bộ tiếng Anh học đường tổ chức buổi giao lưu luyện kỹ năng nói.",
        "Nhà trường cập nhật chương trình đào tạo đại học theo chuẩn đầu ra mới.",
        "Học sinh ôn luyện giải đề toán nâng cao chuẩn bị cho kỳ thi tuyển sinh.",
        "Giáo dục STEM khuyến khích học sinh tự chế tạo mô hình khoa học đơn giản.",
        "Giảng viên giải đáp thắc mắc bài tập về nhà trên diễn đàn lớp học.",
        "Ký túc xá đại học bố trí phòng tự học yên tĩnh phục vụ sinh viên ôn bài.",
        "Sinh viên trao đổi quốc tế học hỏi văn hóa và phương pháp nghiên cứu mới.",
        "Bài giảng điện tử kết hợp video minh họa giúp học sinh dễ tiếp thu kiến thức.",
        "Phương thức tuyển sinh đại học xét kết hợp học bạ và điểm thi đánh giá năng lực.",
        "Thầy cô hướng dẫn học sinh kỹ năng ghi chép và lập kế hoạch học tập.",
        "Tạp chí khoa học của trường đại học xuất bản nhiều công trình nghiên cứu mới.",
        "Sinh viên nhận chứng chỉ hoàn thành khóa học kỹ năng thuyết trình chuyên nghiệp.",
        "Phòng đào tạo thông báo lịch thi lại và quy trình phúc khảo điểm số.",
        "Học bổng toàn phần tạo điều kiện cho sinh viên xuất sắc du học sau đại học.",
        "Hoạt động ngoại khóa học đường giúp học sinh phát triển kỹ năng làm việc nhóm.",
        "Giáo viên chủ nhiệm trao đổi với phụ huynh về kết quả học tập của học sinh.",
        "Trung tâm ngoại ngữ kiểm tra trình độ đầu vào để xếp lớp học phù hợp.",
        "Đề tài nghiên cứu của nhóm sinh viên đạt giải nhất cuộc thi học thuật.",
        "Tài liệu giáo trình số hóa giúp sinh viên tra cứu kiến thức mọi lúc.",
        "Thực hành tại phòng máy giúp sinh viên hiểu sâu hơn nội dung bài giảng.",
        "Nhà trường khen thưởng các giảng viên có thành tích giảng dạy xuất sắc.",
        "Kỹ năng tự học suốt đời rất cần thiết cho sinh viên trong môi trường đại học.",
        "Sinh viên năm cuối hoàn thiện báo cáo thực tập trước hạn nộp cho khoa.",
        "Chương trình cố vấn học tập hỗ trợ tân sinh viên chọn đúng tín chỉ học phần.",
        "Trường học tổ chức ngày hội đọc sách nhằm lan tỏa văn hóa đọc học đường.",
        "Học viên lớp bồi dưỡng nghiệp vụ hoàn thành bài kiểm tra cuối khóa học.",
        "Giáo dục đại học chú trọng gắn kết lý thuyết với kỹ năng thực hành.",
        "Quỹ khuyến học trao học bổng cho học sinh vượt khó đạt điểm số cao.",
        "Khảo sát cuối học kỳ ghi nhận phản hồi của sinh viên về chất lượng bài giảng.",
        "Sinh viên bảo vệ đồ án tốt nghiệp trước hội đồng giảng viên chuyên ngành.",
        "Giáo viên hướng dẫn học sinh làm thí nghiệm hóa học an toàn trên lớp.",
        "Trường đại học mở chương trình đào tạo liên kết quốc tế bậc cử nhân.",
        "Học sinh chuẩn bị hồ sơ xét tuyển đại học và chọn chuyên ngành phù hợp.",
        "Thư viện bổ sung hàng trăm đầu sách giáo trình và tài liệu tham khảo mới.",
        "Sinh viên tham gia kỳ thi học sinh giỏi và Olympic tin học cấp quốc gia.",
        "Giảng viên thiết kế bài tập trắc nghiệm giúp sinh viên tự kiểm tra kiến thức.",
        "Học phí đại học được công bố công khai trước mỗi kỳ tuyển sinh hàng năm.",
        "Lớp học ngoại ngữ tăng cường kỹ năng nghe nói qua hoạt động đóng vai.",
        "Nghiên cứu khoa học sinh viên rèn luyện tư duy phản biện và viết báo cáo.",
        "Nhà trường cấp tài khoản thư viện số miễn phí cho toàn bộ tân sinh viên.",
        "Hội đồng khoa nghiệm thu giáo trình mới biên soạn cho học kỳ tới.",
        "Bác sĩ giảng viên hướng dẫn sinh viên y khoa thực hành thăm khám tại giảng đường.",  # giao thoa y tế
        "Sinh viên chuyên ngành trí tuệ nhân tạo thực tập xây dựng mô hình tìm kiếm.",  # giao thoa AI
    ]

    texts = tech_ai + healthcare + finance + education
    labels = np.array([0] * 60 + [1] * 60 + [2] * 60 + [3] * 60, dtype=np.int64)
    return texts, labels, class_names


def split_dataset(
    texts: list[str],
    labels: np.ndarray,
) -> tuple[list[str], list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Chia phân tầng: Train 160 (40/lớp), Val 40 (10/lớp), Test 40 (10/lớp)."""
    idx_all = np.arange(len(texts))
    idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
        idx_all, labels, test_size=80, stratify=labels, random_state=SEED
    )
    idx_va, idx_te, y_va, y_te = train_test_split(
        idx_tmp, y_tmp, test_size=40, stratify=y_tmp, random_state=SEED
    )
    x_tr = [texts[i] for i in idx_tr]
    x_va = [texts[i] for i in idx_va]
    x_te = [texts[i] for i in idx_te]
    return x_tr, x_va, x_te, y_tr, y_va, y_te


# === SNIPPET: classification_comparison | So sánh TF-IDF + LogisticRegression và Neural Subword Embedding ===
def build_vocab(tokenized_texts: list[list[str]], min_freq: int = 2) -> dict[str, int]:
    """Xây dựng từ điển chỉ từ tập huấn luyện với [PAD]=0 và [UNK]=1."""
    counts: dict[str, int] = {}
    for tokens in tokenized_texts:
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for tok in sorted(counts):
        if counts[tok] >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode_tokens(
    tokenized_texts: list[list[str]],
    vocab: dict[str, int],
    max_len: int,
) -> torch.Tensor:
    """Chuyển danh sách token thành tensor chỉ số (N, max_len) có đệm [PAD]=0."""
    mat = np.zeros((len(tokenized_texts), max_len), dtype=np.int64)
    unk_id = vocab["[UNK]"]
    for i, tokens in enumerate(tokenized_texts):
        for j, tok in enumerate(tokens[:max_len]):
            mat[i, j] = vocab.get(tok, unk_id)
    return torch.tensor(mat, dtype=torch.long)


class NeuralTextEncoderClassifier(nn.Module):
    """Bộ mã hóa Mean-Pooling Subword Embedding với vector chuẩn hóa L2 và đầu phân loại."""

    def __init__(self, vocab_size: int, emb_dim: int, proj_dim: int, num_classes: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, proj_dim)
        self.dropout = nn.Dropout(0.30)
        self.classifier = nn.Linear(proj_dim, num_classes)

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Tính vector biểu diễn câu đã chuẩn hóa L2 kích thước (N, proj_dim)."""
        emb = self.embedding(token_ids)
        mask = (token_ids != 0).unsqueeze(-1).float()
        summed = (emb * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_emb = summed / lengths
        hidden = F.relu(self.proj(mean_emb))
        return F.normalize(hidden, p=2, dim=1)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_vec = self.encode(token_ids)
        logits = self.classifier(self.dropout(emb_vec))
        return logits, emb_vec


def supervised_contrastive_cosine_loss(
    emb: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.20,
) -> torch.Tensor:
    """Kéo các câu cùng chủ đề lại gần và đẩy các câu khác chủ đề ra xa theo cosine."""
    sim_matrix = emb @ emb.T / temperature
    n = labels.size(0)
    mask_self = torch.eye(n, dtype=torch.bool, device=emb.device)
    same_label = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~mask_self)
    if not same_label.any():
        return torch.tensor(0.0, device=emb.device)

    logits = sim_matrix.masked_fill(mask_self, float("-inf"))
    log_probs = F.log_softmax(logits, dim=1)
    pos_counts = same_label.sum(dim=1).clamp(min=1)
    loss_per_row = -(log_probs * same_label.float()).sum(dim=1) / pos_counts
    valid_rows = (same_label.sum(dim=1) > 0).float()
    return (loss_per_row * valid_rows).sum() / valid_rows.sum().clamp(min=1.0)


@dataclass
class ClassifierBenchmarkResult:
    """Kết quả huấn luyện và đánh giá hai mô hình phân loại trên cùng tập Test."""

    best_c: float
    tfidf_val_f1: float
    tfidf_pipe: Pipeline
    tfidf_te_pred: np.ndarray
    tfidf_te_probs: np.ndarray
    tfidf_te_acc: float
    tfidf_te_f1: float
    tfidf_cm: np.ndarray
    tfidf_latency_ms: float
    vocab: dict[str, int]
    max_len: int
    nn_model: NeuralTextEncoderClassifier
    nn_best_epoch: int
    nn_val_f1: float
    nn_te_pred: np.ndarray
    nn_te_probs: np.ndarray
    nn_te_acc: float
    nn_te_f1: float
    nn_cm: np.ndarray
    nn_latency_ms: float


def train_and_compare_classifiers(
    x_tr: list[str],
    x_va: list[str],
    x_te: list[str],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    y_te: np.ndarray,
    class_names: list[str],
) -> ClassifierBenchmarkResult:
    """Huấn luyện TF-IDF + LogReg và Neural Subword Embedding, chọn siêu tham số theo Val."""
    seg_tr = [segmented_text(t) for t in x_tr]
    seg_va = [segmented_text(t) for t in x_va]
    seg_te = [segmented_text(t) for t in x_te]

    best_c = 1.0
    best_val_f1 = -1.0
    best_tfidf_pipe: Pipeline | None = None
    for c_val in (0.5, 1.0, 2.0, 5.0):
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, min_df=1)),
            ("clf", LogisticRegression(C=c_val, max_iter=500, random_state=SEED)),
        ])
        pipe.fit(seg_tr, y_tr)
        val_pred = pipe.predict(seg_va)
        val_f1 = float(f1_score(y_va, val_pred, average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val
            best_tfidf_pipe = pipe

    assert best_tfidf_pipe is not None
    t0 = time.perf_counter()
    tfidf_te_probs = best_tfidf_pipe.predict_proba(seg_te)
    tfidf_latency_ms = (time.perf_counter() - t0) * 1000.0
    tfidf_te_pred = np.argmax(tfidf_te_probs, axis=1)

    tok_tr = [extract_word_and_subword_tokens(t) for t in x_tr]
    tok_va = [extract_word_and_subword_tokens(t) for t in x_va]
    tok_te = [extract_word_and_subword_tokens(t) for t in x_te]
    vocab = build_vocab(tok_tr, min_freq=2)
    max_len = max(len(t) for t in tok_tr) + 4

    ids_tr = encode_tokens(tok_tr, vocab, max_len)
    ids_va = encode_tokens(tok_va, vocab, max_len)
    ids_te = encode_tokens(tok_te, vocab, max_len)

    torch.manual_seed(SEED)
    model = NeuralTextEncoderClassifier(
        vocab_size=len(vocab),
        emb_dim=32,
        proj_dim=24,
        num_classes=len(class_names),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    ce_loss_fn = nn.CrossEntropyLoss()
    y_tr_tensor = torch.tensor(y_tr, dtype=torch.long)
    batch_size = 32
    n_train = ids_tr.size(0)

    best_state: dict[str, torch.Tensor] | None = None
    best_nn_val_f1 = -1.0
    best_epoch = 0
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(1, 46):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, batch_size):
            idx_b = perm[start : start + batch_size]
            xb, yb = ids_tr[idx_b], y_tr_tensor[idx_b]
            optimizer.zero_grad(set_to_none=True)
            logits, emb_vec = model(xb)
            loss_ce = ce_loss_fn(logits, yb)
            loss_con = supervised_contrastive_cosine_loss(emb_vec, yb, temperature=0.20)
            loss = loss_ce + 0.40 * loss_con
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_logits, _ = model(ids_va)
            va_pred = va_logits.argmax(dim=1).numpy()
            va_f1 = float(f1_score(y_va, va_pred, average="macro"))
            if va_f1 >= best_nn_val_f1:
                best_nn_val_f1 = va_f1
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        te_logits, _ = model(ids_te)
        nn_te_probs = F.softmax(te_logits, dim=1).numpy()
    nn_latency_ms = (time.perf_counter() - t1) * 1000.0
    nn_te_pred = np.argmax(nn_te_probs, axis=1)

    return ClassifierBenchmarkResult(
        best_c=best_c,
        tfidf_val_f1=best_val_f1,
        tfidf_pipe=best_tfidf_pipe,
        tfidf_te_pred=tfidf_te_pred,
        tfidf_te_probs=tfidf_te_probs,
        tfidf_te_acc=float(accuracy_score(y_te, tfidf_te_pred)),
        tfidf_te_f1=float(f1_score(y_te, tfidf_te_pred, average="macro")),
        tfidf_cm=confusion_matrix(y_te, tfidf_te_pred),
        tfidf_latency_ms=tfidf_latency_ms,
        vocab=vocab,
        max_len=max_len,
        nn_model=model,
        nn_best_epoch=best_epoch,
        nn_val_f1=best_nn_val_f1,
        nn_te_pred=nn_te_pred,
        nn_te_probs=nn_te_probs,
        nn_te_acc=float(accuracy_score(y_te, nn_te_pred)),
        nn_te_f1=float(f1_score(y_te, nn_te_pred, average="macro")),
        nn_cm=confusion_matrix(y_te, nn_te_pred),
        nn_latency_ms=nn_latency_ms,
    )


# === SNIPPET: semantic_search_and_error_analysis | Tìm kiếm ngữ nghĩa và phân tích lỗi ===
def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def evaluate_retrieval(
    corpus_texts: list[str],
    corpus_labels: np.ndarray,
    query_texts: list[str],
    query_labels: np.ndarray,
    tfidf_vectorizer: TfidfVectorizer,
    nn_model: NeuralTextEncoderClassifier,
    vocab: dict[str, int],
    max_len: int,
    alpha_hybrid: float = 0.65,
) -> dict[str, dict[str, float]]:
    """Đánh giá Precision@1, Precision@3 và MRR@5 cho TF-IDF, Dense Embedding và Hybrid."""
    corpus_seg = [segmented_text(t) for t in corpus_texts]
    query_seg = [segmented_text(t) for t in query_texts]

    tfidf_corpus = tfidf_vectorizer.transform(corpus_seg).toarray()
    tfidf_query = tfidf_vectorizer.transform(query_seg).toarray()
    sim_tfidf = l2_normalize_rows(tfidf_query) @ l2_normalize_rows(tfidf_corpus).T

    corpus_ids = encode_tokens([extract_word_and_subword_tokens(t) for t in corpus_texts], vocab, max_len)
    query_ids = encode_tokens([extract_word_and_subword_tokens(t) for t in query_texts], vocab, max_len)
    nn_model.eval()
    with torch.no_grad():
        dense_corpus = nn_model.encode(corpus_ids).numpy()
        dense_query = nn_model.encode(query_ids).numpy()
    sim_dense = dense_query @ dense_corpus.T
    sim_hybrid = alpha_hybrid * sim_dense + (1.0 - alpha_hybrid) * sim_tfidf

    hybrid_key = f"Hybrid ({alpha_hybrid:.2f} Dense + {1.0 - alpha_hybrid:.2f} TF-IDF)"
    metrics: dict[str, dict[str, float]] = {}
    for name, sim_mat in (
        ("TF-IDF Cosine", sim_tfidf),
        ("Dense Embedding", sim_dense),
        (hybrid_key, sim_hybrid),
    ):
        p1_list, p3_list, mrr5_list = [], [], []
        for qi in range(len(query_texts)):
            ranked = np.argsort(-sim_mat[qi])[:5]
            rel = (corpus_labels[ranked] == query_labels[qi]).astype(np.float64)
            p1_list.append(float(rel[0]))
            p3_list.append(float(np.mean(rel[:3])))
            hits = np.where(rel > 0.5)[0]
            mrr5_list.append(1.0 / (int(hits[0]) + 1) if len(hits) > 0 else 0.0)
        metrics[name] = {
            "P@1": float(np.mean(p1_list)),
            "P@3": float(np.mean(p3_list)),
            "MRR@5": float(np.mean(mrr5_list)),
        }
    return metrics


def run_error_analysis(
    x_te: list[str],
    y_te: np.ndarray,
    tfidf_pred: np.ndarray,
    tfidf_probs: np.ndarray,
    nn_pred: np.ndarray,
    nn_probs: np.ndarray,
    class_names: list[str],
) -> None:
    """In các mẫu bị phân loại sai trên tập Test để chẩn đoán nguyên nhân."""
    print("\n--- Phân tích lỗi trên tập Test (40 câu) ---")
    for model_name, preds, probs in (
        ("TF-IDF + LogReg", tfidf_pred, tfidf_probs),
        ("Neural Embedding", nn_pred, nn_probs),
    ):
        wrong_idx = np.where(preds != y_te)[0]
        print(f"[{model_name}] Số lỗi: {len(wrong_idx)}/{len(y_te)}")
        for idx in wrong_idx:
            true_c = class_names[int(y_te[idx])]
            pred_c = class_names[int(preds[idx])]
            conf = float(probs[idx, int(preds[idx])])
            print(f"  - Đúng: {true_c} | Đoán: {pred_c} (conf={conf:.3f}) | Câu: \"{x_te[idx]}\"")


# === SNIPPET: inference_pipeline | Hàm suy luận đầu cuối cho truy vấn tiếng Việt tùy biến ===
class VietnameseNLPAssistant:
    """Hệ thống đầu cuối: chuẩn hóa -> tách từ -> phân loại chủ đề -> tìm kiếm ngữ nghĩa."""

    def __init__(
        self,
        corpus_texts: list[str],
        corpus_labels: np.ndarray,
        class_names: list[str],
        tfidf_pipe: Pipeline,
        nn_model: NeuralTextEncoderClassifier,
        vocab: dict[str, int],
        max_len: int,
        alpha_hybrid: float = 0.65,
    ) -> None:
        self.corpus_texts = corpus_texts
        self.corpus_labels = corpus_labels
        self.class_names = class_names
        self.tfidf_pipe = tfidf_pipe
        self.tfidf_vec: TfidfVectorizer = tfidf_pipe.named_steps["tfidf"]
        self.nn_model = nn_model
        self.vocab = vocab
        self.max_len = max_len
        self.alpha_hybrid = alpha_hybrid

        corpus_seg = [segmented_text(t) for t in corpus_texts]
        self.corpus_tfidf = l2_normalize_rows(self.tfidf_vec.transform(corpus_seg).toarray())
        corpus_ids = encode_tokens([extract_word_and_subword_tokens(t) for t in corpus_texts], vocab, max_len)
        self.nn_model.eval()
        with torch.no_grad():
            self.corpus_dense = self.nn_model.encode(corpus_ids).numpy()

    def query(self, raw_text: str, top_k: int = 3) -> dict[str, object]:
        if not raw_text or not raw_text.strip():
            raise ValueError("Truy vấn đầu vào không được để trống.")
        word_tokens = segment_vietnamese(raw_text)
        sub_tokens = extract_word_and_subword_tokens(raw_text)
        seg = " ".join(word_tokens)

        probs_tfidf = self.tfidf_pipe.predict_proba([seg])[0]
        q_ids = encode_tokens([sub_tokens], self.vocab, self.max_len)
        with torch.no_grad():
            q_logits, q_dense = self.nn_model(q_ids)
            probs_nn = F.softmax(q_logits, dim=1).numpy()[0]
            q_dense_np = q_dense.numpy()[0]

        pred_tfidf_idx = int(np.argmax(probs_tfidf))
        pred_nn_idx = int(np.argmax(probs_nn))

        q_tfidf_vec = l2_normalize_rows(self.tfidf_vec.transform([seg]).toarray())[0]
        sim_tfidf = self.corpus_tfidf @ q_tfidf_vec
        sim_dense = self.corpus_dense @ q_dense_np
        sim_hybrid = self.alpha_hybrid * sim_dense + (1.0 - self.alpha_hybrid) * sim_tfidf

        top_indices = np.argsort(-sim_hybrid)[:top_k]
        hits = [
            {
                "rank": rank + 1,
                "topic": self.class_names[int(self.corpus_labels[idx])],
                "hybrid_score": float(sim_hybrid[idx]),
                "dense_score": float(sim_dense[idx]),
                "tfidf_score": float(sim_tfidf[idx]),
                "text": self.corpus_texts[idx],
            }
            for rank, idx in enumerate(top_indices)
        ]

        return {
            "raw_text": raw_text,
            "tokens": word_tokens,
            "tfidf_pred": self.class_names[pred_tfidf_idx],
            "tfidf_conf": float(probs_tfidf[pred_tfidf_idx]),
            "nn_pred": self.class_names[pred_nn_idx],
            "nn_conf": float(probs_nn[pred_nn_idx]),
            "hits": hits,
        }


def main() -> None:
    t_start = time.perf_counter()

    # 1. Kiểm chứng chuẩn hóa NFC vs NFD và tách từ ghép (bao gồm cụm 5 âm tiết)
    nfc_sample = "Học máy và xử lý ngôn ngữ tự nhiên cho sinh viên"
    nfd_sample = unicodedata.normalize("NFD", nfc_sample)
    print(f"NFC len={len(nfc_sample)} | NFD len={len(nfd_sample)} | ==? {nfc_sample == nfd_sample}")
    print("Tokens sau NFC + Longest Matching:", segment_vietnamese(nfd_sample))

    # 2. Tải tập dữ liệu và chia Train/Val/Test
    texts, labels, class_names = build_vietnamese_topic_dataset()
    x_tr, x_va, x_te, y_tr, y_va, y_te = split_dataset(texts, labels)
    print(f"\nDataset: tổng={len(texts)} | Train={len(x_tr)} | Val={len(x_va)} | Test={len(x_te)}")

    # 3. Huấn luyện & so sánh 2 mô hình phân loại
    res = train_and_compare_classifiers(x_tr, x_va, x_te, y_tr, y_va, y_te, class_names)
    print("\n--- Kết quả phân loại trên Test (40 câu) ---")
    print(
        f"TF-IDF + LogReg (C={res.best_c}): Val F1={res.tfidf_val_f1:.4f} | "
        f"Test Acc={res.tfidf_te_acc:.4f} | Test Macro-F1={res.tfidf_te_f1:.4f} | "
        f"Latency={res.tfidf_latency_ms:.2f}ms"
    )
    print("Confusion Matrix (TF-IDF + LogReg):\n", res.tfidf_cm)
    print(
        f"Neural Subword Emb (best_ep={res.nn_best_epoch}): Val F1={res.nn_val_f1:.4f} | "
        f"Test Acc={res.nn_te_acc:.4f} | Test Macro-F1={res.nn_te_f1:.4f} | "
        f"Latency={res.nn_latency_ms:.2f}ms | Vocab={len(res.vocab)}"
    )
    print("Confusion Matrix (Neural Subword Emb):\n", res.nn_cm)

    # 4. Chọn alpha Hybrid trên Validation (Val truy vấn vào Train) rồi đánh giá tìm kiếm trên Test
    tfidf_vec = res.tfidf_pipe.named_steps["tfidf"]
    alpha_candidates = (0.45, 0.65, 0.85)
    best_alpha = 0.65
    best_val_score = (-1.0, -1.0)
    for alpha in alpha_candidates:
        val_m = evaluate_retrieval(
            x_tr, y_tr, x_va, y_va, tfidf_vec, res.nn_model, res.vocab, res.max_len, alpha_hybrid=alpha
        )
        hk = f"Hybrid ({alpha:.2f} Dense + {1.0 - alpha:.2f} TF-IDF)"
        score_pair = (val_m[hk]["MRR@5"], val_m[hk]["P@3"])
        if score_pair > best_val_score:
            best_val_score = score_pair
            best_alpha = alpha

    kb_texts = x_tr + x_va
    kb_labels = np.concatenate([y_tr, y_va])
    ret_metrics = evaluate_retrieval(
        corpus_texts=kb_texts,
        corpus_labels=kb_labels,
        query_texts=x_te,
        query_labels=y_te,
        tfidf_vectorizer=tfidf_vec,
        nn_model=res.nn_model,
        vocab=res.vocab,
        max_len=res.max_len,
        alpha_hybrid=best_alpha,
    )
    print(f"\n--- Đánh giá tìm kiếm ngữ nghĩa trên 40 truy vấn Test (Val chọn alpha={best_alpha:.2f}) ---")
    for method_name, m in ret_metrics.items():
        print(f"{method_name:35s} | P@1={m['P@1']:.4f} | P@3={m['P@3']:.4f} | MRR@5={m['MRR@5']:.4f}")

    # 5. Phân tích lỗi
    run_error_analysis(
        x_te,
        y_te,
        res.tfidf_te_pred,
        res.tfidf_te_probs,
        res.nn_te_pred,
        res.nn_te_probs,
        class_names,
    )

    # 6. Demo suy luận trên truy vấn tiếng Việt tùy biến (gồm cả NFD và truy vấn diễn đạt lại)
    assistant = VietnameseNLPAssistant(
        corpus_texts=kb_texts,
        corpus_labels=kb_labels,
        class_names=class_names,
        tfidf_pipe=res.tfidf_pipe,
        nn_model=res.nn_model,
        vocab=res.vocab,
        max_len=res.max_len,
        alpha_hybrid=best_alpha,
    )
    custom_queries = [
        unicodedata.normalize("NFD", "Lãi suất vay ngân hàng mua nhà hiện nay"),
        "Bác sĩ kiểm tra tim và mạch máu cho người già",
        "Học máy phân tích ngữ nghĩa văn bản tiếng Việt",
        "Sinh viên tìm học bổng và chuẩn bị bảo vệ đồ án cuối khóa",
    ]
    print("\n--- Suy luận trên truy vấn tiếng Việt tùy biến ---")
    for q in custom_queries:
        out = assistant.query(q, top_k=2)
        print(f"\nQuery: \"{out['raw_text']}\"")
        print(f"  Tokens   : {out['tokens']}")
        print(f"  TF-IDF   : {out['tfidf_pred']} (conf={out['tfidf_conf']:.3f})")
        print(f"  Neural   : {out['nn_pred']} (conf={out['nn_conf']:.3f})")
        for hit in out["hits"]:
            print(
                f"  Top-{hit['rank']} [{hit['topic']}] "
                f"(hybrid={hit['hybrid_score']:.3f}, dense={hit['dense_score']:.3f}, tfidf={hit['tfidf_score']:.3f}): "
                f"\"{hit['text']}\""
            )

    print(f"\nTổng thời gian chạy sau import: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
