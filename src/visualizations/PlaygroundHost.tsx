import React, { Suspense, lazy } from 'react';

const PlaygroundSwitch = lazy(() => import('./PlaygroundSwitch'));

const PLAYGROUND_GUIDES: Record<string, { title: string; observe: string }> = {
  'vector-dot-product': {
    title: 'Thí nghiệm tích vô hướng và góc giữa 2 vector',
    observe: 'Kéo tọa độ vector a, b và quan sát dấu của dot product khi góc vượt quá 90 độ.',
  },
  'matrix-transformation': {
    title: 'Biến đổi tuyến tính 2x2 và định thức',
    observe: 'Đổi các phần tử ma trận A để xem hình vuông đơn vị bị co giãn, xoay hoặc lật (det < 0).',
  },
  'probability-sampling': {
    title: 'Phân phối chuẩn và mẫu ngẫu nhiên',
    observe: 'Tăng cỡ mẫu N và đổi độ lệch chuẩn sigma để thấy biểu đồ tần suất hội tụ về đường cong chuông.',
  },
  'gradient-descent-1d2d': {
    title: 'Quá trình bước nhảy Gradient Descent 1D',
    observe: 'Tăng learning rate từ nhỏ đến lớn để thấy ranh giới giữa hội tụ mượt, dao động và phân kỳ.',
  },
  'linear-regression': {
    title: 'Khớp đường hồi quy OLS',
    observe: 'Kéo w và b, các đoạn đỏ là phần dư và MSE đổi theo. Bấm nghiệm OLS để thấy MSE nhỏ nhất có thể.',
  },
  'polynomial-overfitting': {
    title: 'Đánh đổi Bias và Variance theo bậc đa thức',
    observe: 'Tăng bậc đa thức từ 1 lên 7 để thấy lỗi train tiếp tục giảm nhưng lỗi validation tạo hình chữ U.',
  },
  'logistic-threshold': {
    title: 'Đường cong Sigmoid và ngưỡng phân loại',
    observe: 'Dịch chuyển ngưỡng xác suất hoặc độ dốc w để quan sát sự đánh đổi giữa True Positive và False Positive.',
  },
  'knn-boundary': {
    title: 'Ranh giới quyết định KNN theo số láng giềng K',
    observe: 'Đổi K từ 1 lên lớn hơn và đổi khoảng cách Euclidean/Manhattan để thấy ranh giới mượt dần.',
  },
  'decision-tree-split': {
    title: 'Tìm ngưỡng chia Gini và Entropy',
    observe: 'Kéo ngưỡng cắt trên trục đặc trưng để tìm vị trí làm giảm độ hỗn tạp Gini/Entropy nhiều nhất.',
  },
  'bagging-variance': {
    title: 'Bagging giảm phương sai nhờ lấy trung bình nhiều cây',
    observe: 'Tăng số cây B: phương sai giảm nhưng không xuống dưới rho nhân sigma bình phương. Chỉ giảm tương quan rho mới hạ được mức sàn đó.',
  },
  'svm-margin-kernel': {
    title: 'Lề cực đại SVM và Kernel RBF',
    observe: 'Đổi tham số C, gamma và chuyển Linear sang RBF để thấy các Support Vector quyết định biên lề.',
  },
  'confusion-matrix-metrics': {
    title: 'Ma trận nhầm lẫn khi dịch ngưỡng quyết định',
    observe: 'Tăng hoặc giảm ngưỡng phân loại để quan sát Precision tăng còn Recall giảm ngược chiều nhau.',
  },
  'roc-pr-explorer': {
    title: 'Đường cong ROC-AUC so với Precision-Recall',
    observe: 'Thay đổi tỷ lệ mất cân bằng nhãn dương để thấy PR-AUC nhạy hơn ROC-AUC khi lớp dương hiếm.',
  },
  'kmeans-stepper': {
    title: 'Cập nhật tâm cụm K-Means từng bước',
    observe: 'Bấm bước tiếp theo lặp lại hai pha gán cụm và cập nhật tâm để thấy tổng bình phương khoảng cách giảm đơn điệu.',
  },
  'dbscan-explorer': {
    title: 'Phân cụm theo mật độ DBSCAN',
    observe: 'Điều chỉnh bán kính eps và số điểm tối thiểu MinPts để phân biệt điểm lõi, điểm biên và nhiễu.',
  },
  'pca-projection': {
    title: 'Chiếu dữ liệu lên trục thành phần chính PC1',
    observe: 'Xoay phương chiếu và quan sát phương sai giữ lại đạt cực đại đúng khi vector trùng trục riêng PC1.',
  },
  'mlp-forward-pass': {
    title: 'Lan truyền xuôi qua mạng MLP 2 tầng',
    observe: 'Kéo x1, x2 và xem z, ReLU và sigmoid đổi theo. Khi z của một nơ-ron ẩn âm, ReLU đưa nó về 0.',
  },
  'activation-explorer': {
    title: 'So sánh hàm kích hoạt và đạo hàm',
    observe: 'Đổi giữa ReLU, LeakyReLU, GELU, Sigmoid, Tanh và để ý vùng đạo hàm tiệm cận 0.',
  },
  'backprop-stepper': {
    title: 'Tính gradient bằng Chain Rule và cập nhật trọng số',
    observe: 'Thực hiện từng bước lan truyền ngược để thấy dấu và độ lớn gradient điều chỉnh w, b giảm mất mát.',
  },
  'conv-pooling-explorer': {
    title: 'Tích chập Sobel 2D và Pooling 2x2',
    observe: 'Chuyển giữa MaxPool và AvgPool và thay đổi stride/padding để kiểm tra kích thước bản đồ đặc trưng đầu ra.',
  },
  'attention-heatmap': {
    title: 'Bản đồ trọng số Scaled Dot-Product Attention',
    observe: 'Thay đổi vector Query và Key để thấy trọng số Softmax tập trung vào vị trí tương đồng cao nhất.',
  },
  'image-filter-edge': {
    title: 'Lọc không gian làm mờ và phát hiện biên ảnh',
    observe: 'Chuyển giữa lọc làm mờ, làm nét và Sobel để thấy phản ứng khác nhau tại vùng biên cạnh.',
  },
  'bbox-iou-nms': {
    title: 'Intersection over Union (IoU) và ngưỡng NMS',
    observe: 'Dịch chuyển hộp dự đoán và kéo ngưỡng IoU để thấy hộp trùng bị loại bỏ như thế nào.',
  },
  'tfidf-explorer': {
    title: 'Trọng số TF-IDF trên kho văn bản ngắn',
    observe: 'Sửa nội dung tài liệu để thấy từ hiếm xuất hiện tập trung có IDF cao hơn từ xuất hiện ở mọi câu.',
  },
  'bpe-tokenizer-explorer': {
    title: 'Học quy tắc gộp cặp BPE từ tần suất từ',
    observe: 'Tăng số bước gộp để xem các ký tự rời ghép dần thành subword phổ biến.',
  },
};

interface PlaygroundHostProps {
  playgroundId: string;
}

export const PlaygroundHost: React.FC<PlaygroundHostProps> = ({ playgroundId }) => {
  const guide = PLAYGROUND_GUIDES[playgroundId];
  return (
    <section
      aria-label="Interactive Playground"
      className="my-8 min-w-0 overflow-x-auto rounded-xl border border-[var(--border-color)] bg-[var(--bg-surface)] p-4 sm:p-5"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="rounded bg-[var(--accent-soft)] px-2 py-0.5 text-xs font-semibold text-[var(--accent)]">
            {guide ? guide.title : 'Mô phỏng tương tác'}
          </span>
          <p className="text-xs text-[var(--text-secondary)] mt-1.5 m-0">
            {guide
              ? `Cần quan sát gì? ${guide.observe}`
              : 'Mô phỏng trực quan nhẹ trong trình duyệt nhằm minh họa nguyên lý thuật toán (không thay thế huấn luyện trên Python).'}
          </p>
        </div>
      </div>
      <Suspense
        fallback={
          <div className="py-8 text-center text-sm text-[var(--text-muted)]">
            Đang tải công cụ tương tác...
          </div>
        }
      >
        <PlaygroundSwitch playgroundId={playgroundId} />
      </Suspense>
    </section>
  );
};
