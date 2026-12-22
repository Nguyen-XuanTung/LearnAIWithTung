import type { ToolId } from './labMath';

/**
 * The tools of the image lab and the lessons each one belongs to. Kept apart from LabPage so lesson
 * pages can link to the right tool without loading the lab.
 */
export interface ToolInfo {
  id: ToolId;
  label: string;
  /** What the tool does, in one sentence. */
  what: string;
  /** What to change and what to look for. Questions, not promised results. */
  tryThis: string;
  /** How to read the numbers under the images. */
  read: string;
  /** Lessons in book order; the first is where the tool is taught. */
  lessons: string[];
  /** A colour picture shows what the tool does; a grey one does not. */
  wantsColour?: boolean;
}

export const TOOLS: ToolInfo[] = [
  {
    id: 'sample',
    label: 'Lấy mẫu',
    what: 'Giữ một mẫu trong mỗi ô vuông và lặp lại nó, như ảnh có ít điểm hơn.',
    tryThis: 'Tăng bước từ 2 lên 16 với ảnh Tường gạch hoặc Đồng hồ. Ở bước nào các đường mảnh bắt đầu thành răng cưa, và có chỗ nào hiện ra vân mà ảnh gốc không có?',
    read: 'RMSE đo sai khác trung bình mỗi điểm so với ảnh vào, trên thang 0 tới 255: càng lớn thì ảnh lấy mẫu càng khác ảnh gốc.',
    lessons: ['xla-18'],
  },
  {
    id: 'quantize',
    label: 'Lượng tử hóa',
    what: 'Làm tròn mức xám về 2^k mức bằng bộ lượng tử tuyến tính (2.5)-(2.6).',
    tryThis: 'Giảm dần số bit từ 8 với ảnh Người quay phim và nhìn vùng trời. Từ mấy bit thì bạn bắt đầu thấy các viền giả chia vùng trời thành từng bậc?',
    read: 'Số mức có trong ảnh ra là số mức xám ảnh thật sự dùng. Dung lượng tính theo k bit mỗi điểm, chưa nén.',
    lessons: ['xla-19'],
  },
  {
    id: 'negative',
    label: 'Âm tính',
    what: 'Đổi mỗi mức f thành 255 − f.',
    tryThis: 'Dùng ảnh Đồng xu hoặc Bóng con ngựa. Chi tiết ở vùng nào dễ nhìn hơn trên bản âm tính?',
    read: 'Mỗi mức đổi thành mức đối xứng qua giữa thang, nên sáng thành tối và ngược lại. Không mất thông tin: làm âm tính hai lần lại được ảnh cũ.',
    lessons: ['xla-22'],
  },
  {
    id: 'gamma',
    label: 'Gamma',
    what: 'Luật số mũ (3.13) với c chọn để 0 và 255 giữ nguyên.',
    tryThis: 'Thử γ = 0,4 rồi γ = 2,5 với ảnh Người quay phim. Vùng nào hiện thêm chi tiết trong mỗi trường hợp, vùng nào mất?',
    read: 'Hai dòng số cho biết mức 64 và 192 thành bao nhiêu. Với γ < 1 mọi mức ở giữa tăng lên, ảnh sáng ra; với γ > 1 chúng giảm xuống.',
    lessons: ['xla-22'],
  },
  {
    id: 'stretch',
    label: 'Tương phản',
    what: 'Kéo đoạn mức r1..r2 ra cả thang 0..255 theo (4.13).',
    tryThis: 'Kéo r1 và r2 lại gần nhau cho tới khi r2 chỉ hơn r1 một mức, rồi xem ảnh ra và lược đồ của nó. Khi đó phép kéo gần như thành phép gì?',
    read: 'Lược đồ ảnh ra trải rộng hơn, nhưng số mức có trong ảnh ra không tăng: phép kéo chỉ dời các mức sẵn có ra xa nhau.',
    lessons: ['xla-02'],
  },
  {
    id: 'histeq',
    label: 'Lược đồ xám',
    what: 'Cân bằng lược đồ xám, s = round(255 · T(r)).',
    tryThis: 'So hai lược đồ với ảnh Đồng xu, rồi với ảnh Phi hành gia. Lược đồ ảnh ra có phẳng hẳn không?',
    read: 'Số mức trong ảnh ra không nhiều hơn ảnh vào: cân bằng chỉ dời các mức sẵn có, mức nào đông điểm thì được dành khoảng rộng hơn.',
    lessons: ['xla-24', 'xla-03'],
  },
  {
    id: 'noise',
    label: 'Nhiễu và lọc',
    what: 'Thêm nhiễu Gaussian hoặc muối tiêu rồi lọc bằng trung bình, Gaussian hay trung vị.',
    tryThis: 'Với nhiễu muối tiêu, so RMSE sau khi lọc của trung bình 3 × 3 và trung vị 3 × 3. Đổi sang nhiễu Gaussian rồi so lại: bộ lọc nào thắng ở mỗi loại nhiễu?',
    read: 'RMSE ảnh nhiễu là lượng nhiễu đã thêm. RMSE sau khi lọc nhỏ hơn nghĩa là bộ lọc đưa ảnh về gần ảnh gốc hơn.',
    lessons: ['xla-26', 'xla-27', 'xla-30', 'xla-07'],
  },
  {
    id: 'kernel',
    label: 'Tích chập',
    what: 'Áp một cửa sổ lên cả ảnh, theo tương quan hoặc tích chập, biên lặp lại điểm gần nhất.',
    tryThis: 'Chọn cửa sổ Dịch 6 điểm và đổi qua lại giữa tương quan và tích chập: ảnh dịch về hướng nào? Rồi chọn Trung bình 3 × 3 và đổi lại.',
    read: 'Con số đếm các điểm mà hai phép cho kết quả khác nhau. Nó bằng 0 khi cửa sổ không đổi lúc xoay 180°, như cửa sổ trung bình.',
    lessons: ['xla-21', 'xla-04', 'xla-49'],
  },
  {
    id: 'threshold',
    label: 'Tách ngưỡng',
    what: 'Điểm sáng hơn ngưỡng thành trắng. Ngưỡng mặc định là ngưỡng có độ lệch nội nhóm nhỏ nhất.',
    tryThis: 'Bắt đầu từ ngưỡng tự động với ảnh Đồng xu, rồi kéo lên và xuống chừng 30 mức. Đồng xu nào vỡ ra hoặc dính vào nhau trước?',
    read: 'Ngưỡng tự động làm nhỏ nhất độ lệch nội nhóm, như bài Phân vùng ảnh. Tỉ lệ điểm trắng là phần ảnh được coi là vật.',
    lessons: ['xla-02', 'xla-12'],
  },
  {
    id: 'morph',
    label: 'Hình thái',
    what: 'Tách ngưỡng rồi xói mòn, mở rộng, opening hoặc closing ảnh nhị phân.',
    tryThis: 'Làm opening với cấu tử Vuông 3 rồi Thoi 5 trên ảnh Đồng xu. Chấm nhỏ nào biến mất, đồng xu nào bị gọt góc?',
    read: 'Số vùng trắng và số lỗ trước, sau cho biết phép vừa làm đã xóa, tách hay nối được gì.',
    lessons: ['xla-23', 'xla-05', 'xla-29'],
  },
  {
    id: 'edges',
    label: 'Cạnh',
    what: 'Độ lớn gradient của Roberts, Prewitt, Sobel, Laplace, hoặc bộ tách cạnh Canny.',
    tryThis: 'So Roberts với Sobel trên ảnh Người quay phim: cạnh nào dày hơn, vùng cỏ nào lấm tấm hơn? Với Canny, hạ ngưỡng cao xuống 60 rồi tăng lên 300.',
    read: 'Ảnh ra là độ lớn gradient: điểm càng sáng thì độ sáng ảnh vào đổi càng nhanh ở đó. Canny chỉ để lại điểm cạnh hoặc không.',
    lessons: ['xla-39', 'xla-40', 'xla-41', 'xla-11'],
  },
  {
    id: 'channels',
    label: 'Kênh màu',
    what: 'Tách một kênh của mô hình RGB, HSI hoặc YCbCr thành ảnh xám.',
    tryThis: 'Với ảnh Tách cà phê, xem kênh H rồi kênh I của HSI. Kênh nào giữ hình dáng của vật, kênh nào chỉ cho biết màu?',
    read: 'Mỗi kênh hiện thành một ảnh xám: điểm sáng là chỗ kênh đó có giá trị lớn.',
    lessons: ['xla-33', 'xla-35', 'xla-10', 'xla-36'],
    wantsColour: true,
  },
  {
    id: 'jpeg',
    label: 'JPEG',
    what: 'Nén từng khối 8 × 8 của ảnh xám bằng DCT và bảng lượng tử chuẩn nhân với một hệ số.',
    tryThis: 'Tăng hệ số nhân từ 1 lên 8 và theo dõi tỉ lệ hệ số bằng 0 và PSNR. Phóng to 4× rồi tìm các khối 8 × 8 trên ảnh ra.',
    read: 'Hệ số bằng 0 càng nhiều thì càng ít bit phải ghi. PSNR càng cao thì ảnh giải nén càng giống ảnh gốc.',
    lessons: ['xla-14', 'xla-47', 'xla-51'],
  },
];

export const isTool = (v: string | null): v is ToolId => TOOLS.some((t) => t.id === v);

/** Tools to open from a lesson page, in the order of TOOLS. */
export function toolsForLesson(lessonId: string): ToolInfo[] {
  return TOOLS.filter((t) => t.lessons.includes(lessonId));
}
