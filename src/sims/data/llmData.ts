/** Toy data for the LLM simulations. Small on purpose so every number can be checked by hand. */

const repeat = (s: string, n: number) => Array.from({ length: n }, () => s).join(' ');

/** Two training texts for the toy tokenizer: mostly Vietnamese, or mostly English. */
export const BPE_CORPORA = {
  vi: repeat(
    'mô hình ngôn ngữ học từ dữ liệu. mô hình ngôn ngữ lớn đoán token tiếp theo. học máy là một phần của trí tuệ nhân tạo. sinh viên học mô hình ngôn ngữ và học máy mỗi ngày. dữ liệu tốt giúp mô hình học tốt hơn. the model learns from data.',
    3,
  ),
  en: repeat(
    'the model learns from data. a large language model predicts the next token. machine learning is part of artificial intelligence. students learn language models and machine learning every day. good data helps the model learn better. mô hình học từ dữ liệu.',
    3,
  ),
};

export const TOKENIZER_SAMPLES = [
  'mô hình ngôn ngữ học từ dữ liệu',
  'the model learns from data',
  'sinh viên học máy học',
  'Tokenizer tách chữ thành token',
];

/** Training sentences of the toy next-word model. After "tôi học": ai 5, python 3, toán 2, tiếng 1, bơi 1. */
export const NGRAM_SENTENCES = [
  'hôm nay tôi học ai.',
  'hôm nay tôi học ai vì ai rất thú vị.',
  'hôm nay tôi học python.',
  'hôm nay tôi học python với bạn.',
  'hôm nay tôi học toán.',
  'hôm nay tôi đi học.',
  'hôm nay trời mưa.',
  'hôm nay trời nắng.',
  'tôi học ai mỗi ngày.',
  'tôi học ai cùng bạn.',
  'tôi học ai vì tôi thích máy học.',
  'tôi học python để làm ai.',
  'tôi học toán để hiểu ai.',
  'tôi học tiếng anh.',
  'tôi học bơi.',
  'mô hình ngôn ngữ đoán từ tiếp theo.',
  'mô hình ngôn ngữ học từ dữ liệu.',
  'mô hình ngôn ngữ lớn rất mạnh.',
  'mô hình học từ dữ liệu.',
  'ai rất thú vị.',
  'máy học là một phần của ai.',
  'bạn học ai chưa?',
];

export const NGRAM_PROMPTS = ['hôm nay tôi học', 'mô hình ngôn ngữ', 'hôm nay'];

/** Hand-placed 2-D "embeddings": three groups at different angles. Real embeddings have hundreds of dimensions. */
const polar = (deg: number, r: number): [number, number] => {
  const a = (deg * Math.PI) / 180;
  return [Math.round(r * Math.cos(a) * 1000) / 1000, Math.round(r * Math.sin(a) * 1000) / 1000];
};

export interface EmbeddingPoint {
  label: string;
  group: 'animal' | 'vehicle' | 'food';
  v: [number, number];
}

export const EMBEDDING_POINTS: EmbeddingPoint[] = [
  { label: 'mèo', group: 'animal', v: polar(12, 0.9) },
  { label: 'thú cưng', group: 'animal', v: polar(26, 0.55) },
  { label: 'chó', group: 'animal', v: polar(38, 0.85) },
  { label: 'con vật', group: 'animal', v: polar(55, 0.6) },
  { label: 'ô tô', group: 'vehicle', v: polar(120, 0.9) },
  { label: 'xe buýt', group: 'vehicle', v: polar(132, 0.7) },
  { label: 'xe máy', group: 'vehicle', v: polar(150, 0.9) },
  { label: 'phương tiện', group: 'vehicle', v: polar(160, 0.5) },
  { label: 'phở', group: 'food', v: polar(235, 0.9) },
  { label: 'pizza', group: 'food', v: polar(248, 0.65) },
  { label: 'bánh mì', group: 'food', v: polar(262, 0.85) },
  { label: 'món ăn', group: 'food', v: polar(278, 0.5) },
];

export const EMBEDDING_QUERIES: { label: string; v: [number, number] }[] = [
  { label: 'con mèo nhà tôi', v: polar(15, 0.6) },
  { label: 'ăn sáng gì đây', v: polar(250, 0.6) },
  { label: 'thức ăn cho mèo', v: polar(318, 0.5) },
  { label: 'đi học bằng gì', v: polar(140, 0.4) },
];

/** Hand-made query and key vectors (4 numbers each) for the attention demo. Dimensions: animal, food, action, "is a noun". */
export const ATTENTION_TOKENS = ['con', 'mèo', 'không', 'ăn', 'cá', 'vì', 'nó'];
export const ATTENTION_LAST = { no: 'no', uon: 'ươn' } as const;

export const ATTENTION_KEYS: Record<string, number[]> = {
  con: [0.3, 0, 0, 0.2],
  mèo: [2.0, 0.2, 0, 1.0],
  không: [0, 0, 0.5, 0],
  ăn: [0.2, 0.8, 1.5, 0],
  cá: [0.9, 1.6, 0, 1.0],
  vì: [0, 0, 0.3, 0],
  nó: [0.5, 0.5, 0, 0.2],
  no: [0.3, 0, 0.4, 0],
  ươn: [0, 0.6, 0, 0],
};

export const ATTENTION_QUERIES: Record<string, number[]> = {
  con: [0.1, 0, 0, 0],
  mèo: [0.3, 0, 0, 0.1],
  không: [0, 0, 0.5, 0],
  ăn: [1.0, 0.5, 0, 0.5],
  cá: [0, 0, 1.2, 0],
  vì: [0, 0, 0.5, 0.2],
  nó: [0.5, 0.5, 0, 2.0],
  no: [2.0, -0.5, 0.3, 0.5],
  ươn: [-0.3, 2.0, 0, 0.5],
};

/** A made-up student handbook ("Trường Đại học Mẫu" does not exist) for the RAG demo. */
export const RAG_DOCS: { title: string; text: string }[] = [
  {
    title: 'Thi lại',
    text: 'Sinh viên có điểm học phần dưới 4,0 phải đăng ký thi lại trong vòng hai tuần sau khi có điểm. Mỗi học phần được thi lại tối đa một lần.',
  },
  {
    title: 'Học bổng khuyến khích',
    text: 'Học bổng được xét mỗi học kỳ cho sinh viên có điểm trung bình từ 3,2 trở lên, không có học phần nào dưới 5,0 và điểm rèn luyện từ 80.',
  },
  {
    title: 'Đăng ký học phần',
    text: 'Cổng đào tạo mở đăng ký học phần từ ngày 5 đến ngày 15 của tháng cuối mỗi học kỳ. Sinh viên đăng ký tối thiểu 14 và tối đa 25 tín chỉ.',
  },
  {
    title: 'Nghỉ học',
    text: 'Sinh viên nghỉ quá 20% số buổi của một học phần sẽ không được dự thi học phần đó.',
  },
  {
    title: 'Thư viện',
    text: 'Thư viện mở cửa từ 7 giờ 30 đến 21 giờ từ thứ hai đến thứ sáu, thứ bảy mở đến 17 giờ, chủ nhật đóng cửa. Mỗi sinh viên mượn tối đa 5 cuốn.',
  },
  {
    title: 'Học phí',
    text: 'Học phí tính theo số tín chỉ đăng ký, hạn nộp là cuối tuần thứ tư của học kỳ. Nộp muộn sẽ bị khóa đăng ký học phần kỳ sau.',
  },
];

export const RAG_QUERIES = [
  'Điểm dưới bao nhiêu thì phải thi lại?',
  'Cần điểm trung bình bao nhiêu để được học bổng?',
  'Chủ nhật thư viện có mở cửa không?',
  'Rớt môn thì làm sao?',
  'Thủ đô của Pháp là gì?',
];

/** Very common words that carry no topic; ignored when matching keywords. */
export const RAG_STOPWORDS = new Set([
  'thì', 'là', 'có', 'không', 'của', 'và', 'các', 'cho', 'được', 'trong', 'những', 'một', 'mỗi', 'từ', 'đến',
  'bao', 'nhiêu', 'sao', 'làm', 'gì', 'nào', 'để', 'cần', 'sẽ', 'đó', 'khi', 'sau',
]);
