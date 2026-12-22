---
id: llm-04
title: Embedding
format: lecture
---

Bạn tìm trong tài liệu của trường câu "học phí kỳ hè đóng khi nào", nhưng tài liệu viết "thời hạn nộp tiền học học kỳ phụ". Tìm theo từ khóa thì không thấy, vì hai câu gần như không chung chữ nào. Làm sao máy biết hai câu này nói cùng một chuyện? Câu trả lời là **embedding**: biến chữ thành một dãy số sao cho những thứ có nghĩa gần nhau thì dãy số cũng gần nhau.

## Từ chữ thành điểm trong không gian

Một embedding là một vector, tức một dãy số, ví dụ 768 hay 1.536 số. Bạn có thể hình dung mỗi vector là một điểm trong một không gian rất nhiều chiều. Mô hình được huấn luyện sao cho:

- "mèo" và "chó" nằm gần nhau, vì chúng xuất hiện trong những ngữ cảnh giống nhau.
- "mèo" và "xe buýt" nằm xa nhau.
- Hai câu cùng ý nằm gần nhau dù dùng chữ khác nhau.

Không ai đặt tay các con số đó. Chúng được học từ dữ liệu, dựa trên một ý rất cũ trong ngôn ngữ học: nghĩa của một từ thể hiện qua những từ hay đứng cạnh nó.

## Đo độ gần bằng góc

Cách đo hay dùng nhất là **độ tương đồng cosine**: nhìn góc giữa hai vector, không quan tâm độ dài.

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

Cùng hướng thì bằng 1, vuông góc thì bằng 0, ngược hướng thì bằng $-1$.

Tính tay với hai chiều: $\mathbf{a} = (3, 4)$ và $\mathbf{b} = (4, 3)$. Tích vô hướng là $3 \cdot 4 + 4 \cdot 3 = 24$. Độ dài mỗi vector là $\sqrt{9 + 16} = 5$. Vậy cosine bằng $24/25 = 0{,}96$: rất gần nhau. Với $\mathbf{c} = (-4, 3)$, tích vô hướng với $\mathbf{a}$ là $-12 + 12 = 0$, cosine bằng 0: không liên quan.

```figure
/images/fig/llm/cosine-arrows.png | Bốn mũi tên a, b, c và 2a vẽ từ gốc tọa độ
caption: a và b lệch nhau một góc nhỏ, cosine 0,96. c vuông góc với a, cosine 0. 2a dài gấp đôi a nhưng cùng hướng, cosine bằng 1.
```

Mũi tên nét đứt cho thấy cosine bỏ qua độ dài. Đo khoảng cách thẳng giữa hai đầu mũi tên thì a cách 2a tới 5 đơn vị, còn a cách b chỉ $\sqrt{2} \approx 1{,}41$. Đo bằng góc thì 2a trùng hướng a, gần hơn b.

## Thử trên mặt phẳng

Mô phỏng dưới đây đặt 12 từ trên mặt phẳng hai chiều, thành ba cụm: con vật, phương tiện, món ăn. Chọn một câu hỏi và xem từ nào gần nó nhất:

```sim
vector-sim
```

Với câu "con mèo nhà tôi", bốn từ gần nhất đều là con vật: mèo 1,00, thú cưng 0,98, chó 0,92, con vật 0,77. Xa nhất là "phương tiện" với $-0{,}82$. Thú vị hơn là câu "thức ăn cho mèo": gần nhất là "món ăn" với 0,77, thứ hai là "mèo" với 0,59. Câu này mang nghĩa của cả hai cụm, nên nằm lưng chừng giữa chúng.

Trên mặt phẳng, cosine chỉ là cos của góc lệch giữa hai mũi tên. Mô phỏng đặt "thức ăn cho mèo" ở góc 318 độ và "món ăn" ở 278 độ, lệch 40 độ, nên cosine là $\cos 40^\circ \approx 0{,}77$. "mèo" ở 12 độ, tức 372 độ, lệch 54 độ, cho $\cos 54^\circ \approx 0{,}59$.

Đây là mô phỏng hai chiều với các điểm đặt tay cho dễ nhìn. Embedding thật có hàng trăm tới hàng nghìn chiều và do mô hình học ra, nhưng phép đo cosine thì y hệt.

## Gặp embedding ở đâu

- **Tìm kiếm theo nghĩa.** Biến mọi đoạn tài liệu thành vector, biến câu hỏi thành vector, lấy những đoạn gần nhất. Đây là nền của RAG, xem [Embedding và tìm kiếm vector](/#/lesson/app-07).
- **Gợi ý và gom nhóm.** Bài báo tương tự, câu hỏi trùng lặp, gom phản hồi của sinh viên theo chủ đề.
- **Bên trong LLM.** Bước đầu tiên của một LLM là biến mỗi token thành một vector embedding. Các lớp phía sau, như attention trong bài [Attention và Transformer](/#/lesson/llm-05), làm việc trên các vector đó.

> [!deep] Đào sâu: phép cộng trừ nghĩa
> Mikolov và cộng sự (2013) cho thấy embedding từ học được có cấu trúc đáng ngạc nhiên: lấy vector của "King", trừ vector của "Man", cộng vector của "Woman", được một vector nằm gần nhất với vector của "Queen". Hướng từ "man" tới "woman" gần giống hướng từ "king" tới "queen". Ví dụ này nổi tiếng nhưng đừng suy rộng: không phải quan hệ nào cũng thành một hướng gọn gàng như vậy, và embedding cũng học luôn cả những định kiến có trong dữ liệu.

> [!warn] Cần lưu ý
> Gần về nghĩa không có nghĩa là đúng. "Hạn nộp học phí kỳ 1" và "hạn nộp học phí kỳ 2" có embedding rất gần nhau, nhưng câu trả lời khác hẳn. Tìm theo embedding thường được kết hợp với tìm theo từ khóa và bộ lọc theo trường dữ liệu.

## Tự kiểm tra

**1.** Tính cosine giữa $(1, 0)$ và $(1, 1)$.

> [!solution] Lời giải
> Tích vô hướng là 1. Độ dài là 1 và $\sqrt{2}$. Cosine bằng $1/\sqrt{2} \approx 0{,}71$, ứng với góc 45 độ.

**2.** Vì sao tìm kiếm bằng embedding tìm được "thời hạn nộp tiền học học kỳ phụ" khi bạn gõ "học phí kỳ hè đóng khi nào", còn tìm theo từ khóa thì không?

> [!solution] Lời giải
> Tìm theo từ khóa cần các chữ trùng nhau, mà hai câu gần như không chung chữ. Embedding được học để đặt những câu cùng nghĩa gần nhau. Nếu mô hình embedding đã học đủ tốt tiếng Việt, vector của hai câu có cosine cao dù chữ khác nhau. Muốn chắc thì đo trên chính mô hình mình dùng.

**3.** Hai vector đều dài 1 có cosine 0,5. Khoảng cách thẳng giữa hai đầu mũi tên là bao nhiêu? Vì sao với vector dài 1, xếp hạng theo cosine và theo khoảng cách cho cùng thứ tự?

> [!solution] Lời giải
> Với hai vector dài 1, bình phương khoảng cách là $\lVert \mathbf{a} - \mathbf{b} \rVert^2 = 1 - 2\cos + 1 = 2 - 2\cos$. Với cosine 0,5 được $2 - 1 = 1$, khoảng cách bằng 1, ứng với góc 60 độ. Cosine càng lớn thì khoảng cách càng nhỏ, nên hai cách xếp cho cùng thứ tự. Kiểm tra với a và b ở trên chia cho 5: bình phương khoảng cách là $2/25 = 0{,}08$, đúng bằng $2 - 2 \cdot 0{,}96$.

> [!sources]
> - Mikolov và cộng sự, [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), 2013.
> - Jurafsky và Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chương về embedding.
> - [Sentence Transformers](https://www.sbert.net/), tài liệu thư viện.
