# BÀI LÀM TUẦN 7 – BUỔI 8: AI HOẠT ĐỘNG NHƯ THẾ NÀO?
### Từ hệ chuyên gia đến học máy và học sâu

| Thông tin | |
|---|---|
| **Họ và tên** | Lê Hải Phong |
| **Mã sinh viên** | 26022969 |
| **Lớp** | AI4 |
| **Học phần** | UET.AI2010 – Viện Trí tuệ nhân tạo, Trường ĐH Công nghệ |
| **Nội dung** | Slide 83 – Thảo luận và hoạt động |
| **GitHub** | https://github.com/top1uetfuture/Bai-tap-tuan-7 |

Bài làm gồm 3 phần theo yêu cầu của slide 83:

1. **Thảo luận:** trả lời hai câu hỏi.
2. **Hoạt động:** demo phân loại hoa Iris bằng scikit-learn, chạy k-NN và MLP, so sánh độ chính xác trên tập kiểm tra.
3. **Sản phẩm:** trả lời câu hỏi về sự khác biệt giữa các phương pháp.

---

## PHẦN 1. THẢO LUẬN

### Câu 1. Khi nào nên dùng hệ chuyên gia thay vì học máy?

Hệ chuyên gia phù hợp khi **tri thức đã có sẵn và diễn đạt được thành luật NẾU–THÌ**, trong khi **dữ liệu ít hoặc không có**. Cụ thể:

| Tình huống | Lý do hệ chuyên gia phù hợp hơn | Ví dụ |
|---|---|---|
| Luật rõ ràng, ổn định, phạm vi hẹp | Viết luật một lần, ít phải sửa; không cần huấn luyện | Tính thuế thu nhập, xét điều kiện tốt nghiệp, cấu hình máy tính |
| Ít hoặc không có dữ liệu gán nhãn | Học máy cần dữ liệu để học; hệ chuyên gia lấy tri thức trực tiếp từ chuyên gia | Bệnh hiếm gặp, thiết bị mới chưa có lịch sử lỗi |
| Bắt buộc phải giải thích được | Chỉ ra chính xác chuỗi luật dẫn tới kết luận | MYCIN giải thích vì sao nghi nhiễm khuẩn; từ chối cho vay phải nêu lý do |
| Hậu quả khi sai lớn, cần kiểm soát hành vi | Hệ chỉ làm đúng những gì luật cho phép, kiểm thử được từng luật | Quy trình an toàn, tuân thủ pháp lý |
| Quy định thay đổi theo văn bản | Chỉ cần sửa luật tương ứng, không phải thu thập dữ liệu và huấn luyện lại | Luật thuế năm mới đổi mức giảm trừ gia cảnh |

**Không nên dùng hệ chuyên gia** khi quy luật khó diễn đạt bằng lời (nhận dạng ảnh, tiếng nói, ngôn ngữ tự nhiên), khi số luật quá lớn gây mâu thuẫn và khó bảo trì, hoặc khi đã có nhiều dữ liệu mà quy luật thay đổi liên tục. Khi đó học máy phù hợp hơn.

Hai cách tiếp cận có thể **kết hợp**: cây quyết định trong demo (Phần 2) tự học ra luật NẾU–THÌ từ dữ liệu, đọc được như cơ sở tri thức của hệ chuyên gia; chuyên gia có thể kiểm tra, chỉnh sửa các luật này.

### Câu 2. Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?

**a) Cần nhiều dữ liệu vì:**

- **Số tham số rất lớn.** Mạng sâu có từ hàng triệu đến hàng tỷ trọng số. Ngay mạng MLP nhỏ (16, 8) trong demo Iris đã có **243 tham số** trong khi chỉ có **105 mẫu huấn luyện**. Tham số càng nhiều so với số mẫu thì mô hình càng dễ "học thuộc".
- **Dễ quá khớp khi ít dữ liệu.** Mất mát trên tập huấn luyện giảm nhưng trên dữ liệu mới thì không. Ví dụ `code/14_regularization.py`: mạng (100, 100) trên dữ liệu nhiễu đạt train 0.906 nhưng test chỉ 0.850.
- **Phải tự học đặc trưng từ dữ liệu thô.** Học máy truyền thống dùng đặc trưng do người chọn (4 số đo của hoa). Học sâu tự học đặc trưng qua nhiều tầng: cạnh → nét → bộ phận → đối tượng. Để các đặc trưng này khái quát được, mạng cần rất nhiều ví dụ đa dạng (góc chụp, ánh sáng, nền, kiểu chữ…).

**b) Cần năng lực tính toán lớn vì:**

- Mỗi bước huấn luyện gồm lan truyền tới và lan truyền ngược qua **toàn bộ các lớp**, tức là rất nhiều phép nhân ma trận. Khối lượng tính toán tỉ lệ với (số tham số) × (số mẫu) × (số epoch).
- Hạ gradient phải **lặp rất nhiều lần**: mạng XOR rất nhỏ trong `code/10_mlp_scratch.py` cũng cần 5000 epoch. Trên Iris, MLP huấn luyện mất khoảng **384 ms**, chậm hơn cây quyết định (~2 ms) gần **200 lần**.
- Phép nhân ma trận song song hóa được, nên **GPU/TPU** với hàng nghìn lõi rút ngắn thời gian huấn luyện từ hàng tháng xuống vài ngày (nội dung chuẩn bị cho buổi sau).

**Cái giá phải trả:** chi phí phần cứng, điện năng lớn và mô hình khó giải thích. Vì vậy với dữ liệu bảng nhỏ như Iris, học sâu là không cần thiết (xem Phần 2).

---

## PHẦN 2. HOẠT ĐỘNG: DEMO PHÂN LOẠI HOA IRIS

- **Mã nguồn:** [`hoat_dong/demo_iris.py`](hoat_dong/demo_iris.py)
- **Kết quả chạy thật:** [`hoat_dong/ket_qua.txt`](hoat_dong/ket_qua.txt)
- **Lệnh chạy** (từ thư mục gốc): `python hoat_dong/demo_iris.py`

**Thiết lập thí nghiệm:**

- Dữ liệu `data/iris.csv`: 150 mẫu, 4 đặc trưng (dài/rộng đài hoa, dài/rộng cánh hoa), 3 loài.
- Chia train/test 70/30 (`random_state=42`, `stratify=y`): **105 mẫu huấn luyện, 45 mẫu kiểm tra**.
- Chuẩn hóa `StandardScaler` đặt trong `Pipeline` để chỉ học tham số trên tập train (tránh rò rỉ dữ liệu).
- Ngoài k-NN và MLP theo yêu cầu, bổ sung **cây quyết định độ sâu 3** làm mốc so sánh và **kiểm tra chéo 5 phần** để kết quả ít phụ thuộc vào một lần chia.

### 2.1. Kết quả độ chính xác

| Mô hình | Train | **Test** | CV 5 phần | Thời gian huấn luyện | Tham số |
|---|---|---|---|---|---|
| k-NN, k=5, không chuẩn hóa | 0.971 | **0.978** | 0.973 ± 0.025 | ~1 ms | 0 (lưu 105 mẫu) |
| k-NN, k=5, có chuẩn hóa | 0.981 | **0.911** | 0.960 ± 0.025 | ~3 ms | 0 (lưu 105 mẫu) |
| MLP (16, 8), có chuẩn hóa | 0.990 | **0.956** | 0.967 ± 0.030 | ~384 ms | 243 trọng số |
| Cây quyết định, độ sâu 3 | 0.981 | **0.933** | 0.960 ± 0.025 | ~2 ms | 9 nút |

*Thời gian đo trên máy cá nhân, có thể khác khi chạy lại.*

### 2.2. Ma trận nhầm lẫn trên tập test (hàng = thực tế, cột = dự đoán)

**k-NN (k=5, không chuẩn hóa) – 44/45 đúng:**

|  | setosa | versicolor | virginica |
|---|---|---|---|
| setosa | 15 | 0 | 0 |
| versicolor | 0 | 15 | 0 |
| virginica | 0 | 1 | 14 |

**MLP (16, 8) – 43/45 đúng:**

|  | setosa | versicolor | virginica |
|---|---|---|---|
| setosa | 15 | 0 | 0 |
| versicolor | 0 | 15 | 0 |
| virginica | 0 | 2 | 13 |

Precision / Recall của MLP: setosa 1.000 / 1.000; versicolor 0.882 / 1.000; virginica 1.000 / 0.867.

### 2.3. Ảnh hưởng của k (k-NN có chuẩn hóa)

| k | 1 | 3 | 5 | 7 | 9 | 11 | 15 | 25 |
|---|---|---|---|---|---|---|---|---|
| Test | 0.933 | 0.911 | 0.911 | 0.933 | 0.956 | 0.956 | 0.933 | 0.889 |

### 2.4. Nhận xét

1. **Cả hai mô hình đều đạt độ chính xác cao (91–98%).** Trên tập test, k-NN (không chuẩn hóa, như slide) đúng 44/45, MLP đúng 43/45. Chênh lệch chỉ 1–2 mẫu nên với tập test 45 mẫu **không thể kết luận mô hình nào vượt trội**. Kiểm tra chéo 5 phần cho mọi mô hình khoảng 0.96–0.97, chênh nhau nhỏ hơn độ lệch chuẩn.
2. **Mọi lỗi đều là nhầm virginica thành versicolor.** Setosa luôn đúng 100% vì tách biệt hẳn (luật đầu tiên của cây: `rong_canh <= 0.70` → setosa). Hai loài còn lại chồng lấn ở vùng cánh hoa dài 4.8–5.1 cm. Mẫu `[4.9 2.5 4.5 1.7]` bị **tất cả** mô hình đoán sai vì nằm sâu trong vùng của versicolor.
3. **Chuẩn hóa không phải lúc nào cũng giúp k-NN.** Bốn đặc trưng của Iris cùng đơn vị cm; đặc trưng cánh hoa có biên độ lớn nhất và phân biệt loài tốt nhất. Khi không chuẩn hóa, khoảng cách Euclid tự nhiên ưu tiên cánh hoa. Chuẩn hóa làm đặc trưng đài hoa (kém phân biệt) có trọng số ngang bằng nên test giảm từ 0.978 xuống 0.911. Tuy vậy, khi các đặc trưng khác đơn vị (ví dụ thu nhập và tuổi) thì vẫn bắt buộc phải chuẩn hóa.
4. **Giá trị k ảnh hưởng rõ rệt.** k=1 khớp hoàn toàn tập train (1.000) nhưng test chỉ 0.933 (nhạy nhiễu); k=25 cho ranh giới quá mượt, test giảm còn 0.889; tốt nhất ở k=9–11 (0.956). Đúng như slide: *k nhỏ nhạy nhiễu, k lớn ranh giới quá mượt*.
5. **MLP tốn kém hơn nhưng không chính xác hơn.** MLP cần chuẩn hóa, cần chọn số lớp, số nơ-ron, số vòng lặp và huấn luyện chậm hơn hàng trăm lần, nhưng độ chính xác không cao hơn k-NN hay cây. Iris là dữ liệu bảng nhỏ, ít đặc trưng, gần như tách được bằng vài ngưỡng → **không cần học sâu**.

---

## PHẦN 3. SẢN PHẨM: SỰ KHÁC BIỆT GIỮA CÁC PHƯƠNG PHÁP

### 3.1. Hệ chuyên gia – Học máy – Học sâu

| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Chuyên gia viết thành luật NẾU–THÌ | Máy tự rút quy luật từ dữ liệu (đặc trưng do người chọn) | Máy tự học cả đặc trưng lẫn quy luật từ dữ liệu thô |
| Dữ liệu cần | Ít hoặc không cần | Vừa phải, thường là dữ liệu bảng | Rất nhiều; ảnh, tiếng nói, văn bản |
| Khả năng giải thích | Rất rõ: chỉ ra luật đã dùng | Tùy mô hình: cây, hồi quy rõ; k-NN trung bình | Khó giải thích |
| Cập nhật khi tri thức thay đổi | Sửa luật thủ công | Thu thập dữ liệu mới, huấn luyện lại | Huấn luyện lại, cần GPU |
| Phần cứng | CPU thông thường | CPU thông thường | GPU / TPU |
| Phù hợp với | Luật ổn định, phạm vi hẹp, cần giải thích | Dữ liệu bảng có nhãn, quy luật khó viết tay | Ảnh, tiếng nói, ngôn ngữ, khi có nhiều dữ liệu |
| Ví dụ trong bài | Chẩn đoán cúm bằng suy luận tiến (slide 10) | Cây quyết định, k-NN trên Iris | MLP nhận dạng chữ số, CNN |

**Quan hệ giữa ba khái niệm:** Học sâu ⊂ Học máy ⊂ Trí tuệ nhân tạo. Hệ chuyên gia cũng thuộc AI nhưng **không học**: tri thức do con người đưa vào. Điểm khác biệt cốt lõi là **ai tạo ra quy luật** – con người (hệ chuyên gia) hay máy tự học từ dữ liệu (học máy, học sâu).

### 3.2. So sánh k-NN và MLP (hai mô hình trong hoạt động)

| Tiêu chí | k-NN | MLP (mạng nơ-ron) |
|---|---|---|
| Cách học | Không huấn luyện, chỉ lưu dữ liệu (học lười) | Học trọng số bằng lan truyền ngược và hạ gradient |
| Cách dự đoán | Bỏ phiếu đa số của k láng giềng gần nhất | Lan truyền tới qua các lớp |
| Tốc độ huấn luyện | Gần như tức thì (~1 ms) | Chậm, lặp nhiều epoch (~384 ms) |
| Tốc độ dự đoán | Chậm khi dữ liệu lớn (so với mọi mẫu) | Nhanh (vài phép nhân ma trận) |
| Siêu tham số | k, độ đo khoảng cách, có chuẩn hóa hay không | Số lớp, số nơ-ron, tốc độ học, số epoch, điều chuẩn |
| Giải thích | Trung bình: "giống các mẫu này" | Khó: trọng số không mang nghĩa trực tiếp |
| Phù hợp | Dữ liệu nhỏ, ít chiều | Dữ liệu lớn, quan hệ phi tuyến phức tạp |
| Kết quả trên Iris (test) | 0.978 (không chuẩn hóa) / 0.911 (có chuẩn hóa) | 0.956 |

### 3.3. Kết luận

- **Không có phương pháp tốt nhất cho mọi bài toán.** Cần lựa chọn dựa trên tri thức sẵn có, lượng và loại dữ liệu, yêu cầu giải thích, chi phí cập nhật và hậu quả khi sai.
- **Không mặc định phương pháp phức tạp hơn là tốt hơn.** Trên Iris, k-NN và cây quyết định đơn giản cho kết quả ngang bằng hoặc tốt hơn MLP, nhanh hơn hàng trăm lần, và cây còn cho ra luật đọc được.
- **Luôn đánh giá trên dữ liệu chưa dùng để huấn luyện**, và nên dùng thêm kiểm tra chéo vì khi tập test nhỏ, chỉ vài mẫu cũng làm kết quả thay đổi đáng kể.

---

Sinh viên thực hiện: **Lê Hải Phong** – MSV: **26022969** – Lớp: **AI4**
