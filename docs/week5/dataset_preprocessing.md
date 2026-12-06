## 3. Dataset & Preprocessing

### 3.1 Bộ dữ liệu UIT-ViIC
- Gồm 3.850 ảnh thể thao lấy từ MS-COCO (tennis, bóng chày, bóng đá, ...), mỗi ảnh có khoảng 5 câu mô tả tiếng Việt.
- Chia train/val/test: 2.692 / 924 / 231 ảnh; 13.478 / 4.620 / 1.155 câu.
  
|Tập | Số ảnh | Số caption | Caption/ảnh (TB, min–max) | Độ dài câu (TB, min–max) | Tỷ lệ <unk> |
|---|---:|---:|---|---|---:|
| train | 2692 | 13478 | 5.01 (4–10) | 11.05 (5–32) | 0.64% |
| val | 924 | 4620 | 5 (5–5) | 11.08 (6–23) | 0.98% |
| test | 231 | 1155 | 5 (5–5) | 11.25 (6–21) | 1.43% |

Kích thước từ điển (xây từ train, kể cả 4 token đặc biệt): **678**

Độ dài câu tính theo số token sau khi tách từ bằng underthesea.


### 3.2 Làm sạch dữ liệu
- **Nguồn dữ liệu.** Bộ UIT-ViIC gốc gồm 3 file chú thích `uitviic_captions_{train,val,test}2017.json`
theo định dạng COCO (danh sách `images` và `annotations`). Bộ chú thích này chỉ chứa câu mô tả,
không kèm ảnh, nên ảnh được lấy từ MS-COCO theo `image_id`.

**Ghép ảnh với MS-COCO** (`datasets/prepare_uitviic.py`):
- Trong tổng số 3.850 ảnh, có 1.150 ảnh lấy từ thư mục COCO val2014 sẵn có trên máy.
  2.700 ảnh còn lại được tải về qua trường `coco_url`, dung lượng khoảng 432 MB.
- Ảnh được đặt tên thống nhất theo `image_id` gồm 12 chữ số (ví dụ `000000205086.jpg`).
  Chú thích được chuyển sang dạng JSON phẳng `{"image", "caption"}`, mỗi tập một file
  `captions_{train,val,test}.json`.
- Caption nào có ảnh tải lỗi hoặc không tồn tại trên đĩa sẽ bị tự động loại bỏ.
  Kết quả cuối cùng không có ảnh nào bị thiếu.

**Làm sạch câu mô tả:**
- Xoá khoảng trắng thừa ở đầu và cuối mỗi câu.
- Loại các câu có ít hơn 3 từ. Toàn bộ tập train có đúng 3 câu hỏng loại này
  (`` ` ``, `]`, `Ng`), là lỗi do người gán nhãn nhập dở. Mỗi câu này là caption duy nhất
  của ảnh tương ứng, nên 3 ảnh đó cũng bị loại theo.
- Tập val và tập test không có câu nào bị loại.

| Tập | Ảnh (gốc → sau làm sạch) | Câu (gốc → sau làm sạch) |
|---|---|---|
| train | 2.695 → 2.692 | 13.481 → 13.478 |
| val | 924 → 924 | 4.620 → 4.620 |
| test | 231 → 231 | 1.155 → 1.155 |

**Chia tập & kiểm tra rò rỉ** (`datasets/verify_data.py --strict`):
- Giữ nguyên cách chia train/val/test của tác giả UIT-ViIC để kết quả so sánh được với các công trình khác.
- Kiểm tra giao nhau theo ảnh: train ∩ val = 0, train ∩ test = 0, val ∩ test = 0.
  Không có ảnh nào xuất hiện ở hai tập, tức 0% rò rỉ dữ liệu.
- Kiểm tra thêm: toàn bộ ảnh đều tồn tại trên đĩa, và từ điển `vocab.pkl` đồng nhất
  giữa các bản lưu.

**Hạn chế còn lại của nhãn** (phát hiện khi phân tích lỗi ở mục 3.5):
- Có lỗi chính tả trong câu gốc, ví dụ "san" thay vì "sân", "dang" thay vì "đang".
  Nhóm chưa sửa các lỗi này để giữ nguyên tập test chuẩn.
- Số câu mỗi ảnh ở tập train không đều, từ 4 đến 10 câu (val và test luôn là 5 câu).

### 3.3 Tiền xử lý văn bản
- Chuyển chữ thường, tách từ bằng underthesea `word_tokenize` (từ ghép nối bằng "_").
- Từ điển xây từ tập train, ngưỡng tần suất ≥ 3, kèm 4 token đặc biệt <pad>, <sos>, <eos>, <unk> → 678 token.
- Tỷ lệ <unk>: train 0,64% · val 0,98% · test 1,43%.

### 3.4 Tiền xử lý ảnh
- Huấn luyện/đánh giá: Resize 224×224, chuẩn hóa theo mean/std ImageNet; (tùy chọn) augmentation RandomResizedCrop(0.8–1.0), lật ngang, ColorJitter.
- Web Demo: `load_user_image` xoay ảnh theo EXIF, ghép nền trắng cho ảnh trong suốt, đưa mọi định dạng về RGB 8-bit, thu nhỏ ảnh > 1024 px.

### 3.5 Phân tích lỗi phía dữ liệu
- 163/1.155 câu test (14,1%) chứa ít nhất 1 từ <unk>, trên 84/231 ảnh.
- Khoảng 21% ảnh test là ảnh ghép 2 khung; các từ "giống", "kép" là <unk> nên mô hình không thể mô tả hiện tượng này.
- Tách từ không nhất quán: "bóng chày" bị gộp 116 lần / tách 171 lần; "cầm vợt" 22 / 116.
- Một số lỗi chính tả trong nhãn gốc: "san" → "sân", "dang" → "đang".

### 3.6 Bộ 14 ảnh kiểm thử đại diện cho Web Demo & Báo cáo (`datasets/select_demo_images.py`)
| # | Ảnh | Chủ đề | Câu tham chiếu (1/5) |
|---:|---|---|---|
| 1 | `000000256884.jpg` | Tennis | Người phụ nữ áo đỏ đang nhảy lên đánh trả bóng . |
| 2 | `000000276420.jpg` | Tennis | Hai hình ảnh giống nhau của người phụ nữ đang cầm vợt tennis đứng khuỵu chân trên sân . |
| 3 | `000000413324.jpg` | Tennis | Một người đàn ông đang vươn người để đánh quả bóng tennis . |
| 4 | `000000184371.jpg` | Bóng chày | Một cầu thủ bóng chày đang nhìn quả bóng chày . |
| 5 | `000000304473.jpg` | Bóng chày | Một vận động viên bóng chày nữ đang ném quả bóng chày. |
| 6 | `000000490268.jpg` | Bóng chày | Một số người đàn ông đang chơi bóng chày trên sân. |
| 7 | `000000059252.jpg` | Bóng đá | Những người đàn ông đang chơi bóng đá ở trên sân . |
| 8 | `000000205086.jpg` | Bóng đá | Một cậu bé đang chống đẩy trên quả banh. |
| 9 | `000000521865.jpg` | Bóng bầu dục | Một người đàn ông cởi trần tay cầm bóng bầu dục. |
| 10 | `000000085948.jpg` | Bóng rổ | Khán giả đang theo dõi buổi biểu diễn xiếc voi . |
| 11 | `000000032603.jpg` | Ảnh khó / nhiều vật thể / ghép khung | Bên trong cái thùng gỗ có các dụng cụ thể thao . |
| 12 | `000000123697.jpg` | Ảnh khó / nhiều vật thể / ghép khung | Một poster có nhiều hình ảnh của nhiều lĩnh vực |
| 13 | `000000319731.jpg` | Ảnh khó / nhiều vật thể / ghép khung | Hai hình ảnh người phụ nữ đang chơi tennis |
| 14 | `000000520457.jpg` | Ảnh khó / nhiều vật thể / ghép khung | Những đứa trẻ đang chơi với mô hình bóng chày. |
