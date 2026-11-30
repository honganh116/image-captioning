# Phân tích lỗi từ vựng & tách từ — tập `test`

- Số câu tham chiếu: **1155**, số ảnh: **231**
- Số câu chứa `<unk>`: **163** (14.11%), trên **84** ảnh

## 1. Từ ngoài từ điển (`<unk>`) hay gặp

| Từ | Số lần |
|---|---:|
| giống | 26 |
| kép | 25 |
| thùng | 5 |
| sở_thú | 5 |
| hít | 3 |
| hãm | 3 |
| thủ_thế | 3 |
| kẹo_cao_su | 3 |
| vòng | 3 |
| poster | 2 |
| lĩnh_vực | 2 |
| thể_loại | 2 |
| kế | 2 |
| khung | 2 |
| điện_tử | 2 |
| 9 | 2 |
| va_chạm | 2 |
| trưng_bày | 2 |
| xiếc | 2 |
| đậu | 2 |

**Ảnh có nhiều câu chứa `<unk>` nhất:**

- `000000032603.jpg` — 5 câu, từ `<unk>`: cũ, mở, nắp, thùng, đựng
- `000000123697.jpg` — 5 câu, từ `<unk>`: lĩnh_vực, như, poster, thể_loại, trang_bìa, văn_học, xe_cộ, ô_vuông
- `000000370851.jpg` — 5 câu, từ `<unk>`: choi, sở_thú, vui, điều_khiển
- `000000276420.jpg` — 4 câu, từ `<unk>`: câm_vợt, giống, kép
- `000000328574.jpg` — 4 câu, từ `<unk>`: chướng_ngại, chướng_ngại_vật, phi, súng, thi_đua, vật
- `000000520457.jpg` — 4 câu, từ `<unk>`: bảng, giả, mô_hình, trò
- `000000019318.jpg` — 3 câu, từ `<unk>`: tránh, va_chạm
- `000000061358.jpg` — 3 câu, từ `<unk>`: khung, tâm_lưới
- `000000094893.jpg` — 3 câu, từ `<unk>`: bụng, hãm
- `000000205086.jpg` — 3 câu, từ `<unk>`: hít

## 2. Lỗi tách từ ghép của underthesea

**2a. Từ ghép bị `<unk>` dù từng âm tiết đều có trong từ điển:**

| Từ ghép | Số lần | Ví dụ |
|---|---:|---|
| áo_xám | 1 | `000000174574.jpg`: Người phụ nữ áo tím đang đứng ở trước người phụ nữ áo xám ở trên sân . |
| biên_ném | 1 | `000000375321.jpg`: Vận động viên tennis đang đứng ngoài biên ném bóng lên phát bóng . |
| bóng_dang | 1 | `000000165820.jpg`: Một cầu thủ bắt bóng dang nhảy lên ở trên sân . |
| san_thả | 1 | `000000476341.jpg`: cầu thủ bóng chày trẻ đứng trên san thả gậy xuống sân . |
| giơ_vợt | 1 | `000000073212.jpg`: Một người đàn ông đang giơ vợt để đánh quả bóng tennis . |
| nhựa_đường | 1 | `000000555956.jpg`: Một người lớn dạy một đứa trẻ chơi tennis trên sân nhựa đường. |
| chung_đội | 1 | `000000373177.jpg`: Hai vận động viên tennis đang thi đấu chung đội trên sân . |
| chày_nữ | 1 | `000000188029.jpg`: Khán giả đang theo dõi trận thi đấu bóng chày nữ ở trên sân . |
| áo_số | 1 | `000000287656.jpg`: Cầu thủ bóng chày áo số 24 đang cầm gậy thi đấu trên sân . |
| sân_bóng | 1 | `000000276062.jpg`: Hai đội bóng đang đứng trên sân bóng chờ đợi trong trận . |

**2b. Cùng cụm từ bị tách không nhất quán (lúc nối, lúc tách):**

| Cụm từ | Số lần nối `a_b` | Số lần tách `a b` | `a_b` có trong từ điển? |
|---|---:|---:|:---:|
| bóng_chày | 116 | 171 | có |
| đánh_bóng | 9 | 184 | có |
| cầm_vợt | 22 | 116 | có |
| bóng_tennis | 2 | 107 | có |
| vung_vợt | 32 | 28 | có |
| cầm_gậy | 6 | 41 | có |
| bắt_bóng | 2 | 44 | có |
| vung_gậy | 26 | 17 | có |
| tennis_nam | 4 | 24 | có |
| phát_bóng | 18 | 1 | có |
| sân_bóng | 1 | 7 | không |
| chày_nữ | 1 | 6 | không |
| áo_xám | 1 | 4 | không |
| giơ_vợt | 1 | 4 | không |
| áo_số | 1 | 3 | không |

## 3. Ảnh phức tạp / ghép nhiều khung

- `000000123697.jpg` — từ khóa: bìa, ghép, nhiều hình ảnh, nhiều ô, poster. Ví dụ: _Một poster có nhiều hình ảnh của nhiều lĩnh vực_
- `000000205367.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của đội tennis nữ đang thi đấu trên sân ._
- `000000209844.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của hai vận động viên tennis đang thi đấu trên sân ._
- `000000219335.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của thủ môn nữ đang bảo vệ cầu môn trong trận bóng đá ._
- `000000221625.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của người phụ nữ đang đánh tennis ._
- `000000222555.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người đàn ông áo đỏ đang chơi tennis trên sân ._
- `000000243153.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của hai người phụ nữ đang đánh tennis trên sân ._
- `000000276420.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của người phụ nữ đang cầm vợt tennis đứng khuỵu chân trên sân ._
- `000000281214.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người đàn ông đang chơi tennis trên sân ._
- `000000335660.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của hai người phụ nữ đang thi đấu tennis cùng đội ._
- `000000338018.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người đàn ông đang chơi tennis trên sân ._
- `000000347604.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của những người phụ nữ đang thi đấu tennis trên sân ._
- `000000349614.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của một nhóm người đan đá bóng trên sân ._
- `000000349919.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của người phụ nữ đang thi đấu tennis ._
- `000000354575.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người đàn ông áo đỏ đang chơi tennis trên sân ._
- `000000362898.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của thủ môn đang bảo về cầu môn ._
- `000000373177.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của hai vận động viên đang thi đấu ._
- `000000390213.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của người phụ nữ đang chơi tennis ._
- `000000471558.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người đàn ông đang chơi tennis trên sân ._
- `000000502916.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau của người phụ nữ đang đánh tennis ._
- `000000520434.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người phụ nữ đang thi đấu tennis trên sân ._
- `000000529964.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người phụ nữ đang cầm vợt chơi tennis ._
- `000000534440.jpg` — từ khóa: giống nhau, hai hình ảnh, kép. Ví dụ: _Hai hình ảnh giống nhau người phụ nữ đang chơi tennis trên sân ._
- `000000043163.jpg` — từ khóa: giống nhau, hai bức ảnh. Ví dụ: _Hai bức ảnh giống nhau của một vận động viên tennis ._
- `000000049120.jpg` — từ khóa: giống nhau, hai hình ảnh. Ví dụ: _Hai hình ảnh giống nhau của một người đàn ông đang chơi tennis ._
- `000000259186.jpg` — từ khóa: hai hình ảnh, kép. Ví dụ: _Hình ảnh kép của người đàn ông đang chơi tennis trên sân ._
- `000000288943.jpg` — từ khóa: giống nhau, hai hình ảnh. Ví dụ: _Hai hình ảnh giống nhau của người đàn ông áo tím đang chơi tennis trên sân ._
- `000000319731.jpg` — từ khóa: hai hình ảnh, kép. Ví dụ: _Hai hình ảnh người phụ nữ đang chơi tennis_
- `000000014864.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của vận động viên tennis nữ đang dùng vợt để đỡ bóng ._
- `000000052208.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của những người phụ nữ đang chơi tennis ._
- `000000053101.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một người phụ nữ đang chuẩn bị đánh qủa bóng tennis ._
- `000000073999.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của cùng một người đang chơi tennis ._
- `000000104075.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một nữ vận động viên tennis đang chuẩn bị đánh bóng ._
- `000000123038.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một trận thi đấu tennis đôi nam nữ ._
- `000000123731.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một người phụ nữ đang nhảy lên để đánh quả bóng tennis ._
- `000000129510.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một cặp nam vận động viên tennis đang thi đấu ở trên sân ._
- `000000138265.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một người phụ nữ đang chơi tennis ._
- `000000157239.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một nữ vận động viên tennis đang vung vợt để đánh bóng ._
- `000000401885.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một người phụ nữ đang chơi tennis ở trên sân ._
- `000000416355.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của hai người phụ nữ đang chơi tennis ở trên sân ._
- `000000416535.jpg` — từ khóa: hai hình ảnh. Ví dụ: _Hai hình ảnh của một nữ vận động viên tennis đang thi đấu ở trên sân ._
- `000000417627.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một trận thi đấu tennis đôi nam đang diễn ra ở trên sân ._
- `000000432884.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một người phụ nữ đang chuẩn bị đánh quả bóng tennis ._
- `000000435161.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một trận thi đấu bóng đá nam ở trên sân ._
- `000000443393.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một người phụ nữ đang chuẩn bị đánh quả bóng tennis ._
- `000000458147.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của hai người đàn ông đang chơi tennis ở trên sân ._
- `000000463758.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một người đàn ông đang chơi tennis ở trên sân ._
- `000000520457.jpg` — từ khóa: mô hình. Ví dụ: _Những đứa trẻ đang chơi với mô hình bóng chày._
- `000000559553.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một trận thi đấu bóng đá nữ ở trên sân ._
- `000000564627.jpg` — từ khóa: hai bức ảnh. Ví dụ: _Hai bức ảnh của một nam vận động viên tennis đang vung vợt để đánh bóng ._

## 4. Đối chiếu với câu dự đoán của mô hình (eval_results.json)

### `000000205086.jpg` — từ `<unk>` trong tham chiếu: hít
- **Baseline (CNN+LSTM Attn):** đứa trẻ đang chơi bóng đá trên sân cỏ .
- **Baseline (Fine-tune):** hai đứa trẻ đang chơi bóng đá ở trên sân .
- **Transformer (Greedy):** những đứa trẻ đang chơi bóng đá ở trong công viên .
- **Transformer (Beam-3):** những đứa trẻ đang chơi bóng đá ở trong công viên .
- **Transformer (Beam-5):** những đứa trẻ đang chơi bóng đá ở trong công viên .

### `000000304473.jpg` — từ `<unk>` trong tham chiếu: —
- **Baseline (CNN+LSTM Attn):** một người đàn ông đang chuẩn bị ném quả bóng chày .
- **Baseline (Fine-tune):** một người đàn ông đang cầm quả bóng tennis và đứng ở trên sân .
- **Transformer (Greedy):** một người đàn ông đang chuẩn bị đánh quả bóng tennis .
- **Transformer (Beam-3):** một người đàn ông đang xoay người để đánh quả bóng tennis .
- **Transformer (Beam-5):** một người đàn ông đang xoay người để đánh quả bóng tennis .

### `000000123697.jpg` — từ `<unk>` trong tham chiếu: lĩnh_vực, như, poster, thể_loại, trang_bìa, văn_học, xe_cộ, ô_vuông
- **Baseline (CNN+LSTM Attn):** một con mèo đang ngồi trên ghế gỗ .
- **Baseline (Fine-tune):** một nhóm người đang chơi bóng rổ trên sân .
- **Transformer (Greedy):** một con chó đang ngồi trên bàn phím máy tính trong khi một người đang giữ quả bóng .
- **Transformer (Beam-3):** một con chó đang giữ quả bóng trong phòng .
- **Transformer (Beam-5):** một người đàn ông đang ngồi trong khi một quả bóng .

### `000000319731.jpg` — từ `<unk>` trong tham chiếu: kép
- **Baseline (CNN+LSTM Attn):** một nữ vận động viên tennis đang chuẩn bị đánh bóng .
- **Baseline (Fine-tune):** một người phụ nữ đang chuẩn bị đánh quả bóng tennis .
- **Transformer (Greedy):** một người phụ nữ đang chuẩn bị đánh quả bóng tennis .
- **Transformer (Beam-3):** vận động viên tennis nữ đang cầm vợt thi đấu trên sân .
- **Transformer (Beam-5):** vận động viên tennis nữ đang cầm vợt thi đấu trên sân .

### `000000490268.jpg` — từ `<unk>` trong tham chiếu: sâu, trườn
- **Baseline (CNN+LSTM Attn):** cầu thủ bóng chày đang cầm gậy bóng chày thi đấu trên sân .
- **Baseline (Fine-tune):** một người đàn ông đang giơ gậy lên cao ở trên sân .
- **Transformer (Greedy):** cầu thủ bóng chày đang đứng trên sân nhà vung gậy đánh trả bóng .
- **Transformer (Beam-3):** cầu thủ bóng chày đứng trên sân nhà vung gậy đánh trả bóng .
- **Transformer (Beam-5):** các cầu thủ bóng chày đang thi đấu ở trên sân .

### `000000520457.jpg` — từ `<unk>` trong tham chiếu: bảng, giả, mô_hình, trò
- **Baseline (CNN+LSTM Attn):** những người đàn ông đang chơi tennis ở trên sân .
- **Baseline (Fine-tune):** những đứa trẻ đang chơi tennis trên sân .
- **Transformer (Greedy):** những người đàn ông đang chơi tennis ở trên sân .
- **Transformer (Beam-3):** những người đàn ông đang chơi tennis ở trên sân .
- **Transformer (Beam-5):** những người đàn ông đang chơi tennis ở trên sân .

### `000000521865.jpg` — từ `<unk>` trong tham chiếu: —
- **Baseline (CNN+LSTM Attn):** một người đàn ông đang chuẩn bị đánh quả bóng chày .
- **Baseline (Fine-tune):** một cô bé đang giơ gậy lên cao ở trên sân .
- **Transformer (Greedy):** một người đàn ông đang chuẩn bị đánh quả bóng tennis .
- **Transformer (Beam-3):** một người đàn ông đang chuẩn bị ném quả bóng chày ở trong tay .
- **Transformer (Beam-5):** một người đàn ông đang chuẩn bị đánh quả bóng tennis .

### `000000256884.jpg` — từ `<unk>` trong tham chiếu: —
- **Baseline (CNN+LSTM Attn):** một người phụ nữ đang chuẩn bị đánh quả bóng tennis .
- **Baseline (Fine-tune):** người đàn ông đang cầm vợt tennis thi đấu trên sân .
- **Transformer (Greedy):** người phụ nữ đang cầm vợt tennis đỡ bóng thấp .
- **Transformer (Beam-3):** người phụ nữ đang chơi tennis trên sân .
- **Transformer (Beam-5):** người phụ nữ đang chơi tennis trên sân .

### `000000276420.jpg` — từ `<unk>` trong tham chiếu: câm_vợt, giống, kép
- **Baseline (CNN+LSTM Attn):** một nữ vận động viên tennis đang chuẩn bị đánh bóng .
- **Baseline (Fine-tune):** một người phụ nữ đang chuẩn bị đánh quả bóng tennis .
- **Transformer (Greedy):** một nữ vận động viên tennis đang chuẩn bị đánh bóng .
- **Transformer (Beam-3):** một nữ vận động viên tennis đang chuẩn bị đánh bóng .
- **Transformer (Beam-5):** một nữ vận động viên tennis đang chuẩn bị đánh bóng .

### `000000184371.jpg` — từ `<unk>` trong tham chiếu: —
- **Baseline (CNN+LSTM Attn):** một cầu thủ ném bóng đang chuẩn bị ném bóng .
- **Baseline (Fine-tune):** một cầu thủ ném bóng đang chuẩn bị ném bóng .
- **Transformer (Greedy):** một người đàn ông đang xoay người để ném quả bóng chày .
- **Transformer (Beam-3):** một người đàn ông đang chuẩn bị ném quả bóng chày ở trong tay .
- **Transformer (Beam-5):** một người đàn ông đang xoay người để đánh quả bóng chày .

