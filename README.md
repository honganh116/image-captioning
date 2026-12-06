# Hệ Thống Sinh Chú Thích Ảnh Tiếng Việt (Vietnamese Image Captioning)

**Nhóm 13 — Đề tài 5** | So sánh đối chứng giữa mô hình cơ sở (**CNN + Bahdanau Attention + LSTM**) và mô hình đề xuất (**CNN + Pre-LN Transformer Decoder + Visual Positional Embedding + Beam Search**) trên bộ dữ liệu **UIT-ViIC**.

---

## 1. Thành viên & Nhiệm vụ chính

| Thành viên | MSSV / Liên hệ | Vai trò & Nhiệm vụ chính | Module / Sản phẩm phụ trách |
| :--- | :--- | :--- | :--- |
| **Nguyễn Đức Bình** (TV1) | `24022269`<br>`24022269@vnu.edu.vn` | • Xây dựng pipeline dữ liệu UIT-ViIC (ghép ảnh MS-COCO, làm sạch câu lỗi, kiểm tra rò rỉ 0%).<br>• Cài đặt tách từ `underthesea`, `Vocabulary`, `ImageCaptionDataset` và `CollateFn`.<br>• Chuẩn hóa ảnh người dùng tải lên Demo (EXIF, RGBA, 16-bit, thu nhỏ ảnh lớn); phân tích lỗi `<unk>` / tách từ & chọn bộ ảnh mẫu kiểm thử. | `datasets/prepare_uitviic.py`, `datasets/vocab.py`, `datasets/dataset.py`, `datasets/verify_data.py`, `datasets/data_stats.py`, `datasets/image_utils.py`, `datasets/error_analysis.py`, `datasets/select_demo_images.py`, `tests/test_data.py`, `tests/test_image_preprocess.py`, `docs/week5/*` |
| **Phạm Gia Bảo** (TV2) | `24022267`<br>`24022267@vnu.edu.vn` | • Xây dựng bộ mã hóa `CNNEncoder` (ResNet-50, đóng băng `BatchNorm2d`, hỗ trợ fine-tune `layer4`).<br>• Cài đặt mô hình cơ sở `BahdanauAttention + LSTMDecoder` và script huấn luyện Baseline.<br>• Huấn luyện Baseline Frozen vs. Fine-tune, trực quan hóa bản đồ nhiệt chú ý $7\times 7$, viết wrapper suy luận Baseline & phân tích định tính Attention. | `models/encoder.py`, `models/baseline_lstm.py`, `models/baseline_inference.py`, `train_baseline.py`, `utils/visualizer.py`, `compare_models.py` (nhánh Baseline), `tests/test_baseline.py`, `tests/test_week5_baseline.py`, `outputs/baseline_qualitative_analysis.md` |
| **Nguyễn Hồng Anh** (TV3 — Nhóm trưởng) | `24022255`<br>`24022255@vnu.edu.vn` | • Cài đặt mô hình đề xuất `Pre-LN TransformerDecoderModel` (`Visual-PE`, `Causal Mask`, Batched Beam Search, GNMT Length Penalty, chặn lặp $n$-gram).<br>• Xây dựng pipeline huấn luyện & Ablation (`train_transformer.py`: feature cache, early stopping, augmentation, label smoothing).<br>• Tự cài đặt BLEU-1..4 & CIDEr-D khớp `pycocoevalcap`, đánh giá định lượng, xây dựng Web Demo Gradio kèm **Out-of-Domain Detector**, đồng bộ repo và tổng hợp báo cáo ACL. | `models/transformer_dec.py`, `models/transformer_inference.py`, `train_transformer.py`, `metrics/*`, `evaluate.py`, `compare_models.py`, `demo.py`, `utils/ood_detector.py`, `utils/experiment.py`, `tests/test_transformer.py`, `tests/test_train_pipeline.py`, `tests/test_metrics.py`, `tests/test_demo.py`, `docs/week6/report_acl/*` |

---

## 2. Kiến trúc & Điểm nổi bật

Hệ thống sử dụng kiến trúc **Encoder–Decoder** trích xuất lưới đặc trưng không gian $7 \times 7 = 49$ vùng ảnh từ **ResNet-50** (`CNNEncoder`, giữ nguyên thống kê `BatchNorm2d` ở chế độ `eval()` khi huấn luyện):

| Thành phần | Mô hình Cơ sở (Baseline) | Mô hình Đề xuất (Proposed Transformer) |
| :--- | :--- | :--- |
| **Visual Encoder** | ResNet-50 (`2048 -> 512`) | ResNet-50 (`2048 -> 512`) + Learnable Visual-PE (`49 × 512`) |
| **Decoder** | Bahdanau Attention + 1-layer LSTM | Pre-LN Transformer Decoder (`norm_first=True`, 4 layers, 8 heads, `ffn=2048`) |
| **Tổng tham số** | `29,190,119` | `42,094,310` (`18,586,278` trainable khi đóng băng ResNet-50) |
| **Giải mã (Decoding)** | Greedy Search | Greedy (`k=1`) & Beam Search (`k=3..5`, GNMT Length Penalty + `no_repeat_ngram_size`) |
| **Trực quan hóa** | Bản đồ chú ý Bahdanau $7 \times 7$ | Multi-Head Cross-Attention $7 \times 7$ từng bước sinh từ |
| **Chống Overfitting & Demo** | Fine-tune `layer4` (Ablation) | Data Augmentation, Label Smoothing, Dropout/Weight Decay tùy biến, **OOD Detector** |

---

## 3. Dữ liệu UIT-ViIC & Tiền xử lý

Bộ dữ liệu ảnh chú thích tiếng Việt **UIT-ViIC** được chuẩn hóa và tách biệt hoàn toàn theo ID ảnh (**0% rò rỉ dữ liệu** giữa Train / Val / Test):

| Tập dữ liệu | Số ảnh | Số caption | Caption/ảnh (TB, min–max) | Độ dài câu (TB, min–max) | Tỷ lệ `<unk>` |
| :--- | ---: | ---: | :---: | :---: | ---: |
| **Train** | 2,692 | 13,478 | 5.01 (4–10) | 11.05 (5–32) | 0.64% |
| **Validation** | 924 | 4,620 | 5 (5–5) | 11.08 (6–23) | 0.98% |
| **Test** | 231 | 1,155 | 5 (5–5) | 11.25 (6–21) | 1.43% |

- **Từ điển (`outputs/vocab.pkl`):** **678 từ** xây dựng từ tập Train (`freq_threshold = 3`, tách từ ghép tiếng Việt bằng `underthesea`), gồm 4 token đặc biệt `<pad>`, `<sos>`, `<eos>`, `<unk>`.

---

## 4. Kết quả thực nghiệm trên 231 ảnh Test UIT-ViIC

Các chỉ số **BLEU-1..4** và **CIDEr-D** tự cài đặt trong `metrics/` đã được đối chiếu chéo với `pycocoevalcap` với sai số $\le 6.3 \times 10^{-11}$ (BLEU) và $\le 1.2 \times 10^{-16}$ (CIDEr-D):

| Mô hình / Chiến lược | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | CIDEr-D |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Frozen ResNet-50 (`baseline_best.pt`) | 70.17 | 54.34 | 44.02 | 35.42 | 0.8995 |
| Baseline Fine-tune `layer4` (`baseline_finetune_best.pt`) | 68.77 | 53.05 | 42.72 | 33.77 | 0.9055 |
| Proposed Transformer Frozen — Greedy (`k=1`) | 71.70 | 56.10 | 45.87 | 37.25 | 0.9035 |
| Proposed Transformer Frozen — Beam-3 | 71.68 | 56.94 | 46.97 | 38.70 | 0.9149 |
| Proposed Transformer Frozen — Beam-5 | 72.03 | 57.51 | 47.43 | 38.83 | 0.9106 |
| **Transformer Fine-tune `layer4` — Greedy (`no-rep=3`)** | 71.11 | 55.67 | 45.44 | 36.99 | **0.9513** |
| **Transformer Fine-tune `layer4` — Beam-3 (`no-rep=3`)** | 72.23 | 57.86 | 48.25 | 40.14 | 0.9241 |
| **Transformer Fine-tune `layer4` — Beam-5 (`no-rep=3`)** | **72.31** | **58.18** | **48.76** | **40.75** | 0.9284 |

> **Tổng kết:** Bản **Proposed Transformer Fine-tune (Beam-5)** đạt **BLEU-4 = 40.75** (**+5.33** điểm so với Baseline `35.42`), còn **Greedy (`no-rep=3`)** đạt **CIDEr-D = 0.9513**.

---

## 5. Cấu trúc thư mục

```text
image-captioning-vi/
├── configs/
│   └── config.yaml                # Cấu hình dữ liệu, kiến trúc & siêu tham số train
├── datasets/
│   ├── prepare_uitviic.py         # Ghép & tải ảnh MS-COCO cho tập UIT-ViIC
│   ├── build_vocab.py             # Tạo file từ điển vocab.pkl từ tập Train
│   ├── vocab.py                   # Bộ tách từ underthesea & từ điển Vocabulary
│   ├── dataset.py                 # ImageCaptionDataset (hỗ trợ augment=True/False) & CollateFn
│   ├── image_utils.py             # Chuẩn hóa ảnh upload Demo (EXIF, RGBA, 16-bit, thu nhỏ ảnh)
│   ├── verify_data.py             # Kiểm tra tính toàn vẹn & chống rò rỉ dữ liệu Train/Val/Test
│   ├── data_stats.py              # Xuất bảng thống kê dữ liệu JSON/Markdown
│   ├── error_analysis.py          # Phân tích lỗi <unk>, tách từ ghép underthesea & ảnh ghép
│   └── select_demo_images.py      # Chọn bộ 14 ảnh đại diện cho Demo & Báo cáo
├── docs/
│   ├── week5/                     # Tài liệu tiền xử lý, mẫu demo & phân tích lỗi dữ liệu
│   └── week6/                     # Báo cáo cuối chuẩn LaTeX ACL 8 trang & hướng dẫn Overleaf
├── models/
│   ├── encoder.py                 # CNNEncoder (ResNet-50, giữ BatchNorm2d đóng băng)
│   ├── baseline_lstm.py           # Bahdanau Attention + LSTM Decoder
│   ├── transformer_dec.py         # Pre-LN Transformer Decoder, Visual-PE, Beam Search & no_repeat_ngram
│   ├── baseline_inference.py      # Wrapper suy luận Baseline cho Demo & Compare
│   └── transformer_inference.py   # Wrapper suy luận Transformer cho Demo & Compare
├── metrics/
│   ├── bleu.py                    # Cài đặt BLEU-1..4 chuẩn Corpus
│   ├── cider.py                   # Cài đặt CIDEr-D (TF-IDF n-gram cosine + Gaussian length penalty)
│   └── evaluator.py               # Bộ đánh giá hợp nhất & đối chiếu pycocoevalcap
├── utils/
│   ├── checkpoints.py             # Lưu/nạp checkpoint an toàn
│   ├── experiment.py              # Quản lý split, mock dataset & xuất bằng chứng thực nghiệm
│   ├── visualizer.py              # Vẽ loss curve & bản đồ nhiệt Attention 7x7 (thread-safe)
│   └── ood_detector.py            # Out-of-Domain Detector (ResNet-50 ImageNet + độ tương đồng + độ tin cậy)
├── tests/                         # Bộ kiểm thử tự động từ Tuần 1 đến Tuần 6
├── train_baseline.py              # Huấn luyện & Ablation mô hình Baseline LSTM
├── train_transformer.py           # Huấn luyện, Ablation & Regularization mô hình Transformer
├── evaluate.py                    # Đánh giá định lượng & xuất bảng LaTeX/biểu đồ
├── compare_models.py              # So sánh định tính song song & xuất Comparison Cards
├── demo.py                        # Web Demo Gradio tương tác (chọn Checkpoint + OOD Detector)
└── requirements.txt
```

---

## 6. Cài đặt môi trường

Yêu cầu Python 3.10+:

```bash
pip install -r requirements.txt
```

Chuẩn bị dữ liệu thật vào thư mục `data/uit-viic/` (`images/`, `captions_train.json`, `captions_val.json`, `captions_test.json`) và từ điển `outputs/vocab.pkl` (hoặc chạy với `--mock-dataset` để kiểm thử end-to-end không cần dữ liệu thật).

---

## 7. Hướng dẫn sử dụng

### 7.1. Chạy Web Demo Gradio tương tác
```bash
python demo.py --config configs/config.yaml --port 7860
```
Tính năng trên giao diện:
- Chọn chế độ: **So sánh cả hai**, **chỉ Proposed Transformer**, hoặc **chỉ Baseline LSTM**.
- Chọn phiên bản checkpoint (**Frozen ResNet-50** hoặc **Fine-tune Layer4** nếu có trong `checkpoints/`).
- Tùy chỉnh **Beam Size (`1..5`)**, **độ dài câu tối đa**, **GNMT Length Penalty (`alpha`)** và **chặn lặp cụm từ (`no_repeat_ngram_size`)**.
- **Chuẩn hóa ảnh đầu vào (`datasets/image_utils.py`):** Tự động xoay ảnh theo EXIF, ghép nền trắng cho ảnh PNG/RGBA trong suốt, đưa mọi chế độ ảnh về RGB 8-bit và thu nhỏ ảnh $>1024\text{ px}$.
- **Out-of-Domain Detector (`utils/ood_detector.py`):** Tự động kiểm tra xem ảnh tải lên có thuộc miền thể thao UIT-ViIC hay không bằng ResNet-50 ImageNet-1K, độ tương đồng miền và độ tin cậy Decoder, giúp gắn cảnh báo rõ với ảnh ngoài miền (chân dung, thú cưng không thuộc bối cảnh thể thao...).

### 7.2. Đánh giá định lượng & xuất bảng LaTeX (`evaluate.py`)
```bash
# Đánh giá đầy đủ Baseline vs. Proposed Transformer (Greedy, Beam-3, Beam-5)
python evaluate.py --config configs/config.yaml --beam-sizes 1 3 5 --output-dir outputs/eval_final

# Đánh giá riêng checkpoint Transformer Fine-tune kèm chặn lặp 3-gram
python evaluate.py --config configs/config.yaml --skip-baseline \
  --transformer-ckpt checkpoints/transformer_finetune_best.pt \
  --beam-sizes 1 3 5 --no-repeat-ngram 3 --output-dir outputs/eval_tf_finetune
```

### 7.3. Xuất báo cáo định tính & Phân tích lỗi dữ liệu
```bash
# So sánh song song Baseline vs. Transformer và vẽ Comparison Cards
python compare_models.py --config configs/config.yaml --num-samples 8 --output-dir outputs/compare_models_v2

# Phân tích lỗi <unk>, tách từ ghép underthesea & chọn bộ ảnh đại diện
python -m datasets.error_analysis --config configs/config.yaml --eval-results outputs/eval_final/eval_results.json
python -m datasets.select_demo_images --config configs/config.yaml --eval-results outputs/eval_final/eval_results.json
```

### 7.4. Huấn luyện mô hình (`train_baseline.py`, `train_transformer.py`)
```bash
# Kiểm tra nhanh luồng dữ liệu & mô hình (mock)
python train_transformer.py --sanity-check
python train_transformer.py --mock-dataset --epochs 3 --wandb-mode disabled

# Huấn luyện Proposed Transformer chuẩn (có cache đặc trưng ResNet-50 đóng băng)
python train_transformer.py --config configs/config.yaml --cache-features --early-stopping 5 --wandb-mode disabled

# Huấn luyện Fine-tune tầng layer4 của ResNet-50 (Ablation)
python train_transformer.py --config configs/config.yaml --fine-tune-encoder --early-stopping 5 \
  --checkpoint-path checkpoints/transformer_finetune_best.pt --evidence-dir outputs/transformer_finetune_run

# Huấn luyện cấu hình giảm quy mô & chống Overfitting (khuyên dùng trên GPU)
python train_transformer.py --config configs/config.yaml \
  --num-layers 2 --dim-feedforward 1024 --dropout 0.3 \
  --weight-decay 0.01 --label-smoothing 0.1 --augment \
  --epochs 20 --early-stopping 5 \
  --checkpoint-path checkpoints/transformer_reg_best.pt --evidence-dir outputs/transformer_reg_run
```

---

## 8. Kiểm thử tự động

```bash
python -m datasets.verify_data --strict
python -m tests.test_data
python -m tests.test_image_preprocess
python -m tests.test_transformer
python -m tests.test_train_pipeline
python -m tests.test_metrics
python -m tests.test_week5_baseline
python -m tests.test_demo
```

---

## 9. Báo cáo cuối & Giới hạn miền dữ liệu

- **Báo cáo cuối chuẩn ACL (Tuần 6):** Mã nguồn LaTeX và hướng dẫn biên dịch trên Overleaf được lưu tại [docs/week6/report_acl/main.tex](docs/week6/report_acl/main.tex) và [docs/week6/README.md](docs/week6/README.md).
- **Giới hạn miền dữ liệu (Limitations):** Tập huấn luyện **UIT-ViIC** tập trung chủ yếu vào bối cảnh thể thao ngoài trời (từ `"tennis"` xuất hiện 6,650 lần và `"bóng chày"` xuất hiện 3,262 lần trong tổng số 13,478 câu chú thích) với bộ từ điển **678 từ**. Vì vậy, khi chạy trên ảnh ngoài miền (chân dung selfie, thú cưng đời thường, đồ vật trong nhà...), mô hình tự huấn luyện từ đầu có thể thiên lệch từ vựng về thể thao. Web Demo (`demo.py`) đã tích hợp **Out-of-Domain Detector** để cảnh báo tự động các trường hợp này kèm nhãn gợi ý từ ResNet-50 ImageNet-1K.
