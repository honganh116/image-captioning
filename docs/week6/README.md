# Hướng Dẫn Biên Dịch Báo Cáo Cuối Tuần 6 (Chuẩn ACL 8 Trang)

Thư mục `docs/week6/report_acl/` chứa đầy đủ mã nguồn LaTeX cho **Báo cáo cuối (tối đa 8 trang nội dung chính, chưa tính Limitations, Đóng góp thành viên, References và Appendix)** của Nhóm 13 — Đề tài 5:
- [main.tex](file:///d:/Deep%20Learning/image-captioning-vi/docs/week6/report_acl/main.tex)
- [custom.bib](file:///d:/Deep%20Learning/image-captioning-vi/docs/week6/report_acl/custom.bib)
- [figures/](file:///d:/Deep%20Learning/image-captioning-vi/docs/week6/report_acl/figures) (đã sao chép sẵn toàn bộ 8 file ảnh minh họa từ `outputs/`)

---

## 1. Cách biên dịch trên Overleaf

**Cách nhanh nhất (chạy ngay trên mọi project Overleaf trống):**
1. Mở project bất kỳ trên Overleaf và dán/tải file `docs/week6/report_acl/main.tex` vào `main.tex`.
2. Tạo thư mục **`figures/`** trong Overleaf và tải các ảnh trong [docs/week6/report_acl/figures/](file:///d:/Deep%20Learning/image-captioning-vi/docs/week6/report_acl/figures) lên.
3. Bấm **Recompile** — file `main.tex` đã tích hợp sẵn dữ liệu tài liệu tham khảo `custom.bib`, sơ đồ kiến trúc vẽ bằng `TikZ`, tự động nhận diện cả trình biên dịch **`pdfLaTeX`** lẫn **`XeLaTeX`**, và fallback sang bố cục 2 cột chuẩn lề A4 (`2.5cm`) khi project chưa có `acl.sty`.

**Cách chuẩn nộp môn học (dùng template ACL chính thức):**
1. Tạo project từ template **ACL** chính thức trên Overleaf (có sẵn `acl.sty` và `acl_natbib.bst` từ `acl-org/acl-style-files`).
2. Vào **Menu** $\rightarrow$ **Compiler** chọn **`XeLaTeX`** (hoặc `LuaLaTeX`) theo yêu cầu đề bài.
3. Ghi đè `main.tex`, `custom.bib` và tải các file trong `figures/` lên thư mục `figures/` của Overleaf.

---

## 2. Danh sách hình ảnh đã chuẩn bị sẵn trong `figures/`

| Tên file trong `docs/week6/report_acl/figures/` | Nguồn trong `outputs/` | Vị trí dùng trong `main.tex` |
| :--- | :--- | :--- |
| `baseline_loss_curve.png` | `outputs/baseline_run/loss_curve.png` | Hình 2 (trái) — Mục 4.2 |
| `transformer_finetune_loss_curve.png` | `outputs/transformer_finetune_run/loss_curve.png` | Hình 2 (phải) — Mục 4.2 |
| `eval_comparison_chart.png` | `outputs/eval_final/eval_comparison_chart.png` | Hình 3 — Mục 4.4 |
| `card_04_000000319731.png` | `outputs/compare_models_v2/comparison_cards/` | Hình 4 (trái, ví dụ tốt) — Mục 5.2 |
| `card_03_000000123697.png` | `outputs/compare_models_v2/comparison_cards/` | Hình 4 (phải, ví dụ lỗi) — Mục 5.2 |
| `attn_04_000000319731.png` | `outputs/compare_models_v2/attention_maps/` | Hình 5 (trái, Bahdanau Attn) — Mục 5.2 |
| `tf_attn_04_000000319731.png` | `outputs/compare_models_v2/transformer_attention_maps/` | Hình 5 (phải, Cross-Attn) — Mục 5.2 |

> **Lưu ý:** Trong `main.tex` đã cài macro `\safeincludegraphics` dùng `\detokenize`, nên nếu bạn chưa kịp upload thư mục `figures/` thì Overleaf vẫn biên dịch ra PDF hoàn chỉnh không báo lỗi.

---

## 3. Kiểm tra trước khi nộp PDF cuối kỳ

- Xác nhận phần nội dung chính (**Mục 1–6**, tức từ `Giới thiệu` đến hết `Kết luận`, trước mục `Limitations`) nằm gọn trong **8 trang** đúng quy định (`Limitations`, `Đóng góp của Thành viên` và `References` không tính vào giới hạn 8 trang).
- Đặt tên file PDF nộp theo đúng quy định môn học: **`Nhom13_DeTai5.pdf`**.
