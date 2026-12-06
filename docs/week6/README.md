# Hướng Dẫn Biên Dịch Báo Cáo Cuối Tuần 6 (Chuẩn ACL 8 Trang)

Thư mục `docs/week6/report_acl/` chứa đầy đủ mã nguồn LaTeX cho **Báo cáo cuối (tối đa 8 trang)** của Nhóm 13 — Đề tài 5:
- [main.tex](file:///d:/Deep%20Learning/image-captioning-vi/docs/week6/report_acl/main.tex)
- [custom.bib](file:///d:/Deep%20Learning/image-captioning-vi/docs/week6/report_acl/custom.bib)

---

## 1. Cách biên dịch trên Overleaf

1. Tạo một project mới trên Overleaf dùng **ACL LaTeX template** chính thức (bảo đảm có sẵn file style `acl.sty` và `acl_natbib.bst` từ `acl-org/acl-style-files`).
2. Vào **Menu** (góc trên bên trái Overleaf) $\rightarrow$ mục **Compiler** chọn **`XeLaTeX`** (hoặc `LuaLaTeX`) để biên dịch chuẩn font tiếng Việt của gói `fontspec` + `polyglossia`.
3. Tải lên (ghi đè) hai file `main.tex` và `custom.bib` từ thư mục `docs/week6/report_acl/`.
4. Tạo thư mục con tên **`figures/`** trong project Overleaf và upload các hình ảnh minh họa sẵn có trong dự án theo bảng ánh xạ bên dưới:

| Tên file cần đặt trong `figures/` | File nguồn sẵn có trong repo |
| :--- | :--- |
| `figures/transformer_finetune_loss_curve.png` | `outputs/transformer_finetune_run/loss_curve.png` |
| `figures/card_04_000000319731.png` | `outputs/compare_models_v2/comparison_cards/card_04_000000319731.png` |
| *(Tùy chọn chèn thêm nếu còn chỗ)* | `outputs/eval_final/eval_comparison_chart.png` |
| *(Tùy chọn chèn thêm nếu còn chỗ)* | `outputs/eval_tf_finetune/eval_comparison_chart.png` |
| *(Tùy chọn chèn thêm nếu còn chỗ)* | `outputs/baseline_run/loss_curve.png` |
| *(Tùy chọn chèn thêm nếu còn chỗ)* | `outputs/compare_models_v2/transformer_attention_maps/tf_attn_04_000000319731.png` |

> **Lưu ý:** Trong `main.tex` đã cài macro `\safeincludegraphics`, nên nếu bạn chưa kịp upload thư mục `figures/` thì Overleaf vẫn biên dịch ra PDF hoàn chỉnh không báo lỗi thiếu file ảnh (khi nộp chính thức nhớ upload đầy đủ 2 ảnh trên để thay khung placeholder).

---

## 2. Kiểm tra trước khi nộp PDF cuối kỳ

- Đọc lại giới hạn **tối đa 8 trang nội dung chính** (theo quy định ACL, phần Tài liệu tham khảo và Giới hạn/Đóng góp cuối bài được phép nằm sau trang 8 hoặc gọn trong 8 trang tùy yêu cầu giảng viên — nếu cần rút gọn vào đúng 8 trang kể cả tài liệu tham khảo, chỉ cần thu nhỏ `width` của 2 hình xuống `0.85\linewidth`).
- Kiểm tra mọi số liệu trong báo cáo khớp với git commit hiện tại trên `main`.
