"""
Ứng dụng Web Demo tương tác cho hệ thống Sinh Chú Thích Ảnh Tiếng Việt (Tuần 5 - Thành viên 3).

Cho phép người dùng:
  - Tải lên ảnh bất kỳ (JPG/PNG/RGBA) hoặc chọn nhanh các ảnh mẫu từ tập test UIT-ViIC.
  - Chọn chế độ so sánh song song:
      1. So sánh cả hai (Baseline LSTM + Bahdanau Attention vs. Proposed Transformer)
      2. Chỉ Proposed Transformer (Pre-LN + Visual-PE, Greedy / Beam Search k=1..5)
      3. Chỉ Baseline LSTM (Bahdanau Attention)
  - Hiển thị ngay câu chú thích tiếng Việt, độ dài câu, thời gian suy luận (ms)
    và bản đồ nhiệt chú ý (Bahdanau Attention & Transformer Multi-Head Cross-Attention).

Cách chạy:
  pip install gradio
  python demo.py --config configs/config.yaml --port 7860
"""
from __future__ import annotations

import argparse
import os
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

from PIL import Image

from models.baseline_inference import get_baseline_predictor
from models.transformer_inference import get_transformer_predictor
from utils.experiment import load_config
from utils.ood_detector import format_ood_markdown, get_ood_detector

MODE_BOTH = "So sánh cả hai (Baseline vs. Transformer)"
MODE_TRANSFORMER = "Proposed Transformer (Pre-LN + Visual-PE)"
MODE_BASELINE = "Baseline LSTM (Bahdanau Attention)"

DEFAULT_EXAMPLE_IMAGES = [
    "000000319731.jpg",
    "000000256884.jpg",
    "000000205086.jpg",
    "000000304473.jpg",
    "000000490268.jpg",
    "000000521865.jpg",
    "000000520457.jpg",
    "000000123697.jpg",
]


def discover_example_paths(config_path: str = "configs/config.yaml", max_examples: int = 8) -> list[str]:
    """Tìm danh sách ảnh mẫu có sẵn trong thư mục dữ liệu để gắn vào mục Examples của Gradio."""
    if not os.path.exists(config_path):
        return []
    cfg = load_config(config_path)
    image_dir = cfg.get("data", {}).get("image_dir", "data/uit-viic/images")
    if not os.path.isdir(image_dir):
        return []

    found = [
        os.path.join(image_dir, name)
        for name in DEFAULT_EXAMPLE_IMAGES
        if os.path.exists(os.path.join(image_dir, name))
    ]
    if not found:
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                found.append(os.path.join(image_dir, fname))
            if len(found) >= max_examples:
                break
    return found[:max_examples]


def discover_checkpoint_choices(
    default_ckpt: str | None,
    candidates: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Tự động phát hiện các checkpoint hợp lệ có sẵn trên đĩa để hiển thị trong Dropdown Gradio."""
    choices: list[tuple[str, str]] = []
    seen_paths: set[str] = set()

    if default_ckpt and os.path.exists(default_ckpt):
        abs_p = os.path.abspath(default_ckpt)
        seen_paths.add(abs_p)
        choices.append((f"Mặc định ({os.path.basename(default_ckpt)})", default_ckpt))

    for label, path in candidates:
        if os.path.exists(path):
            abs_p = os.path.abspath(path)
            if abs_p not in seen_paths:
                seen_paths.add(abs_p)
                choices.append((label, path))
    return choices


def _apply_ood_badge(caption_text: str, ood_report: dict[str, Any] | None, enable_ood_guard: bool) -> str:
    """Định dạng câu chú thích kèm huy hiệu cảnh báo nếu ảnh nằm ngoài miền UIT-ViIC."""
    if not enable_ood_guard or not ood_report:
        return f"**{caption_text}**"
    status = ood_report.get("status")
    if status == "out_of_domain":
        top3 = ood_report.get("imagenet_top3", [])
        top_hint = f"`{top3[0][0]}` ({top3[0][1] * 100:.1f}%)" if top3 else "không thuộc thể thao"
        return (
            f"> 🚨 **[Ngoài miền UIT-ViIC — Tham khảo]** ResNet-50 nhận diện đối tượng gần nhất: {top_hint}.\n\n"
            f"**{caption_text}**"
        )
    if status == "borderline":
        return f"> ⚠️ **[Cận miền UIT-ViIC]** Ảnh pha trộn bối cảnh ngoài tập thể thao.\n\n**{caption_text}**"
    return f"**{caption_text}**"


def run_caption_inference_with_ood(
    image: Any,
    mode: str = MODE_BOTH,
    beam_size: int = 3,
    max_len: int = 25,
    length_penalty_alpha: float = 0.7,
    no_repeat_ngram_size: int = 3,
    enable_ood_guard: bool = True,
    config_path: str = "configs/config.yaml",
    baseline_ckpt: str | None = None,
    transformer_ckpt: str | None = None,
    feature_cache_path: str | None = "outputs/cache/resnet50_uitviic.pt",
) -> tuple[dict[str, Any] | None, str, Image.Image | None, str, Image.Image | None, str]:
    """
    Hàm suy luận trung tâm có tích hợp kiểm tra ảnh ngoài miền (Out-of-Domain Detector).

    Returns:
        (ood_report, tf_caption_md, tf_attn_img, bl_caption_md, bl_attn_img, summary_md)
    """
    if image is None:
        msg = "Vui lòng tải ảnh lên hoặc chọn một ảnh mẫu bên dưới."
        return None, msg, None, msg, None, ""

    tf_res: dict[str, Any] | None = None
    bl_res: dict[str, Any] | None = None
    tf_text = "_(Không chạy ở chế độ hiện tại)_"
    tf_attn = None
    bl_text = "_(Không chạy ở chế độ hiện tại)_"
    bl_attn = None
    rows: list[str] = [
        "| Mô hình | Chiến lược | Độ dài (từ) | Độ trễ (ms) |",
        "| :--- | :---: | :---: | :---: |",
    ]

    if mode in (MODE_BOTH, MODE_TRANSFORMER):
        tf_pred = get_transformer_predictor(config_path=config_path, checkpoint_path=transformer_ckpt)
        tf_res = tf_pred.predict_with_details(
            image,
            beam_size=int(beam_size),
            max_len=int(max_len),
            length_penalty_alpha=float(length_penalty_alpha),
            no_repeat_ngram_size=int(no_repeat_ngram_size),
            render_attention=True,
        )
        tf_attn = tf_res["attention_image"]
        ngram_note = f" (no-rep {int(no_repeat_ngram_size)})" if int(no_repeat_ngram_size) > 1 else ""
        tf_name = os.path.basename(tf_pred.checkpoint_path)
        conf_str = (
            f" · Tin cậy {tf_res['token_confidence'] * 100:.1f}%"
            if tf_res.get("token_confidence") is not None
            else ""
        )
        rows.append(
            f"| Proposed Transformer (`{tf_name}`) | {tf_res['strategy']}{ngram_note}{conf_str} | {tf_res['num_words']} | {tf_res['latency_ms']:.1f} |"
        )

    if mode in (MODE_BOTH, MODE_BASELINE):
        bl_pred = get_baseline_predictor(config_path=config_path, checkpoint_path=baseline_ckpt)
        bl_res = bl_pred.predict_with_details(image, max_len=int(max_len))
        bl_attn = bl_res["attention_image"]
        bl_name = os.path.basename(bl_pred.checkpoint_path)
        rows.append(
            f"| Baseline CNN + LSTM Attn (`{bl_name}`) | Greedy | {bl_res['num_words']} | {bl_res['latency_ms']:.1f} |"
        )

    ood_report: dict[str, Any] | None = None
    pooled_feat = (
        tf_res.get("pooled_visual_feature")
        if tf_res is not None
        else (bl_res.get("pooled_visual_feature") if bl_res is not None else None)
    )
    if enable_ood_guard and pooled_feat is not None:
        detector = get_ood_detector(feature_cache_path=feature_cache_path)
        ood_report = detector.assess(
            pooled_feature=pooled_feat,
            decoder_confidence=tf_res.get("token_confidence") if tf_res is not None else None,
            decoder_entropy=tf_res.get("token_entropy") if tf_res is not None else None,
        )

    if tf_res is not None:
        tf_text = _apply_ood_badge(tf_res["caption"], ood_report, enable_ood_guard)
    if bl_res is not None:
        bl_text = _apply_ood_badge(bl_res["caption"], ood_report, enable_ood_guard)

    summary_parts: list[str] = []
    if len(rows) > 2:
        summary_parts.append("\n".join(rows))
    if ood_report is not None:
        summary_parts.append(f"### 🔍 Phân tích miền dữ liệu & Độ tin cậy\n{format_ood_markdown(ood_report)}")
    summary_md = "\n\n".join(summary_parts)
    return ood_report, tf_text, tf_attn, bl_text, bl_attn, summary_md


def run_caption_inference(
    image: Any,
    mode: str = MODE_BOTH,
    beam_size: int = 3,
    max_len: int = 25,
    length_penalty_alpha: float = 0.7,
    no_repeat_ngram_size: int = 3,
    config_path: str = "configs/config.yaml",
    baseline_ckpt: str | None = None,
    transformer_ckpt: str | None = None,
    enable_ood_guard: bool = True,
) -> tuple[str, Image.Image | None, str, Image.Image | None, str]:
    """
    Hàm xử lý trung tâm tách biệt khỏi UI để dùng chung cho Gradio và kiểm thử tự động.

    Returns:
        (tf_caption_md, tf_attn_img, bl_caption_md, bl_attn_img, summary_md)
    """
    _, tf_text, tf_attn, bl_text, bl_attn, summary_md = run_caption_inference_with_ood(
        image=image,
        mode=mode,
        beam_size=beam_size,
        max_len=max_len,
        length_penalty_alpha=length_penalty_alpha,
        no_repeat_ngram_size=no_repeat_ngram_size,
        enable_ood_guard=enable_ood_guard,
        config_path=config_path,
        baseline_ckpt=baseline_ckpt,
        transformer_ckpt=transformer_ckpt,
    )
    return tf_text, tf_attn, bl_text, bl_attn, summary_md


def build_demo(
    config_path: str = "configs/config.yaml",
    baseline_ckpt: str | None = None,
    transformer_ckpt: str | None = None,
):
    """Khởi tạo giao diện Gradio Blocks tương tác."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Chưa cài thư viện `gradio`. Hãy chạy: pip install gradio"
        ) from exc

    cfg = load_config(config_path) if os.path.exists(config_path) else {}
    default_tf_ckpt = transformer_ckpt or cfg.get("transformer", {}).get("checkpoint_path", "checkpoints/transformer_best.pt")
    default_bl_ckpt = baseline_ckpt or cfg.get("baseline", {}).get("checkpoint_path", "checkpoints/baseline_best.pt")

    tf_choices = discover_checkpoint_choices(
        default_tf_ckpt,
        [
            ("Transformer Frozen ResNet-50 (transformer_best.pt)", "checkpoints/transformer_best.pt"),
            ("Transformer Fine-tune Layer4 (transformer_finetune_best.pt)", "checkpoints/transformer_finetune_best.pt"),
        ],
    )
    bl_choices = discover_checkpoint_choices(
        default_bl_ckpt,
        [
            ("Baseline Frozen ResNet-50 (baseline_best.pt)", "checkpoints/baseline_best.pt"),
            ("Baseline Fine-tune Layer4 (baseline_finetune_best.pt)", "checkpoints/baseline_finetune_best.pt"),
        ],
    )
    examples = discover_example_paths(config_path=config_path)

    with gr.Blocks(title="Sinh Chú Thích Ảnh Tiếng Việt — Nhóm 13") as demo:
        gr.Markdown(
            """
            # 🖼️ Hệ Thống Sinh Chú Thích Ảnh Tiếng Việt (Vietnamese Image Captioning)
            **Nhóm 13 — Đề tài 5** | So sánh **Baseline (ResNet-50 + Bahdanau Attention + LSTM)** và **Proposed (ResNet-50 + Pre-LN Transformer Decoder + Beam Search)** trên bộ dữ liệu UIT-ViIC.

            > **Điểm chuẩn trên 231 ảnh Test UIT-ViIC:** Proposed Transformer Beam-5 đạt **BLEU-4 = 38.83** (+3.41 so với Baseline `35.42`), Beam-3 đạt **CIDEr-D = 0.9149** (Baseline `0.8995`).
            > **Lưu ý miền dữ liệu:** UIT-ViIC có từ điển 678 từ tập trung chủ yếu vào bối cảnh thể thao ngoài trời (tennis, bóng chày, trượt tuyết, lướt sóng, trượt ván...). Hệ thống tích hợp **Out-of-Domain Detector** (ResNet-50 ImageNet + độ tương đồng miền + độ tin cậy Decoder) để tự cảnh báo ảnh ngoài miền.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(type="pil", label="Ảnh đầu vào (Upload hoặc chọn mẫu bên dưới)")
                mode_radio = gr.Radio(
                    choices=[MODE_BOTH, MODE_TRANSFORMER, MODE_BASELINE],
                    value=MODE_BOTH,
                    label="Chế độ chạy mô hình",
                )
                with gr.Accordion("Chọn phiên bản Checkpoint (Frozen vs. Fine-tune)", open=False):
                    tf_ckpt_dropdown = gr.Dropdown(
                        choices=tf_choices or [(default_tf_ckpt, default_tf_ckpt)],
                        value=tf_choices[0][1] if tf_choices else default_tf_ckpt,
                        label="Checkpoint Proposed Transformer",
                    )
                    bl_ckpt_dropdown = gr.Dropdown(
                        choices=bl_choices or [(default_bl_ckpt, default_bl_ckpt)],
                        value=bl_choices[0][1] if bl_choices else default_bl_ckpt,
                        label="Checkpoint Baseline LSTM",
                    )
                with gr.Accordion("Tùy chỉnh suy luận (Transformer Beam Search)", open=True):
                    beam_slider = gr.Slider(
                        minimum=1, maximum=5, value=3, step=1,
                        label="Beam Size (1 = Greedy Search, 3–5 = Beam Search)",
                    )
                    max_len_slider = gr.Slider(
                        minimum=10, maximum=35, value=25, step=1,
                        label="Độ dài câu tối đa (max_len)",
                    )
                    alpha_slider = gr.Slider(
                        minimum=0.0, maximum=1.2, value=0.7, step=0.1,
                        label="GNMT Length Penalty (alpha)",
                    )
                    ngram_slider = gr.Slider(
                        minimum=0, maximum=4, value=3, step=1,
                        label="Chặn lặp cụm từ (no_repeat_ngram_size, 0 = tắt)",
                    )
                    ood_checkbox = gr.Checkbox(
                        value=True,
                        label="Bật cảnh báo ảnh ngoài miền UIT-ViIC (OOD Detector)",
                    )
                run_btn = gr.Button("🚀 Sinh chú thích & Bản đồ chú ý", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### 🛡️ Kiểm tra miền dữ liệu (Out-of-Domain Detector)")
                ood_banner_out = gr.Markdown(value="_Tải ảnh lên và nhấn Sinh chú thích để kiểm tra miền dữ liệu._")

                gr.Markdown("### ⚡ Kết quả Mô hình Đề xuất (Proposed Transformer)")
                tf_caption_out = gr.Markdown(value="_Chưa có kết quả_")
                tf_attn_out = gr.Image(type="pil", label="Transformer Multi-Head Cross-Attention Map (7×7)")

                gr.Markdown("### 🧭 Kết quả Mô hình Cơ sở (Baseline CNN + Bahdanau LSTM)")
                bl_caption_out = gr.Markdown(value="_Chưa có kết quả_")
                bl_attn_out = gr.Image(type="pil", label="Baseline Bahdanau Attention Map (7×7)")

                gr.Markdown("### 📊 Tóm tắt hiệu năng lượt chạy")
                summary_out = gr.Markdown(value="")

        def _on_submit(img, mode, beam, mlen, alpha, ngram, ood_enabled, sel_tf_ckpt, sel_bl_ckpt):
            ood_report, tf_text, tf_attn, bl_text, bl_attn, summary_md = run_caption_inference_with_ood(
                image=img,
                mode=mode,
                beam_size=beam,
                max_len=mlen,
                length_penalty_alpha=alpha,
                no_repeat_ngram_size=ngram,
                enable_ood_guard=bool(ood_enabled),
                config_path=config_path,
                baseline_ckpt=sel_bl_ckpt or baseline_ckpt,
                transformer_ckpt=sel_tf_ckpt or transformer_ckpt,
            )
            if ood_report is not None:
                ood_md = format_ood_markdown(ood_report)
            elif not ood_enabled:
                ood_md = "_(Đã tắt kiểm tra ngoài miền theo tùy chọn người dùng)_"
            else:
                ood_md = "_Chưa có dữ liệu kiểm tra._"
            return ood_md, tf_text, tf_attn, bl_text, bl_attn, summary_md

        run_btn.click(
            fn=_on_submit,
            inputs=[
                input_image,
                mode_radio,
                beam_slider,
                max_len_slider,
                alpha_slider,
                ngram_slider,
                ood_checkbox,
                tf_ckpt_dropdown,
                bl_ckpt_dropdown,
            ],
            outputs=[ood_banner_out, tf_caption_out, tf_attn_out, bl_caption_out, bl_attn_out, summary_out],
        )

        if examples:
            gr.Examples(
                examples=[[path] for path in examples],
                inputs=[input_image],
                label="Ảnh mẫu từ tập Test UIT-ViIC (bấm chọn nhanh)",
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Web Demo Gradio Sinh Chú Thích Ảnh Tiếng Việt")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--baseline-ckpt", type=str, default=None)
    parser.add_argument("--transformer-ckpt", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Tạo đường link public Gradio (tiện chạy trên Colab)")
    args = parser.parse_args()

    demo = build_demo(
        config_path=args.config,
        baseline_ckpt=args.baseline_ckpt,
        transformer_ckpt=args.transformer_ckpt,
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
