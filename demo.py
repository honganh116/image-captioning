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


def run_caption_inference(
    image: Any,
    mode: str = MODE_BOTH,
    beam_size: int = 3,
    max_len: int = 25,
    length_penalty_alpha: float = 0.7,
    config_path: str = "configs/config.yaml",
    baseline_ckpt: str | None = None,
    transformer_ckpt: str | None = None,
) -> tuple[str, Image.Image | None, str, Image.Image | None, str]:
    """
    Hàm xử lý trung tâm tách biệt khỏi UI để dùng chung cho Gradio và kiểm thử tự động.

    Returns:
        (tf_caption_md, tf_attn_img, bl_caption_md, bl_attn_img, summary_md)
    """
    if image is None:
        msg = "Vui lòng tải ảnh lên hoặc chọn một ảnh mẫu bên dưới."
        return msg, None, msg, None, ""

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
            render_attention=True,
        )
        tf_text = f"**{tf_res['caption']}**"
        tf_attn = tf_res["attention_image"]
        rows.append(
            f"| Proposed Transformer | {tf_res['strategy']} | {tf_res['num_words']} | {tf_res['latency_ms']:.1f} |"
        )

    if mode in (MODE_BOTH, MODE_BASELINE):
        bl_pred = get_baseline_predictor(config_path=config_path, checkpoint_path=baseline_ckpt)
        bl_res = bl_pred.predict_with_details(image, max_len=int(max_len))
        bl_text = f"**{bl_res['caption']}**"
        bl_attn = bl_res["attention_image"]
        rows.append(
            f"| Baseline CNN + LSTM Attn | Greedy | {bl_res['num_words']} | {bl_res['latency_ms']:.1f} |"
        )

    summary_md = "\n".join(rows) if len(rows) > 2 else ""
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

    examples = discover_example_paths(config_path=config_path)

    with gr.Blocks(title="Sinh Chú Thích Ảnh Tiếng Việt — Nhóm 13") as demo:
        gr.Markdown(
            """
            # 🖼️ Hệ Thống Sinh Chú Thích Ảnh Tiếng Việt (Vietnamese Image Captioning)
            **Nhóm 13 — Đề tài 5** | So sánh **Baseline (ResNet-50 + Bahdanau Attention + LSTM)** và **Proposed (ResNet-50 + Pre-LN Transformer Decoder + Beam Search)** trên bộ dữ liệu UIT-ViIC.

            > **Điểm chuẩn trên 231 ảnh Test UIT-ViIC:** Proposed Transformer Beam-5 đạt **BLEU-4 = 38.83** (+3.41 so với Baseline `35.42`), Beam-3 đạt **CIDEr-D = 0.9149** (Baseline `0.8995`).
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
                run_btn = gr.Button("🚀 Sinh chú thích & Bản đồ chú ý", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### ⚡ Kết quả Mô hình Đề xuất (Proposed Transformer)")
                tf_caption_out = gr.Markdown(value="_Chưa có kết quả_")
                tf_attn_out = gr.Image(type="pil", label="Transformer Multi-Head Cross-Attention Map (7×7)")

                gr.Markdown("### 🧭 Kết quả Mô hình Cơ sở (Baseline CNN + Bahdanau LSTM)")
                bl_caption_out = gr.Markdown(value="_Chưa có kết quả_")
                bl_attn_out = gr.Image(type="pil", label="Baseline Bahdanau Attention Map (7×7)")

                gr.Markdown("### 📊 Tóm tắt hiệu năng lượt chạy")
                summary_out = gr.Markdown(value="")

        def _on_submit(img, mode, beam, mlen, alpha):
            return run_caption_inference(
                image=img,
                mode=mode,
                beam_size=beam,
                max_len=mlen,
                length_penalty_alpha=alpha,
                config_path=config_path,
                baseline_ckpt=baseline_ckpt,
                transformer_ckpt=transformer_ckpt,
            )

        run_btn.click(
            fn=_on_submit,
            inputs=[input_image, mode_radio, beam_slider, max_len_slider, alpha_slider],
            outputs=[tf_caption_out, tf_attn_out, bl_caption_out, bl_attn_out, summary_out],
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
