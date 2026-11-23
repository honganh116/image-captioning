"""
Kịch bản đối đầu song song Baseline (CNNEncoder + BahdanauAttention + LSTMDecoder)
và Proposed Transformer trên cùng tập ảnh kiểm thử (Tuần 5).

Chức năng chính (nhánh Baseline do TV2 đảm nhiệm + tích hợp nhánh Transformer của TV3):
  - In 5 câu tham chiếu chuẩn của từng ảnh test.
  - In caption Baseline, độ dài câu (token / từ), tốc độ sinh (ms/ảnh) và xuất bản đồ nhiệt Bahdanau Attention.
  - Tự động so sánh song song với Proposed Transformer (nếu có `checkpoints/transformer_best.pt`).
  - Xuất báo cáo JSON + Markdown tại `outputs/compare_models/`.

Cách chạy:
  python compare_models.py --config configs/config.yaml --num-samples 8
  python compare_models.py --mock-dataset --num-samples 2 --output-dir outputs/compare_mock
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

import torch
from PIL import Image

from datasets.verify_data import filter_existing_images, load_annotations_safe
from datasets.vocab import Vocabulary
from models.baseline_inference import BaselinePredictor, get_image_transform
from models.baseline_lstm import LSTMDecoder
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from utils.checkpoints import load_checkpoint, save_checkpoint
from utils.experiment import create_mock_caption_dataset, decode_token_ids, load_config


def _group_refs_by_image(annotations: list[dict[str, Any]]) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}
    for row in annotations:
        refs.setdefault(row["image"], []).append(row["caption"])
    return refs


def _run_transformer_on_image(
    encoder: CNNEncoder,
    decoder: TransformerDecoderModel,
    image: Image.Image,
    vocab: Vocabulary,
    device: torch.device,
    beam_size: int = 3,
    max_len: int = 25,
) -> dict[str, Any]:
    """Suy luận một ảnh qua nhánh Proposed Transformer (Greedy hoặc Beam Search)."""
    transform = get_image_transform()
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    sos_idx = vocab.stoi["<sos>"]
    eos_idx = vocab.stoi["<eos>"]
    pad_idx = vocab.stoi["<pad>"]

    start_t = time.perf_counter()
    with torch.no_grad():
        memory = encoder(tensor)
        token_ids = decoder.generate(
            memory,
            beam_size=beam_size,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_len=max_len,
        )
    latency_ms = (time.perf_counter() - start_t) * 1000.0
    caption = decode_token_ids(token_ids, vocab)
    return {
        "caption": caption,
        "num_tokens": len(token_ids),
        "num_words": len(caption.split()),
        "latency_ms": latency_ms,
    }


def _prepare_mock_bundle(
    tmp_dir: str,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[str, dict[str, list[str]], str, str, str]:
    """Tạo dữ liệu giả lập + vocab + checkpoint tạm để kiểm thử luồng compare_models.py."""
    img_dir, _, _, test_ann, vocab = create_mock_caption_dataset(tmp_dir)
    vocab_path = os.path.join(tmp_dir, "vocab.pkl")
    vocab.save(vocab_path)

    cfg_tmp = json.loads(json.dumps(cfg))
    cfg_tmp["data"]["vocab_path"] = vocab_path
    cfg_path = os.path.join(tmp_dir, "config.yaml")

    import yaml

    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_tmp, f, allow_unicode=True)

    b_cfg = cfg_tmp.get("baseline", cfg_tmp.get("model", {}))
    t_cfg = cfg_tmp.get("transformer", {})
    vocab_size = len(vocab)

    b_enc = CNNEncoder(embed_dim=b_cfg.get("embed_dim", 512), fine_tune=False).to(device)
    b_dec = LSTMDecoder(
        embed_dim=b_cfg.get("embed_dim", 512),
        decoder_dim=b_cfg.get("decoder_dim", 512),
        vocab_size=vocab_size,
        attention_dim=b_cfg.get("attention_dim", 256),
    ).to(device)
    b_ckpt = os.path.join(tmp_dir, "baseline_mock.pt")
    save_checkpoint(b_ckpt, b_enc, b_dec, torch.optim.Adam(b_dec.parameters()), 1, 1.0)

    t_enc = CNNEncoder(embed_dim=t_cfg.get("embed_dim", 512), fine_tune=False).to(device)
    t_dec = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=t_cfg.get("embed_dim", 512),
        nhead=t_cfg.get("nhead", 8),
        num_layers=t_cfg.get("num_layers", 4),
        dim_feedforward=t_cfg.get("dim_feedforward", 2048),
        dropout=t_cfg.get("dropout", 0.1),
    ).to(device)
    t_ckpt = os.path.join(tmp_dir, "transformer_mock.pt")
    save_checkpoint(t_ckpt, t_enc, t_dec, torch.optim.AdamW(t_dec.parameters()), 1, 1.0)

    return img_dir, _group_refs_by_image(test_ann), cfg_path, b_ckpt, t_ckpt


def _write_markdown_report(records: list[dict[str, Any]], save_path: str) -> None:
    lines = ["# Báo cáo Đối sánh Song song Baseline vs. Proposed Transformer", ""]
    for idx, rec in enumerate(records, 1):
        lines.append(f"## {idx}. Ảnh `{rec['image']}`")
        lines.append("**5 câu tham chiếu (Ground Truth):**")
        for r_idx, ref in enumerate(rec["references"], 1):
            lines.append(f"{r_idx}. {ref}")
        lines.append("")
        b = rec["baseline"]
        lines.append(
            f"- **Baseline (CNN + Bahdanau LSTM):** `{b['caption']}` "
            f"| Độ dài: {b['num_words']} từ ({b['num_tokens']} tokens) "
            f"| Tốc độ: {b['latency_ms']:.1f} ms "
            f"| Attention Map: `{b['attention_map_path']}`"
        )
        if "transformer" in rec:
            t = rec["transformer"]
            lines.append(
                f"- **Proposed Transformer ({t['strategy']}):** `{t['caption']}` "
                f"| Độ dài: {t['num_words']} từ ({t['num_tokens']} tokens) "
                f"| Tốc độ: {t['latency_ms']:.1f} ms"
            )
        lines.append("")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="So sánh song song Baseline & Transformer trên cùng ảnh test")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train"])
    parser.add_argument("--baseline-ckpt", type=str, default=None)
    parser.add_argument("--transformer-ckpt", type=str, default=None)
    parser.add_argument("--beam-size", type=int, default=3, help="Beam size cho nhánh Transformer")
    parser.add_argument("--num-samples", type=int, default=8, help="Số ảnh test so sánh song song")
    parser.add_argument("--image-names", nargs="*", default=None, help="Danh sách tên ảnh cụ thể cần so sánh")
    parser.add_argument("--max-len", type=int, default=25)
    parser.add_argument("--output-dir", type=str, default="outputs/compare_models")
    parser.add_argument("--skip-transformer", action="store_true", help="Chỉ chạy nhánh Baseline của TV2")
    parser.add_argument("--mock-dataset", action="store_true", help="Chạy kiểm thử trên dữ liệu mock")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp_ctx = None

    if args.mock_dataset:
        tmp_ctx = tempfile.TemporaryDirectory()
        image_dir, refs_by_image, cfg_path, b_ckpt, t_ckpt = _prepare_mock_bundle(tmp_ctx.name, cfg, device)
        cfg = load_config(cfg_path)
    else:
        split_key_map = {
            "test": "test_annotations_path",
            "val": "val_annotations_path",
            "train": "annotations_path",
        }
        ann_path = cfg["data"].get(split_key_map[args.split]) or cfg["data"]["annotations_path"]
        image_dir = cfg["data"]["image_dir"]
        rows = load_annotations_safe(ann_path)
        rows, _ = filter_existing_images(rows, image_dir)
        if not rows:
            raise RuntimeError(f"Không tìm thấy dữ liệu hợp lệ tại '{ann_path}' và '{image_dir}'.")
        refs_by_image = _group_refs_by_image(rows)
        cfg_path = args.config
        b_ckpt = args.baseline_ckpt or cfg.get("baseline", cfg.get("model", {})).get(
            "checkpoint_path", "checkpoints/baseline_best.pt"
        )
        t_ckpt = args.transformer_ckpt or cfg.get("transformer", {}).get(
            "checkpoint_path", "checkpoints/transformer_best.pt"
        )

    if args.image_names:
        selected_images = [name for name in args.image_names if name in refs_by_image]
    else:
        selected_images = list(refs_by_image.keys())[: args.num_samples]
    if not selected_images:
        raise ValueError("Danh sách ảnh cần so sánh đang trống.")

    # Nạp nhánh Baseline của Thành viên 2
    baseline_predictor = BaselinePredictor(config_path=cfg_path, checkpoint_path=b_ckpt, device=device)
    vocab = baseline_predictor.vocab

    # Nạp nhánh Transformer của Thành viên 3 (nếu có checkpoint và không bỏ qua)
    t_enc = t_dec = None
    if not args.skip_transformer and t_ckpt and os.path.exists(t_ckpt):
        t_cfg = cfg.get("transformer", {})
        t_enc = CNNEncoder(embed_dim=t_cfg.get("embed_dim", 512), fine_tune=False).to(device)
        t_dec = TransformerDecoderModel(
            vocab_size=len(vocab),
            embed_dim=t_cfg.get("embed_dim", 512),
            nhead=t_cfg.get("nhead", 8),
            num_layers=t_cfg.get("num_layers", 4),
            dim_feedforward=t_cfg.get("dim_feedforward", 2048),
            dropout=t_cfg.get("dropout", 0.1),
        ).to(device)
        load_checkpoint(t_ckpt, t_enc, t_dec, device=device)
        t_enc.eval()
        t_dec.eval()

    attn_dir = os.path.join(args.output_dir, "attention_maps")
    os.makedirs(attn_dir, exist_ok=True)
    records: list[dict[str, Any]] = []

    print(f"\n=== SO SÁNH SONG SONG ({len(selected_images)} ảnh | split={args.split} | device={device}) ===")
    for idx, img_name in enumerate(selected_images, 1):
        img_path = os.path.join(image_dir, img_name)
        pil_img = Image.open(img_path).convert("RGB")
        refs = refs_by_image[img_name][:5]

        # 1. Chạy nhánh Baseline (TV2)
        b_res = baseline_predictor.predict_with_details(pil_img, max_len=args.max_len)
        stem = os.path.splitext(img_name)[0]
        attn_path = os.path.join(attn_dir, f"attn_{idx:02d}_{stem}.png")
        b_res["attention_image"].save(attn_path)

        record: dict[str, Any] = {
            "image": img_name,
            "references": refs,
            "baseline": {
                "caption": b_res["caption"],
                "num_tokens": b_res["num_tokens"],
                "num_words": b_res["num_words"],
                "latency_ms": round(b_res["latency_ms"], 2),
                "attention_map_path": attn_path,
            },
        }

        print(f"\n[{idx}/{len(selected_images)}] Ảnh: {img_name}")
        for r_i, ref in enumerate(refs, 1):
            print(f"  Ref {r_i}     : {ref}")
        print(
            f"  Baseline  : {b_res['caption']} "
            f"(độ dài: {b_res['num_words']} từ / {b_res['num_tokens']} tokens | "
            f"tốc độ: {b_res['latency_ms']:.1f} ms | heatmap: {attn_path})"
        )

        # 2. Chạy nhánh Transformer (TV3) nếu sẵn sàng
        if t_enc is not None and t_dec is not None:
            t_res = _run_transformer_on_image(
                t_enc, t_dec, pil_img, vocab, device, beam_size=args.beam_size, max_len=args.max_len
            )
            strat = "Greedy" if args.beam_size <= 1 else f"Beam-{args.beam_size}"
            record["transformer"] = {
                "strategy": strat,
                "caption": t_res["caption"],
                "num_tokens": t_res["num_tokens"],
                "num_words": t_res["num_words"],
                "latency_ms": round(t_res["latency_ms"], 2),
            }
            print(
                f"  Transform.: {t_res['caption']} "
                f"(độ dài: {t_res['num_words']} từ / {t_res['num_tokens']} tokens | "
                f"tốc độ: {t_res['latency_ms']:.1f} ms | {strat})"
            )

        records.append(record)

    avg_b_len = sum(r["baseline"]["num_words"] for r in records) / len(records)
    avg_b_ms = sum(r["baseline"]["latency_ms"] for r in records) / len(records)
    summary: dict[str, Any] = {
        "num_images": len(records),
        "baseline_avg_words": round(avg_b_len, 2),
        "baseline_avg_latency_ms": round(avg_b_ms, 2),
    }
    if all("transformer" in r for r in records):
        summary["transformer_avg_words"] = round(
            sum(r["transformer"]["num_words"] for r in records) / len(records), 2
        )
        summary["transformer_avg_latency_ms"] = round(
            sum(r["transformer"]["latency_ms"] for r in records) / len(records), 2
        )

    json_path = os.path.join(args.output_dir, "comparison_report.json")
    md_path = os.path.join(args.output_dir, "comparison_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": records}, f, ensure_ascii=False, indent=2)
    _write_markdown_report(records, md_path)

    print("\n--- Tóm tắt Compare Models ---")
    print(f"  Baseline    : TB {summary['baseline_avg_words']} từ | TB {summary['baseline_avg_latency_ms']:.1f} ms/ảnh")
    if "transformer_avg_words" in summary:
        print(
            f"  Transformer : TB {summary['transformer_avg_words']} từ | "
            f"TB {summary['transformer_avg_latency_ms']:.1f} ms/ảnh"
        )
    print(f"  Đã lưu báo cáo tại: {json_path} và {md_path}")

    if tmp_ctx is not None:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
