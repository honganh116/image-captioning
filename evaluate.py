"""
Kịch bản đánh giá định lượng & đối sánh mô hình (Thành viên 3 - Tuần 4).

So sánh trực tiếp trên cùng tập kiểm thử (`captions_test.json` / `captions_val.json`)
theo các chỉ số BLEU-1, BLEU-2, BLEU-3, BLEU-4 và CIDEr-D (có đối chiếu `pycocoevalcap`):
  1. Baseline: CNN + Bahdanau Attention + LSTM (`checkpoints/baseline_best.pt`)
  2. Proposed Transformer — Greedy Search (k=1) (`checkpoints/transformer_best.pt`)
  3. Proposed Transformer — Beam Search (k=3, k=5) (`checkpoints/transformer_best.pt`)

Xuất kết quả:
  - `<output_dir>/eval_results.json`: Điểm số, độ trễ suy luận (ms/ảnh) & ví dụ định tính.
  - `<output_dir>/eval_comparison_table.tex`: Bảng LaTeX `booktabs` chuẩn hội nghị ACL.
  - `<output_dir>/eval_comparison_chart.png`: Biểu đồ cột so sánh BLEU-1..4 & CIDEr-D.

Cách chạy:
  - Đánh giá dữ liệu thật : python evaluate.py --config configs/config.yaml
  - So sánh nhiều beam     : python evaluate.py --config configs/config.yaml --beam-sizes 1 3 5
  - Chạy thử chế độ mock   : python evaluate.py --mock-dataset
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets.dataset import ImageCaptionDataset
from datasets.verify_data import filter_existing_images, load_annotations_safe
from datasets.vocab import Vocabulary
from metrics.evaluator import evaluate_captions
from models.baseline_lstm import LSTMDecoder
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from utils.checkpoints import load_checkpoint, save_checkpoint
from utils.experiment import create_mock_caption_dataset, decode_token_ids, load_config


def _group_references_by_image(annotations: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Gom danh sách các câu tham chiếu theo từng ảnh duy nhất."""
    refs: dict[str, list[str]] = {}
    for row in annotations:
        refs.setdefault(row["image"], []).append(row["caption"])
    return refs


@torch.no_grad()
def _infer_baseline(
    encoder: CNNEncoder,
    decoder: LSTMDecoder,
    dataset: ImageCaptionDataset,
    image_names: list[str],
    vocab: Vocabulary,
    device: torch.device,
    max_len: int,
) -> tuple[dict[str, str], float]:
    """Sinh câu từ Baseline LSTM + Bahdanau Attention và đo độ trễ trung bình (ms/ảnh)."""
    encoder.eval()
    decoder.eval()
    sos_idx = vocab.stoi["<sos>"]
    eos_idx = vocab.stoi["<eos>"]

    preds: dict[str, str] = {}
    start_t = time.perf_counter()
    for idx, img_name in enumerate(image_names):
        image_tensor, _ = dataset[idx]
        features = encoder(image_tensor.unsqueeze(0).to(device))
        token_ids, _ = decoder.generate(features, sos_idx=sos_idx, eos_idx=eos_idx, max_len=max_len)
        preds[img_name] = decode_token_ids(token_ids, vocab)
    elapsed_ms = ((time.perf_counter() - start_t) * 1000.0) / max(1, len(image_names))
    return preds, elapsed_ms


@torch.no_grad()
def _infer_transformer(
    encoder: CNNEncoder,
    decoder: TransformerDecoderModel,
    dataset: ImageCaptionDataset,
    image_names: list[str],
    vocab: Vocabulary,
    device: torch.device,
    beam_size: int,
    max_len: int,
    cached_encoded: list[torch.Tensor] | None = None,
    no_repeat_ngram_size: int = 0,
) -> tuple[dict[str, str], float]:
    """Sinh câu từ Transformer Decoder (Greedy hoặc Beam Search) và đo độ trễ trung bình (ms/ảnh)."""
    encoder.eval()
    decoder.eval()
    sos_idx = vocab.stoi["<sos>"]
    eos_idx = vocab.stoi["<eos>"]
    pad_idx = vocab.stoi["<pad>"]

    preds: dict[str, str] = {}
    start_t = time.perf_counter()
    for idx, img_name in enumerate(image_names):
        if cached_encoded is not None:
            features = cached_encoded[idx]
        else:
            image_tensor, _ = dataset[idx]
            features = encoder(image_tensor.unsqueeze(0).to(device))
        token_ids = decoder.generate(
            features,
            beam_size=beam_size,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_len=max_len,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        preds[img_name] = decode_token_ids(token_ids, vocab)
    elapsed_ms = ((time.perf_counter() - start_t) * 1000.0) / max(1, len(image_names))
    return preds, elapsed_ms


def _write_latex_table(rows: list[dict[str, Any]], save_path: str) -> None:
    """Xuất bảng so sánh định lượng theo chuẩn booktabs của hội nghị ACL."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Mô hình / Chiến lược} & \\textbf{BLEU-1} & \\textbf{BLEU-2} & \\textbf{BLEU-3} & \\textbf{BLEU-4} & \\textbf{CIDEr-D} & \\textbf{ms/ảnh} \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {row['BLEU-1']:.2f} & {row['BLEU-2']:.2f} & "
            f"{row['BLEU-3']:.2f} & {row['BLEU-4']:.2f} & {row['CIDEr-D']:.2f} & {row['latency_ms']:.1f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Kết quả đánh giá định lượng trên tập kiểm thử (BLEU-1..4 theo thang 0--100, CIDEr-D theo thang 0--10).}",
        "\\label{tab:eval_comparison}",
        "\\end{table}",
    ])
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _plot_comparison_chart(rows: list[dict[str, Any]], save_path: str) -> None:
    """Vẽ biểu đồ cột đối sánh BLEU-1..4 và CIDEr-D (nhân 10 về thang 0..100 khi vẽ chung hoặc 2 subplot)."""
    if not rows:
        return
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    labels = [r["label"] for r in rows]
    bleu_keys = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4"]
    x = np.arange(len(bleu_keys))
    width = 0.72 / max(1, len(rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]})

    for i, row in enumerate(rows):
        vals = [row[k] for k in bleu_keys]
        offset = (i - (len(rows) - 1) / 2.0) * width
        ax1.bar(x + offset, vals, width=width, label=row["label"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(bleu_keys)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("BLEU-1..4 Comparison")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    cider_vals = [r["CIDEr-D"] for r in rows]
    y_pos = np.arange(len(labels))
    ax2.bar(y_pos, cider_vals, width=0.55, color=["#4c72b0", "#55a868", "#c44e52", "#8172b3"][: len(rows)])
    ax2.set_xticks(y_pos)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax2.set_ylabel("CIDEr-D (0 - 10)")
    ax2.set_title("CIDEr-D Comparison")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def _prepare_mock_checkpoints(
    tmp_dir: str,
    vocab: Vocabulary,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[str, str]:
    """Tạo cặp checkpoint giả lập tạm thời để kiểm chứng toàn bộ pipeline `evaluate.py`."""
    vocab_size = len(vocab)
    b_cfg = cfg.get("baseline", cfg.get("model", {}))
    t_cfg = cfg.get("transformer", {})

    b_enc = CNNEncoder(embed_dim=b_cfg.get("embed_dim", 512), fine_tune=False).to(device)
    b_dec = LSTMDecoder(
        embed_dim=b_cfg.get("embed_dim", 512),
        decoder_dim=b_cfg.get("decoder_dim", 512),
        vocab_size=vocab_size,
        attention_dim=b_cfg.get("attention_dim", 256),
    ).to(device)
    b_ckpt = os.path.join(tmp_dir, "mock_baseline.pt")
    save_checkpoint(b_ckpt, b_enc, b_dec, torch.optim.Adam(b_dec.parameters()), epoch=1, val_loss=1.0, extra={"vocab_size": vocab_size})

    t_enc = CNNEncoder(embed_dim=t_cfg.get("embed_dim", 512), fine_tune=False).to(device)
    t_dec = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=t_cfg.get("embed_dim", 512),
        nhead=t_cfg.get("nhead", 8),
        num_layers=t_cfg.get("num_layers", 4),
        dim_feedforward=t_cfg.get("dim_feedforward", 2048),
    ).to(device)
    t_ckpt = os.path.join(tmp_dir, "mock_transformer.pt")
    save_checkpoint(t_ckpt, t_enc, t_dec, torch.optim.AdamW(t_dec.parameters()), epoch=1, val_loss=1.0, extra={"vocab_size": vocab_size})
    return b_ckpt, t_ckpt


def _load_eval_data(
    cfg: dict[str, Any],
    split: str,
    use_mock: bool,
    max_images: int | None,
    tmp_dir: str,
) -> tuple[str, dict[str, list[str]], Vocabulary]:
    """Nạp dữ liệu test/val và Vocabulary (hoặc dữ liệu mock khi chạy kiểm thử)."""
    data_cfg = cfg["data"]
    if use_mock:
        image_dir, train_ann, val_ann, test_ann, vocab = create_mock_caption_dataset(tmp_dir)
        raw_ann = test_ann + val_ann if split == "test" else val_ann
        refs_by_image = _group_references_by_image(raw_ann)
    else:
        split_key = "test_annotations_path" if split == "test" else "val_annotations_path"
        ann_path = data_cfg.get(split_key)
        annotations = load_annotations_safe(ann_path)
        if not annotations and split == "test":
            print("[Cảnh báo] Tập test chưa có/rỗng, fallback sang tập val_annotations_path.")
            annotations = load_annotations_safe(data_cfg.get("val_annotations_path"))
        if not annotations:
            raise FileNotFoundError(
                "Không tìm thấy dữ liệu đánh giá. Hãy kiểm tra `data/uit-viic/` hoặc chạy với `--mock-dataset`."
            )

        image_dir = data_cfg["image_dir"]
        annotations, missing = filter_existing_images(annotations, image_dir)
        if missing:
            print(f"[Cảnh báo] Đã bỏ qua {len(missing)} mẫu thiếu ảnh trong '{image_dir}'.")
        if not annotations:
            raise RuntimeError(f"Không có ảnh hợp lệ nào trong '{image_dir}'.")

        vocab_path = data_cfg["vocab_path"]
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Không tìm thấy file từ điển '{vocab_path}'.")
        vocab = Vocabulary(freq_threshold=data_cfg.get("freq_threshold", 3))
        vocab.load(vocab_path)
        refs_by_image = _group_references_by_image(annotations)

    if max_images and max_images > 0:
        selected_keys = list(refs_by_image.keys())[:max_images]
        refs_by_image = {k: refs_by_image[k] for k in selected_keys}

    return image_dir, refs_by_image, vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá định lượng BLEU-1..4 & CIDEr-D (Tuần 4)")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--baseline-ckpt", type=str, default=None, help="Đường dẫn checkpoint Baseline LSTM")
    parser.add_argument("--baseline-finetune-ckpt", type=str, default=None, help="Checkpoint Baseline Ablation (fine-tune layer4)")
    parser.add_argument("--transformer-ckpt", type=str, default=None, help="Đường dẫn checkpoint Proposed Transformer")
    parser.add_argument("--skip-baseline", action="store_true", help="Bỏ qua đánh giá Baseline")
    parser.add_argument("--skip-transformer", action="store_true", help="Bỏ qua đánh giá Transformer")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    parser.add_argument("--beam-sizes", type=int, nargs="+", default=[1, 3], help="Danh sách beam_size (1=Greedy)")
    parser.add_argument("--no-repeat-ngram", type=int, default=0, help="Chặn lặp n-gram khi sinh câu Transformer (0=tắt)")
    parser.add_argument("--max-len", type=int, default=25)
    parser.add_argument("--max-images", type=int, default=None, help="Giới hạn số ảnh đánh giá nhanh")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--no-pycocoevalcap", action="store_true", help="Tắt kiểm chứng chéo pycocoevalcap")
    parser.add_argument("--mock-dataset", action="store_true", help="Chạy thử end-to-end với dữ liệu/checkpoint giả lập")
    args = parser.parse_args()

    cfg = load_config(args.config)
    b_cfg = cfg.get("baseline", cfg.get("model", {}))
    t_cfg = cfg.get("transformer", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tmp_ctx = tempfile.TemporaryDirectory()
    image_dir, refs_by_image, vocab = _load_eval_data(
        cfg=cfg,
        split=args.split,
        use_mock=args.mock_dataset,
        max_images=args.max_images,
        tmp_dir=tmp_ctx.name,
    )

    if args.mock_dataset:
        baseline_ckpt, transformer_ckpt = _prepare_mock_checkpoints(tmp_ctx.name, vocab, cfg, device)
    else:
        baseline_ckpt = args.baseline_ckpt or b_cfg.get("checkpoint_path", "checkpoints/baseline_best.pt")
        transformer_ckpt = None if args.skip_transformer else (
            args.transformer_ckpt or t_cfg.get("checkpoint_path", "checkpoints/transformer_best.pt")
        )

    image_names = list(refs_by_image.keys())
    eval_dataset = ImageCaptionDataset(
        image_dir=image_dir,
        annotations=[{"image": img, "caption": refs_by_image[img][0]} for img in image_names],
        vocab=vocab,
    )

    vocab_size = len(vocab)
    verify_coco = not args.no_pycocoevalcap
    results_rows: list[dict[str, Any]] = []
    predictions_by_model: dict[str, dict[str, str]] = {}

    # 1. Đánh giá Baseline LSTM + Bahdanau Attention (và bản Ablation fine-tune nếu có)
    baseline_specs = [] if args.skip_baseline else [("Baseline (CNN+LSTM Attn)", baseline_ckpt)]
    if not args.skip_baseline and args.baseline_finetune_ckpt:
        baseline_specs.append(("Baseline (Fine-tune)", args.baseline_finetune_ckpt))

    for label, ckpt_path in baseline_specs:
        if not (ckpt_path and os.path.exists(ckpt_path)):
            print(f"[Bỏ qua] Không tìm thấy checkpoint Baseline tại '{ckpt_path}'.")
            continue
        b_enc = CNNEncoder(embed_dim=b_cfg.get("embed_dim", 512), fine_tune=False).to(device)
        b_dec = LSTMDecoder(
            embed_dim=b_cfg.get("embed_dim", 512),
            decoder_dim=b_cfg.get("decoder_dim", 512),
            vocab_size=vocab_size,
            attention_dim=b_cfg.get("attention_dim", 256),
        ).to(device)
        load_checkpoint(ckpt_path, b_enc, b_dec, device=device)

        preds, latency_ms = _infer_baseline(b_enc, b_dec, eval_dataset, image_names, vocab, device, args.max_len)
        metrics = evaluate_captions(refs_by_image, preds, verify_pycocoevalcap=verify_coco)
        total_params = sum(p.numel() for p in b_enc.parameters()) + sum(p.numel() for p in b_dec.parameters())
        results_rows.append({"label": label, "latency_ms": latency_ms, "total_params": total_params, **metrics})
        predictions_by_model[label] = preds

    # 2. Đánh giá Proposed Transformer với Greedy & Beam Search
    if args.skip_transformer:
        pass
    elif transformer_ckpt and os.path.exists(transformer_ckpt):
        t_enc = CNNEncoder(embed_dim=t_cfg.get("embed_dim", 512), fine_tune=False).to(device)
        t_dec = TransformerDecoderModel(
            vocab_size=vocab_size,
            embed_dim=t_cfg.get("embed_dim", 512),
            nhead=t_cfg.get("nhead", 8),
            num_layers=t_cfg.get("num_layers", 4),
            dim_feedforward=t_cfg.get("dim_feedforward", 2048),
            dropout=t_cfg.get("dropout", 0.1),
        ).to(device)
        load_checkpoint(transformer_ckpt, t_enc, t_dec, device=device)
        total_params = sum(p.numel() for p in t_enc.parameters()) + sum(p.numel() for p in t_dec.parameters())
        t_enc.eval()
        with torch.no_grad():
            t_cached_feats = [
                t_enc(eval_dataset[i][0].unsqueeze(0).to(device)) for i in range(len(image_names))
            ]

        for beam_k in args.beam_sizes:
            preds, latency_ms = _infer_transformer(
                t_enc,
                t_dec,
                eval_dataset,
                image_names,
                vocab,
                device,
                beam_size=beam_k,
                max_len=args.max_len,
                cached_encoded=t_cached_feats,
                no_repeat_ngram_size=args.no_repeat_ngram,
            )
            metrics = evaluate_captions(refs_by_image, preds, verify_pycocoevalcap=verify_coco)
            strat = "Greedy" if beam_k <= 1 else f"Beam-{beam_k}"
            label = f"Transformer ({strat})"
            results_rows.append({"label": label, "latency_ms": latency_ms, "total_params": total_params, **metrics})
            predictions_by_model[label] = preds
    else:
        print(f"[Bỏ qua] Không tìm thấy checkpoint Transformer tại '{transformer_ckpt}'.")

    if not results_rows:
        raise FileNotFoundError("Không có checkpoint hợp lệ nào để đánh giá.")

    # In bảng kết quả tổng hợp
    print("\n" + "=" * 96)
    print(f"BẢNG SO SÁNH ĐỊNH LƯỢNG ({len(image_names)} ảnh | split={args.split} | device={device})")
    print("=" * 96)
    print(f"{'Mô hình / Chiến lược':<28}{'BLEU-1':>9}{'BLEU-2':>9}{'BLEU-3':>9}{'BLEU-4':>9}{'CIDEr-D':>10}{'ms/ảnh':>10}")
    print("-" * 96)
    for r in results_rows:
        print(
            f"{r['label']:<28}"
            f"{r['BLEU-1']:>9.2f}{r['BLEU-2']:>9.2f}{r['BLEU-3']:>9.2f}{r['BLEU-4']:>9.2f}"
            f"{r['CIDEr-D']:>10.4f}{r['latency_ms']:>10.1f}"
        )
        if "MaxDiff_BLEU" in r and "Diff_CIDEr" in r:
            print(f"  -> Đối chiếu pycocoevalcap: MaxDiff_BLEU={r['MaxDiff_BLEU']:.6f}, Diff_CIDEr={r['Diff_CIDEr']:.6f}")
    print("=" * 96)

    qualitative_samples = [
        {
            "image": img_name,
            "references": refs_by_image[img_name],
            "predictions": {label: preds[img_name] for label, preds in predictions_by_model.items()},
        }
        for img_name in image_names[:10]
    ]

    os.makedirs(args.output_dir, exist_ok=True)
    results_json_path = os.path.join(args.output_dir, "eval_results.json")
    latex_path = os.path.join(args.output_dir, "eval_comparison_table.tex")
    chart_path = os.path.join(args.output_dir, "eval_comparison_chart.png")

    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": args.split,
                "num_images": len(image_names),
                "mock_dataset": bool(args.mock_dataset),
                "summary": results_rows,
                "qualitative_samples": qualitative_samples,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    _write_latex_table(results_rows, latex_path)
    _plot_comparison_chart(results_rows, chart_path)

    print(f"\nĐã lưu kết quả đánh giá tại:")
    print(f"  - JSON  : {results_json_path}")
    print(f"  - LaTeX : {latex_path}")
    print(f"  - Chart : {chart_path}")

    tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
