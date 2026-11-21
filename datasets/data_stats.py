"""Thống kê định lượng tập dữ liệu UIT-ViIC cho báo cáo (Tuần 3 - Thành viên 1).

Chạy từ thư mục gốc repo:
    python -m datasets.data_stats --config configs/config.yaml

Kết quả:
    outputs/data_stats/data_stats.json   số liệu đầy đủ (cho script khác đọc lại)
    outputs/data_stats/data_stats.md     bảng Markdown để dán vào báo cáo
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from statistics import mean

import yaml

from datasets.vocab import Vocabulary

SPLIT_KEYS = {
    "train": "annotations_path",
    "val": "val_annotations_path",
    "test": "test_annotations_path",
}


def load_json(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_stats(rows: list[dict], vocab: Vocabulary) -> dict:
    """Thống kê 1 tập: ảnh, caption, độ dài câu (theo token sau tách từ) và <unk>."""
    per_image = Counter(r["image"] for r in rows)
    lengths, unk_tokens, total_tokens = [], Counter(), 0
    for r in rows:
        tokens = vocab.tokenize(r["caption"])
        lengths.append(len(tokens))
        total_tokens += len(tokens)
        unk_tokens.update(t for t in tokens if t not in vocab.stoi)

    caps = list(per_image.values())
    return {
        "num_images": len(per_image),
        "num_captions": len(rows),
        "captions_per_image": {"mean": round(mean(caps), 2), "min": min(caps), "max": max(caps)},
        "caption_length": {"mean": round(mean(lengths), 2), "min": min(lengths), "max": max(lengths)},
        "num_tokens": total_tokens,
        "unk_rate": round(sum(unk_tokens.values()) / total_tokens, 4),
        "top_unk_words": unk_tokens.most_common(15),
    }


def to_markdown(stats: dict, vocab_size: int) -> str:
    lines = [
        "| Tập | Số ảnh | Số caption | Caption/ảnh (TB, min–max) | Độ dài câu (TB, min–max) | Tỷ lệ <unk> |",
        "|---|---:|---:|---|---|---:|",
    ]
    for name, s in stats.items():
        c, l = s["captions_per_image"], s["caption_length"]
        lines.append(
            f"| {name} | {s['num_images']} | {s['num_captions']} "
            f"| {c['mean']} ({c['min']}–{c['max']}) | {l['mean']} ({l['min']}–{l['max']}) "
            f"| {s['unk_rate']:.2%} |"
        )
    lines.append("")
    lines.append(f"Kích thước từ điển (xây từ train, kể cả 4 token đặc biệt): **{vocab_size}**")
    lines.append("")
    lines.append("Độ dài câu tính theo số token sau khi tách từ bằng underthesea.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Thống kê dữ liệu UIT-ViIC")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out-dir", default="outputs/data_stats")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    vocab = Vocabulary()
    vocab.load(cfg["vocab_path"])

    stats = {}
    for name, key in SPLIT_KEYS.items():
        print(f"Đang thống kê tập {name}...")
        stats[name] = split_stats(load_json(cfg[key]), vocab)

    os.makedirs(args.out_dir, exist_ok=True)
    report = {"vocab_size": len(vocab), "splits": stats}
    with open(os.path.join(args.out_dir, "data_stats.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    md = to_markdown(stats, len(vocab))
    with open(os.path.join(args.out_dir, "data_stats.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")

    print("\n" + md)
    for name in ("val", "test"):
        words = ", ".join(f"{w} ({n})" for w, n in stats[name]["top_unk_words"][:10])
        print(f"\nTừ <unk> hay gặp nhất ở {name}: {words}")
    print(f"\nĐã lưu: {args.out_dir}/data_stats.json và data_stats.md")


if __name__ == "__main__":
    main()