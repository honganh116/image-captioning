"""Xây dựng từ điển từ tập train UIT-ViIC và lưu ra file .pkl.
Chạy từ thư mục gốc repo:  python -m datasets.build_vocab
"""
import argparse
import json
import os

import yaml

from datasets.vocab import Vocabulary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    # 1) Đọc caption tập train (chỉ train, không dùng val/test để tránh rò rỉ dữ liệu)
    with open(cfg["annotations_path"], encoding="utf-8") as f:
        annotations = json.load(f)
    captions = [a["caption"] for a in annotations]
    print(f"Số caption train: {len(captions)}")

    # 2) Xây vocab với ngưỡng lọc từ hiếm
    vocab = Vocabulary(freq_threshold=cfg["freq_threshold"])
    vocab.build_vocabulary(captions)

    # 3) Lưu file
    os.makedirs(os.path.dirname(cfg["vocab_path"]) or ".", exist_ok=True)
    vocab.save(cfg["vocab_path"])
    print(f"Kích thước vocab: {len(vocab)} -> đã lưu {cfg['vocab_path']}")

    # 4) Thống kê để đánh giá chất lượng vocab
    unk = vocab.stoi["<unk>"]
    total = n_unk = 0
    lengths = []
    for c in captions:
        ids = vocab.numericalize(c)
        total += len(ids)
        n_unk += ids.count(unk)
        lengths.append(len(ids))
    print(f"Tỉ lệ <unk> trên train: {n_unk / total:.2%}")
    print(f"Độ dài caption (token): TB {sum(lengths) / len(lengths):.1f}, dài nhất {max(lengths)}")
    print("Ví dụ 10 từ:", [vocab.itos[i] for i in range(4, 14)])

    # 5) Load lại để chắc chắn file không hỏng
    v2 = Vocabulary()
    v2.load(cfg["vocab_path"])
    assert len(v2) == len(vocab)
    assert v2.stoi["<pad>"] == 0, "<pad> phải có index 0"
    print("[PASS] vocab.pkl load lại khớp")


if __name__ == "__main__":
    main()