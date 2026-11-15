"""Xây dựng từ điển từ tập train UIT-ViIC và lưu ra file .pkl.
Chạy từ thư mục gốc repo:  python -m datasets.build_vocab
"""
import argparse
import json
import os

import yaml

from datasets.vocab import Vocabulary


def main():
    ap = argparse.ArgumentParser(description="Xây dựng từ điển Vocabulary từ chú thích UIT-ViIC")
    ap.add_argument("--config", default="configs/config.yaml", help="Đường dẫn file cấu hình config.yaml")
    ap.add_argument("--annotations", default=None, help="Đường dẫn file chú thích JSON tập train")
    ap.add_argument("--out", default=None, help="Đường dẫn lưu file vocab.pkl")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    # 1) Xác định đường dẫn annotations (ưu tiên tham số CLI -> config -> fallback uit-viic/)
    ann_path = args.annotations or cfg.get("annotations_path", "data/uit-viic/captions_train.json")
    if not os.path.exists(ann_path):
        if os.path.exists("uit-viic/captions_train.json"):
            print(f"[Fallback] Không tìm thấy '{ann_path}', sử dụng 'uit-viic/captions_train.json'.")
            ann_path = "uit-viic/captions_train.json"
        else:
            raise FileNotFoundError(
                f"Không tìm thấy file annotations tại: {ann_path}. "
                "Vui lòng chạy 'python datasets/prepare_uitviic.py' để chuẩn bị dữ liệu trước "
                "hoặc truyền tham số --annotations <path_to_json>."
            )

    # Đọc caption tập train (chỉ train, không dùng val/test để tránh rò rỉ dữ liệu)
    with open(ann_path, encoding="utf-8") as f:
        annotations = json.load(f)
    captions = [a["caption"] for a in annotations]
    print(f"Số caption train: {len(captions)}")

    # 2) Xây vocab với ngưỡng lọc từ hiếm
    freq_threshold = cfg.get("freq_threshold", 3)
    vocab = Vocabulary(freq_threshold=freq_threshold)
    vocab.build_vocabulary(captions)

    # 3) Lưu file
    vocab_path = args.out or cfg.get("vocab_path", "outputs/vocab.pkl")
    os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
    vocab.save(vocab_path)
    print(f"Kích thước vocab: {len(vocab)} -> đã lưu {vocab_path}")

    # Đồng thời lưu bản sao vào data/vocab.pkl nếu vocab_path nằm trong outputs/
    if "outputs" in vocab_path:
        alt_path = "data/vocab.pkl"
        os.makedirs(os.path.dirname(alt_path) or ".", exist_ok=True)
        vocab.save(alt_path)
        print(f"Đã lưu bản sao dự phòng tại: {alt_path}")

    # 4) Thống kê để đánh giá chất lượng vocab
    unk = vocab.stoi["<unk>"]
    total = n_unk = 0
    lengths = []
    for c in captions:
        ids = vocab.numericalize(c)
        total += len(ids)
        n_unk += ids.count(unk)
        lengths.append(len(ids))

    unk_rate = (n_unk / total) if total > 0 else 0.0
    avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0
    max_len = max(lengths) if lengths else 0
    print(f"Tỉ lệ <unk> trên train: {unk_rate:.2%}")
    print(f"Độ dài caption (token): TB {avg_len:.1f}, dài nhất {max_len}")
    sample_words = [vocab.itos[i] for i in range(4, min(14, len(vocab)))]
    print("Ví dụ các từ đầu tiên:", sample_words)

    # 5) Load lại để chắc chắn file không hỏng
    v2 = Vocabulary()
    v2.load(vocab_path)
    assert len(v2) == len(vocab)
    assert v2.stoi["<pad>"] == 0, "<pad> phải có index 0"
    print("[PASS] vocab.pkl load lại khớp 100%")


if __name__ == "__main__":
    main()
