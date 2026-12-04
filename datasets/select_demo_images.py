"""Chọn bộ 10–15 ảnh kiểm thử đại diện cho Web Demo & Báo cáo (Tuần 5 - Thành viên 1).

Ảnh được lấy từ tập test UIT-ViIC theo từng chủ đề. Các ảnh đã dùng trong compare_models.py /
eval_results.json được "ghim" trước để cả nhóm dùng thống nhất, sau đó tự động bổ sung cho đủ chỉ tiêu.

Chạy từ thư mục gốc repo:
    python -m datasets.select_demo_images --config configs/config.yaml

Kết quả:
    outputs/demo_samples/demo_samples.json   danh sách ảnh + chủ đề + 5 câu tham chiếu (+ dự đoán nếu có)
    outputs/demo_samples/demo_samples.md     bảng Markdown cho báo cáo
    outputs/demo_samples/images/             bản sao các ảnh đã chọn (để gửi nhóm / chèn báo cáo)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import defaultdict

import yaml

HARD = "Ảnh khó / nhiều vật thể / ghép khung"

# Chủ đề -> từ khóa trong câu tham chiếu (thứ tự ưu tiên khi gán chủ đề)
TOPIC_KEYWORDS = {
    "Bóng bầu dục": ["bầu dục"],
    "Bóng rổ": ["bóng rổ"],
    "Bóng đá": ["bóng đá", "quả banh"],
    "Bóng chày": ["bóng chày"],
    "Tennis": ["tennis", "quần vợt"],
}

# Chỉ tiêu số ảnh mỗi chủ đề (tổng 14). Tập test UIT-ViIC không có ảnh trượt ván.
QUOTA = {
    "Tennis": 3,
    "Bóng chày": 3,
    "Bóng đá": 2,
    "Bóng bầu dục": 1,
    "Bóng rổ": 1,
    HARD: 4,
}

# Ảnh đã dùng ở compare_models.py / eval_results.json -> ghim trước để nhóm dùng thống nhất
PINNED = {
    "000000319731.jpg": HARD,       # ảnh kép tennis
    "000000123697.jpg": HARD,       # poster ghép nhiều khung
    "000000520457.jpg": HARD,       # trẻ em + tấm bảng mô hình, hậu cảnh phức tạp
    "000000032603.jpg": HARD,       # thùng gỗ nhiều dụng cụ thể thao, nhiều <unk> nhất tập test
    "000000256884.jpg": "Tennis",
    "000000276420.jpg": "Tennis",
    "000000304473.jpg": "Bóng chày",
    "000000490268.jpg": "Bóng chày",
    "000000184371.jpg": "Bóng chày",
    "000000205086.jpg": "Bóng đá",
    "000000521865.jpg": "Bóng bầu dục",
}


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def guess_topic(captions: list[str]) -> str | None:
    """Gán chủ đề có nhiều câu tham chiếu chứa từ khóa nhất."""
    text = [c.lower() for c in captions]
    best, best_hits = None, 0
    for topic, kws in TOPIC_KEYWORDS.items():
        hits = sum(any(k in c for k in kws) for c in text)
        if hits > best_hits:
            best, best_hits = topic, hits
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Chọn ảnh kiểm thử đại diện cho Web Demo")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--eval-results", default="outputs/eval_final/eval_results.json")
    ap.add_argument("--out-dir", default="outputs/demo_samples")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]
    image_dir = cfg["image_dir"]

    refs: dict[str, list[str]] = defaultdict(list)
    for r in load_json(cfg["test_annotations_path"]):
        refs[r["image"]].append(r["caption"])

    preds = {}
    if os.path.exists(args.eval_results):
        for s in load_json(args.eval_results).get("qualitative_samples", []):
            preds[s["image"]] = s.get("predictions", {})

    chosen: list[dict] = []
    count = defaultdict(int)
    for img, topic in PINNED.items():
        if img in refs:
            chosen.append({"image": img, "topic": topic, "pinned": True})
            count[topic] += 1
        else:
            print(f"[Cảnh báo] Ảnh ghim {img} không có trong tập test — bỏ qua.")

    by_topic: dict[str, list[str]] = defaultdict(list)
    for img in sorted(refs):
        if img not in PINNED:
            topic = guess_topic(refs[img])
            if topic:
                by_topic[topic].append(img)

    rng = random.Random(args.seed)
    missing = []
    for topic, quota in QUOTA.items():
        pool = by_topic.get(topic, [])
        need = quota - count[topic]
        if need <= 0:
            continue
        picks = rng.sample(pool, min(need, len(pool)))
        for img in picks:
            chosen.append({"image": img, "topic": topic, "pinned": False})
            count[topic] += 1
        if count[topic] < quota:
            missing.append(f"{topic}: cần {quota}, test chỉ có {count[topic]}")

    order = list(QUOTA)
    chosen.sort(key=lambda c: (order.index(c["topic"]), c["image"]))
    for c in chosen:
        c["references"] = refs[c["image"]]
        c["predictions"] = preds.get(c["image"], {})
        c["exists"] = os.path.exists(os.path.join(image_dir, c["image"]))

    out_img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    for c in chosen:
        if c["exists"]:
            shutil.copy2(os.path.join(image_dir, c["image"]), out_img_dir)

    with open(os.path.join(args.out_dir, "demo_samples.json"), "w", encoding="utf-8") as f:
        json.dump({"images": chosen, "missing_topics": missing}, f, ensure_ascii=False, indent=2)

    lines = ["| # | Ảnh | Chủ đề | Câu tham chiếu (1/5) |", "|---:|---|---|---|"]
    for i, c in enumerate(chosen, 1):
        lines.append(f"| {i} | `{c['image']}` | {c['topic']} | {c['references'][0]} |")
    if missing:
        lines += ["", "**Chủ đề thiếu ảnh trong tập test:** " + "; ".join(missing)]
    with open(os.path.join(args.out_dir, "demo_samples.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nĐã chọn {len(chosen)} ảnh. Đã lưu vào {args.out_dir}/")
    print("Danh sách để dán vào DEFAULT_EXAMPLE_IMAGES trong demo.py:")
    print(json.dumps([c["image"] for c in chosen], indent=4))


if __name__ == "__main__":
    main()