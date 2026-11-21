"""
Công cụ kiểm tra & chốt dữ liệu cho Baseline / Transformer (Phần 1 - Tuần 2).

Chức năng:
  1. Kiểm tra đường dẫn dữ liệu & từ điển theo `configs/config.yaml`.
  2. Kiểm tra file ảnh có thực sự tồn tại trong `image_dir`.
  3. Thống kê số ảnh duy nhất, số caption, số ảnh thiếu trên từng tập train / val / test.
  4. Kiểm tra giao tập ảnh giữa train-val, train-test, val-test để đảm bảo tách biệt theo ảnh (0% data leakage).
  5. Hỗ trợ chia train/val theo ID ảnh (`split_by_image`) khi tập val chưa có hoặc rỗng.

Chạy kiểm tra:
    python -m datasets.verify_data --config configs/config.yaml
    python -m datasets.verify_data --config configs/config.yaml --strict
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

import yaml

from datasets.vocab import Vocabulary


def load_annotations_safe(path: str | None) -> list[dict[str, Any]]:
    """Đọc file JSON annotations nếu tồn tại; trả về list rỗng nếu thiếu file."""
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def split_by_image(
    annotations: list[dict[str, Any]],
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Chia tập train/val theo ID ảnh duy nhất để bảo đảm không có ảnh nào
    xuất hiện đồng thời ở cả hai tập.
    """
    unique_images = list(dict.fromkeys(item["image"] for item in annotations))
    if len(unique_images) <= 1:
        return annotations, []

    rng = random.Random(seed)
    rng.shuffle(unique_images)
    val_count = max(1, min(len(unique_images) - 1, int(len(unique_images) * val_split)))
    val_images = set(unique_images[:val_count])

    train_ann = [item for item in annotations if item["image"] not in val_images]
    val_ann = [item for item in annotations if item["image"] in val_images]
    return train_ann, val_ann


def filter_existing_images(
    annotations: list[dict[str, Any]],
    image_dir: str,
) -> tuple[list[dict[str, Any]], set[str]]:
    """
    Kiểm tra ảnh trong `image_dir`, tách thành:
      - valid_annotations: các mẫu có ảnh tồn tại trên đĩa
      - missing_images   : tập tên file ảnh bị thiếu
    """
    valid: list[dict[str, Any]] = []
    missing: set[str] = set()
    dir_exists = os.path.isdir(image_dir)

    for item in annotations:
        img_name = item["image"]
        if dir_exists and os.path.exists(os.path.join(image_dir, img_name)):
            valid.append(item)
        else:
            missing.add(img_name)

    return valid, missing


def _summarize_split(annotations: list[dict[str, Any]], image_dir: str) -> dict[str, Any]:
    unique_imgs = {item["image"] for item in annotations}
    valid_ann, missing_imgs = filter_existing_images(annotations, image_dir)
    valid_imgs = unique_imgs - missing_imgs
    return {
        "num_captions": len(annotations),
        "num_unique_images": len(unique_imgs),
        "num_valid_captions": len(valid_ann),
        "num_existing_images": len(valid_imgs),
        "num_missing_images": len(missing_imgs),
        "missing_examples": sorted(missing_imgs)[:5],
        "avg_captions_per_image": round(len(annotations) / len(unique_imgs), 2) if unique_imgs else 0.0,
        "_image_set": unique_imgs,
    }


def audit_splits(
    train_ann: list[dict[str, Any]],
    val_ann: list[dict[str, Any]],
    test_ann: list[dict[str, Any]],
    image_dir: str,
) -> dict[str, Any]:
    """
    Thống kê chi tiết và kiểm tra tách biệt theo ảnh trên 3 tập train / val / test.
    """
    splits_raw = {"train": train_ann, "val": val_ann, "test": test_ann}
    split_stats: dict[str, dict[str, Any]] = {}
    image_sets: dict[str, set[str]] = {}

    for name, rows in splits_raw.items():
        summary = _summarize_split(rows, image_dir)
        image_sets[name] = summary.pop("_image_set")
        split_stats[name] = summary

    overlap_train_val = sorted(image_sets["train"] & image_sets["val"])
    overlap_train_test = sorted(image_sets["train"] & image_sets["test"])
    overlap_val_test = sorted(image_sets["val"] & image_sets["test"])

    has_leakage = bool(overlap_train_val or overlap_train_test or overlap_val_test)

    return {
        "image_dir": image_dir,
        "image_dir_exists": os.path.isdir(image_dir),
        "splits": split_stats,
        "overlaps": {
            "train_val": len(overlap_train_val),
            "train_test": len(overlap_train_test),
            "val_test": len(overlap_val_test),
            "examples": {
                "train_val": overlap_train_val[:5],
                "train_test": overlap_train_test[:5],
                "val_test": overlap_val_test[:5],
            },
        },
        "is_disjoint_by_image": not has_leakage,
    }


def print_audit_report(report: dict[str, Any], vocab_info: dict[str, Any] | None = None) -> None:
    """In báo cáo thống kê dữ liệu train-val-test rõ ràng ra console."""
    print("\n" + "=" * 78)
    print("BÁO CÁO KIỂM TRA & THỐNG KÊ DỮ LIỆU (TRAIN - VAL - TEST)")
    print("=" * 78)
    print(f"Thư mục ảnh : {report['image_dir']} (tồn tại: {report['image_dir_exists']})")
    if vocab_info is not None:
        print(
            f"Từ điển     : {vocab_info['path']} "
            f"(tồn tại: {vocab_info['exists']}, kích thước: {vocab_info['size']}, <pad>={vocab_info['pad_idx']})"
        )

    print("\n{:<8} {:>10} {:>10} {:>12} {:>12} {:>10}".format(
        "Tập", "Ảnh (JSON)", "Caption", "Ảnh tồn tại", "Ảnh thiếu", "Cap/Ảnh"
    ))
    print("-" * 70)
    for name in ("train", "val", "test"):
        s = report["splits"][name]
        print("{:<8} {:>10} {:>10} {:>12} {:>12} {:>10.2f}".format(
            name,
            s["num_unique_images"],
            s["num_captions"],
            s["num_existing_images"],
            s["num_missing_images"],
            s["avg_captions_per_image"],
        ))

    ov = report["overlaps"]
    total_samples = sum(report["splits"][k]["num_captions"] for k in ("train", "val", "test"))
    print("\nKiểm tra tách biệt theo ảnh (Image-level disjointness):")
    print(f"  - Giao train & val  : {ov['train_val']} ảnh")
    print(f"  - Giao train & test : {ov['train_test']} ảnh")
    print(f"  - Giao val   & test : {ov['val_test']} ảnh")
    if total_samples == 0:
        status_leak = "CHƯA CÓ DỮ LIỆU (cần đặt captions_*.json và thư mục ảnh vào đường dẫn cấu hình)"
    elif report["is_disjoint_by_image"]:
        status_leak = "ĐẠT (0% rò rỉ dữ liệu)"
    else:
        status_leak = "CẢNH BÁO: CÓ TRÙNG ẢNH GIỮA CÁC TẬP!"
    print(f"  => Kết luận: {status_leak}")
    print("=" * 78 + "\n")


def check_vocab(vocab_path: str) -> dict[str, Any]:
    """Kiểm tra file vocab.pkl nếu tồn tại."""
    info: dict[str, Any] = {"path": vocab_path, "exists": os.path.exists(vocab_path), "size": 0, "pad_idx": None}
    if info["exists"]:
        vocab = Vocabulary()
        vocab.load(vocab_path)
        info["size"] = len(vocab)
        info["pad_idx"] = vocab.stoi.get("<pad>")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra dữ liệu và đường dẫn cho Image Captioning")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--save-report", type=str, default=None, help="Lưu báo cáo JSON ra file")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Trả về mã lỗi != 0 nếu thiếu ảnh, thiếu tập train/val hoặc có rò rỉ ảnh giữa các tập.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    train_ann = load_annotations_safe(cfg.get("annotations_path"))
    val_ann = load_annotations_safe(cfg.get("val_annotations_path"))
    test_ann = load_annotations_safe(cfg.get("test_annotations_path"))

    # Nếu chưa có captions_val.json nhưng đã có train_ann -> mô phỏng chia theo ảnh để báo cáo
    used_fallback_split = False
    if train_ann and not val_ann:
        train_ann, val_ann = split_by_image(train_ann, val_split=cfg.get("val_split", 0.1), seed=42)
        used_fallback_split = True

    report = audit_splits(train_ann, val_ann, test_ann, image_dir=cfg.get("image_dir", ""))
    report["used_fallback_image_split"] = used_fallback_split
    report["paths"] = {
        "image_dir": cfg.get("image_dir"),
        "annotations_path": cfg.get("annotations_path"),
        "val_annotations_path": cfg.get("val_annotations_path"),
        "test_annotations_path": cfg.get("test_annotations_path"),
        "vocab_path": cfg.get("vocab_path"),
    }

    vocab_info = check_vocab(cfg.get("vocab_path", "outputs/vocab.pkl"))
    report["vocab"] = vocab_info
    print_audit_report(report, vocab_info=vocab_info)

    if args.save_report:
        os.makedirs(os.path.dirname(args.save_report) or ".", exist_ok=True)
        with open(args.save_report, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Đã lưu báo cáo kiểm tra dữ liệu tại: {args.save_report}")

    if args.strict:
        train_s = report["splits"]["train"]
        val_s = report["splits"]["val"]
        test_s = report["splits"]["test"]
        test_ok = test_s["num_captions"] == 0 or (
            test_s["num_valid_captions"] > 0 and test_s["num_missing_images"] == 0
        )
        alt_vocab_mismatch = False
        if vocab_info["exists"] and os.path.abspath(vocab_info["path"]) != os.path.abspath("data/vocab.pkl") and os.path.exists("data/vocab.pkl"):
            alt_v = Vocabulary()
            alt_v.load("data/vocab.pkl")
            if len(alt_v) != vocab_info["size"]:
                alt_vocab_mismatch = True
                print(
                    f"[Cảnh báo] Lệch kích thước giữa '{vocab_info['path']}' ({vocab_info['size']} từ) "
                    f"và 'data/vocab.pkl' ({len(alt_v)} từ)!"
                )
        ready = (
            report["is_disjoint_by_image"]
            and vocab_info["exists"]
            and not alt_vocab_mismatch
            and train_s["num_valid_captions"] > 0
            and val_s["num_valid_captions"] > 0
            and train_s["num_missing_images"] == 0
            and val_s["num_missing_images"] == 0
            and test_ok
        )
        if not ready:
            print("[STRICT FAIL] Dữ liệu chưa đạt điều kiện để huấn luyện chính thức.")
            return 1
        print("[STRICT PASS] Dữ liệu đã chốt và sẵn sàng 100% cho huấn luyện!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
