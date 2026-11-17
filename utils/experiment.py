"""
Các hàm tiện ích dùng chung cho quy trình chuẩn bị dữ liệu chạy thử,
cắt tập con theo ảnh và lưu bằng chứng thực nghiệm của Baseline & Transformer.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Any

import yaml
from PIL import Image

from datasets.verify_data import (
    audit_splits,
    filter_existing_images,
    load_annotations_safe,
    print_audit_report,
    split_by_image,
)
from datasets.vocab import Vocabulary


def load_config(config_path: str) -> dict[str, Any]:
    """Đọc cấu hình YAML từ đường dẫn cho trước."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def decode_token_ids(token_ids: list[int], vocab: Vocabulary) -> str:
    """Chuyển danh sách token ID thành câu tiếng Việt bỏ token đặc biệt và dấu `_`."""
    special = {"<pad>", "<sos>", "<eos>"}
    words = [vocab.itos.get(idx, "<unk>") for idx in token_ids]
    words = [w.replace("_", " ") for w in words if w not in special]
    return " ".join(words)


def subset_by_image(annotations: list[dict[str, Any]], max_samples: int | None) -> list[dict[str, Any]]:
    """Cắt tập con theo nguyên ảnh để không làm vỡ cấu trúc multi-caption của một ảnh."""
    if not max_samples or max_samples >= len(annotations):
        return annotations
    selected: list[dict[str, Any]] = []
    by_image: dict[str, list[dict[str, Any]]] = {}
    for row in annotations:
        by_image.setdefault(row["image"], []).append(row)
    for rows in by_image.values():
        selected.extend(rows)
        if len(selected) >= max_samples:
            break
    return selected


def create_mock_caption_dataset(
    temp_dir: str,
) -> tuple[str, list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], Vocabulary]:
    """Tạo bộ dữ liệu giả lập tách biệt hoàn toàn theo ảnh khi dữ liệu thật chưa sẵn sàng."""
    img_dir = os.path.join(temp_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    train_samples = [
        ("mock_train_01.jpg", "một chú chó màu nâu đang chạy trên bãi cỏ xanh ."),
        ("mock_train_01.jpg", "con chó đang chơi đùa ngoài công viên dưới trời nắng ."),
        ("mock_train_02.jpg", "người đàn ông đang đi xe máy trên đường phố đông đúc ."),
        ("mock_train_02.jpg", "một chiếc xe máy chạy nhanh qua ngã tư đường ."),
        ("mock_train_03.jpg", "một đĩa thức ăn gồm cơm sườn và rau đặt trên bàn ."),
        ("mock_train_04.jpg", "nhóm sinh viên đang ngồi học bài trong thư viện ."),
        ("mock_train_05.jpg", "chiếc thuyền buồm nhỏ đang trôi trên mặt biển ."),
        ("mock_train_06.jpg", "con mèo trắng nằm ngủ trên ghế gỗ cạnh cửa sổ ."),
    ]
    val_samples = [
        ("mock_val_01.jpg", "một chú chó đang nằm trên bãi cỏ ."),
        ("mock_val_02.jpg", "chiếc thuyền nhỏ trôi trên mặt biển lúc hoàng hôn ."),
    ]
    test_samples = [
        ("mock_test_01.jpg", "người đàn ông ngồi trên ghế gỗ ngoài công viên ."),
    ]

    all_rows = train_samples + val_samples + test_samples
    for idx, (img_name, _) in enumerate(all_rows):
        p = os.path.join(img_dir, img_name)
        if not os.path.exists(p):
            img = Image.new("RGB", (224, 224), color=((idx * 37) % 255, 130, 180))
            img.save(p)

    train_ann = [{"image": img, "caption": cap} for img, cap in train_samples]
    val_ann = [{"image": img, "caption": cap} for img, cap in val_samples]
    test_ann = [{"image": img, "caption": cap} for img, cap in test_samples]

    vocab = Vocabulary(freq_threshold=1)
    vocab.build_vocabulary([item["caption"] for item in train_ann])
    return img_dir, train_ann, val_ann, test_ann, vocab


def prepare_training_splits(
    cfg: dict[str, Any],
    temp_mock_dir: str | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    allow_mock_fallback: bool = False,
) -> tuple[str, list[dict[str, str]], list[dict[str, str]], Vocabulary, dict[str, Any], bool]:
    """
    Nạp dữ liệu thật hoặc tạo dữ liệu mock, kiểm tra tồn tại ảnh và tách biệt theo ảnh.

    Returns:
        (image_dir, train_ann, val_ann, vocab, data_report, using_mock)
    """
    data_cfg = cfg["data"]
    real_data_ready = bool(
        load_annotations_safe(data_cfg.get("annotations_path"))
        and os.path.isdir(data_cfg.get("image_dir", ""))
    )

    using_mock = temp_mock_dir is not None and (not real_data_ready or allow_mock_fallback)
    if using_mock:
        image_dir, train_ann, val_ann, test_ann, vocab = create_mock_caption_dataset(temp_mock_dir)
    else:
        image_dir = data_cfg["image_dir"]
        train_ann = load_annotations_safe(data_cfg["annotations_path"])
        if not train_ann:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu train tại '{data_cfg['annotations_path']}'. "
                "Vui lòng chạy 'python datasets/prepare_uitviic.py --apply' hoặc truyền '--mock-dataset' để chạy thử."
            )
        if not os.path.isdir(image_dir):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục ảnh '{image_dir}'. "
                "Hãy tải/copy ảnh COCO vào thư mục này hoặc truyền '--mock-dataset' để chạy thử."
            )

        val_ann = load_annotations_safe(data_cfg.get("val_annotations_path"))
        test_ann = load_annotations_safe(data_cfg.get("test_annotations_path"))

        if not val_ann:
            train_ann, val_ann = split_by_image(train_ann, val_split=data_cfg.get("val_split", 0.1), seed=42)

        vocab = Vocabulary(freq_threshold=data_cfg.get("freq_threshold", 3))
        vocab_path = data_cfg["vocab_path"]
        if os.path.exists(vocab_path):
            vocab.load(vocab_path)
            print(f"Đã nạp vocab từ '{vocab_path}' ({len(vocab)} từ).")
        else:
            os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
            vocab.build_vocabulary([item["caption"] for item in train_ann])
            vocab.save(vocab_path)
            print(f"Đã xây dựng và lưu vocab mới tại '{vocab_path}' ({len(vocab)} từ).")

    train_ann = subset_by_image(train_ann, max_train_samples)
    val_ann = subset_by_image(val_ann, max_val_samples)

    data_report = audit_splits(train_ann, val_ann, test_ann, image_dir=image_dir)
    print_audit_report(data_report)
    assert data_report["is_disjoint_by_image"], (
        f"Phát hiện rò rỉ dữ liệu giữa các tập! Ví dụ: {data_report['overlaps']['examples']}"
    )

    train_ann, train_missing = filter_existing_images(train_ann, image_dir)
    val_ann, val_missing = filter_existing_images(val_ann, image_dir)
    if train_missing or val_missing:
        print(
            f"[Cảnh báo] Đã lọc bỏ mẫu thiếu ảnh "
            f"(train missing: {len(train_missing)}, val missing: {len(val_missing)})."
        )

    if not train_ann or not val_ann:
        raise RuntimeError("Không đủ ảnh tồn tại trong train hoặc val để bắt đầu huấn luyện.")

    return image_dir, train_ann, val_ann, vocab, data_report, using_mock


def save_experimental_evidence(
    evidence_dir: str,
    cfg: dict[str, Any],
    data_report: dict[str, Any],
    history: list[dict[str, Any]],
    checkpoint_path: str,
    loss_plot_path: str,
    sample_captions: list[dict[str, Any]],
    model_stats: dict[str, Any],
) -> None:
    """Lưu trọn bộ bằng chứng thực nghiệm (config, data audit, log loss JSON/CSV, sample captions)."""
    os.makedirs(evidence_dir, exist_ok=True)

    config_out = {
        "config": cfg,
        "model_stats": model_stats,
        "checkpoint_path": checkpoint_path,
        "loss_plot_path": loss_plot_path,
    }
    with open(os.path.join(evidence_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(config_out, f, ensure_ascii=False, indent=2)

    with open(os.path.join(evidence_dir, "data_audit.json"), "w", encoding="utf-8") as f:
        json.dump(data_report, f, ensure_ascii=False, indent=2)

    with open(os.path.join(evidence_dir, "train_val_loss.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    fieldnames = list(history[0].keys()) if history else ["epoch", "train_loss", "val_loss", "epoch_time_sec"]
    with open(os.path.join(evidence_dir, "train_val_loss.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)

    with open(os.path.join(evidence_dir, "sample_captions.json"), "w", encoding="utf-8") as f:
        json.dump(sample_captions, f, ensure_ascii=False, indent=2)

    with open(os.path.join(evidence_dir, "sample_captions.txt"), "w", encoding="utf-8") as f:
        for i, item in enumerate(sample_captions, 1):
            f.write(f"[{i}] Image: {item['image']}\n")
            if "predicted_caption" in item:
                f.write(f"    Predicted        : {item['predicted_caption']}\n")
            if "predicted_greedy" in item:
                f.write(f"    Predicted Greedy : {item['predicted_greedy']}\n")
            if "predicted_beam" in item:
                f.write(f"    Predicted Beam   : {item['predicted_beam']}\n")
            for gt in item.get("ground_truths", []):
                f.write(f"    GroundTruth      : {gt}\n")
            f.write("\n")
