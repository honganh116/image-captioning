"""
Kiểm thử công cụ kiểm tra & chốt dữ liệu (Phần 1 - Tuần 2):
  1. Kiểm tra tồn tại ảnh & lọc ảnh thiếu (`filter_existing_images`).
  2. Kiểm tra tách biệt theo ảnh (`split_by_image` và `audit_splits`).
  3. Phát hiện chính xác rò rỉ dữ liệu nếu train/val/test bị trùng ảnh.

Chạy kiểm thử:
    python -m tests.test_verify_data
"""
from __future__ import annotations

import os
import tempfile
from PIL import Image

from datasets.verify_data import audit_splits, filter_existing_images, split_by_image


def test_filter_existing_images() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        for name in ("img_1.jpg", "img_2.jpg"):
            Image.new("RGB", (64, 64)).save(os.path.join(tmp_dir, name))

        anns = [
            {"image": "img_1.jpg", "caption": "cap 1"},
            {"image": "img_1.jpg", "caption": "cap 2"},
            {"image": "img_2.jpg", "caption": "cap 3"},
            {"image": "missing_3.jpg", "caption": "cap 4"},
        ]
        valid, missing = filter_existing_images(anns, tmp_dir)
        assert len(valid) == 3, f"Kỳ vọng 3 caption hợp lệ, nhận {len(valid)}"
        assert missing == {"missing_3.jpg"}, f"Sai tập ảnh thiếu: {missing}"
    print("[PASS] 1/3: Kiểm tra ảnh tồn tại & lọc ảnh thiếu")


def test_split_by_image_disjoint() -> None:
    anns = []
    for i in range(10):
        for j in range(3):
            anns.append({"image": f"img_{i:02d}.jpg", "caption": f"câu {i}-{j}"})

    train_ann, val_ann = split_by_image(anns, val_split=0.2, seed=42)
    train_imgs = {x["image"] for x in train_ann}
    val_imgs = {x["image"] for x in val_ann}

    assert len(train_imgs & val_imgs) == 0, "Train và Val bị trùng ID ảnh!"
    assert len(train_ann) + len(val_ann) == len(anns)
    assert len(val_imgs) == 2 and len(train_imgs) == 8
    print("[PASS] 2/3: Chia tập theo ID ảnh bảo đảm 0% rò rỉ dữ liệu")


def test_audit_splits_detects_leakage() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
            Image.new("RGB", (64, 64)).save(os.path.join(tmp_dir, name))

        train_ann = [{"image": "a.jpg", "caption": "1"}, {"image": "b.jpg", "caption": "2"}]
        val_ann = [{"image": "c.jpg", "caption": "3"}]
        test_ann = [{"image": "d.jpg", "caption": "4"}]

        clean_report = audit_splits(train_ann, val_ann, test_ann, tmp_dir)
        assert clean_report["is_disjoint_by_image"] is True
        assert clean_report["splits"]["train"]["num_existing_images"] == 2
        assert clean_report["splits"]["train"]["num_missing_images"] == 0

        leaky_val = [{"image": "b.jpg", "caption": "rò rỉ"}, {"image": "c.jpg", "caption": "3"}]
        leaky_report = audit_splits(train_ann, leaky_val, test_ann, tmp_dir)
        assert leaky_report["is_disjoint_by_image"] is False
        assert leaky_report["overlaps"]["train_val"] == 1
    print("[PASS] 3/3: Audit splits thống kê đúng & phát hiện rò rỉ train-val-test")


def main() -> None:
    print("=== Kiểm thử Phần 1: Chốt dữ liệu & Kiểm tra tách biệt theo ảnh ===")
    test_filter_existing_images()
    test_split_by_image_disjoint()
    test_audit_splits_detects_leakage()
    print("=== TẤT CẢ KIỂM THỬ PHẦN 1 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
