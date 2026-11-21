"""Chuẩn bị UIT-ViIC: khớp ảnh với COCO val2014, tải ảnh thiếu, xuất JSON phẳng.

Chỉ kiểm tra:  python prepare_uitviic.py --raw data/raw/UIT-ViIC --val2014 <thư mục val2014>
Thực hiện:     thêm --apply (copy ảnh có sẵn, tải ảnh thiếu qua coco_url)
"""
import argparse
import json
import shutil
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}


def load_split(raw_dir: Path, tag: str):
    path = raw_dir / f"uitviic_captions_{tag}.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    return images, data["annotations"]


def fetch(job):
    url, dst = job
    tmp = dst.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        tmp.replace(dst)
        return None
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return f"{url}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path, help="Thư mục chứa uitviic_captions_*.json")
    ap.add_argument("--val2014", required=True, type=Path, help="Thư mục chứa COCO_val2014_*.jpg")
    ap.add_argument("--out", default=Path("data/uit-viic"), type=Path)
    ap.add_argument("--apply", action="store_true", help="Copy/tải ảnh và ghi JSON")
    ap.add_argument("--only-val2014", action="store_true",
                    help="Không tải ảnh thiếu, bỏ các caption của ảnh không có trong val2014")
    args = ap.parse_args()

    image_dir = args.out / "images"
    all_images, flat = {}, {}
    print(f"{'split':<6}{'ảnh':>7}{'caption':>9}{'có trong val2014':>18}")
    for split, tag in SPLITS.items():
        images, annotations = load_split(args.raw, tag)
        all_images.update(images)
        found = sum((args.val2014 / f"COCO_val2014_{i:012d}.jpg").exists() for i in images)
        print(f"{split:<6}{len(images):>7}{len(annotations):>9}{found:>18}")
        per_image = Counter(a["image_id"] for a in annotations)
        print(f"       số caption/ảnh: {dict(sorted(Counter(per_image.values()).items()))}")
        flat[split] = [
            {"image": f"{a['image_id']:012d}.jpg", "caption": a["caption"].strip()}
            for a in annotations
            if len(a["caption"].split()) >= 3  # bỏ caption lỗi như "`", "]", "Ng"
        ]

    local = {i for i in all_images if (args.val2014 / f"COCO_val2014_{i:012d}.jpg").exists()}
    missing = set(all_images) - local
    print(f"\nTổng: {len(all_images)} ảnh | có sẵn {len(local)} | cần tải {len(missing)}")
    print(f"Ước tính dung lượng cần tải: ~{len(missing) * 164 / 1024:.0f} MB")

    if args.only_val2014:
        print("\nChế độ --only-val2014: chỉ giữ ảnh có trong val2014, không tải gì.")
        for split in flat:
            flat[split] = [r for r in flat[split] if int(r["image"][:-4]) in local]
            n_img = len({r["image"] for r in flat[split]})
            print(f"  {split:<6} còn {n_img} ảnh, {len(flat[split])} caption")
        all_images = {i: all_images[i] for i in local}
        missing = set()

    if not args.apply:
        print("Chưa ghi gì. Thêm --apply để thực hiện.")
        return

    image_dir.mkdir(parents=True, exist_ok=True)
    for i in local:
        dst = image_dir / f"{i:012d}.jpg"
        if not dst.exists():
            shutil.copy2(args.val2014 / f"COCO_val2014_{i:012d}.jpg", dst)

    jobs = [
        (all_images[i]["coco_url"], image_dir / f"{i:012d}.jpg")
        for i in missing
        if not (image_dir / f"{i:012d}.jpg").exists()
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        errors = [e for e in pool.map(fetch, jobs) if e]

    available_files = {p.name for p in image_dir.glob("*.jpg")}
    for split, rows in flat.items():
        valid_rows = [r for r in rows if r["image"] in available_files]
        dropped = len(rows) - len(valid_rows)
        if dropped > 0:
            print(f"  [Cảnh báo] {split}: lược bỏ {dropped} caption do ảnh tải lỗi/chưa tồn tại.")
        with open(args.out / f"captions_{split}.json", "w", encoding="utf-8") as f:
            json.dump(valid_rows, f, ensure_ascii=False, indent=1)

    on_disk = len(available_files)
    print(f"Xong: {on_disk}/{len(all_images)} ảnh trong {image_dir}")
    if errors:
        print(f"{len(errors)} ảnh tải lỗi, chạy lại lệnh để tải tiếp. Ví dụ: {errors[0]}")


if __name__ == "__main__":
    main()
