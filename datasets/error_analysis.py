"""Phân tích lỗi từ vựng & tách từ tiếng Việt trên tập test UIT-ViIC (Tuần 5 - Thành viên 1).

Ba nhóm lỗi:
  1. Từ ngoài từ điển (<unk>): câu tham chiếu chứa từ mô hình không thể sinh ra.
  2. Lỗi tách từ ghép của underthesea: từ ghép bị <unk> dù từng âm tiết đều có trong từ điển,
     hoặc cùng một cụm từ lúc bị nối "a_b", lúc lại tách "a b".
  3. Ảnh phức tạp / ghép nhiều khung (ảnh kép, poster, nhiều ô...).

Chạy từ thư mục gốc repo:
    python -m datasets.error_analysis --config configs/config.yaml \
        --eval-results outputs/eval_final/eval_results.json

Kết quả:
    outputs/error_analysis/error_analysis.json   số liệu đầy đủ
    outputs/error_analysis/error_analysis.md     bảng Markdown để dán vào báo cáo
"""
from __future__ import annotations
import re
import argparse
import json
import os
from collections import Counter, defaultdict

import yaml

from datasets.vocab import Vocabulary

SPLIT_KEYS = {
    "train": "annotations_path",
    "val": "val_annotations_path",
    "test": "test_annotations_path",
}

# Từ khóa trong câu tham chiếu cho thấy ảnh ghép nhiều khung / ảnh phức tạp
COMPLEX_KEYWORDS = [
    "kép", "giống nhau", "hai hình ảnh", "hai bức ảnh", "poster",
    "ghép", "nhiều ô", "nhiều hình ảnh", "bìa", "mô hình",
]


def load_json(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tokenize_split(rows: list[dict], vocab: Vocabulary) -> list[dict]:
    """Tách từ 1 lần cho mỗi câu (underthesea chậm nên không gọi lại nhiều lần)."""
    return [
        {"image": r["image"], "caption": r["caption"], "tokens": vocab.tokenize(r["caption"])}
        for r in rows
    ]


def find_unk_cases(items: list[dict], vocab: Vocabulary) -> tuple[list[dict], Counter]:
    """Nhóm 1: liệt kê ảnh có câu tham chiếu chứa từ <unk>."""
    per_image: dict[str, list[dict]] = defaultdict(list)
    unk_counter: Counter = Counter()
    for it in items:
        unks = [t for t in it["tokens"] if t not in vocab.stoi]
        if unks:
            per_image[it["image"]].append({"caption": it["caption"], "unk": unks})
            unk_counter.update(unks)
    cases = [
        {"image": img, "num_unk_captions": len(caps), "captions": caps}
        for img, caps in per_image.items()
    ]
    cases.sort(key=lambda c: (-c["num_unk_captions"], c["image"]))
    return cases, unk_counter


def find_segmentation_issues(items: list[dict], vocab: Vocabulary) -> dict:
    """Nhóm 2: lỗi tách từ ghép của underthesea."""
    # 2a. Từ ghép "a_b" bị <unk> nhưng mọi âm tiết a, b đều có trong từ điển
    merged_unk: dict[str, dict] = {}
    # 2b. Cùng cụm từ lúc nối "a_b", lúc tách "a" + "b" -> tách từ không nhất quán
    merged_count: Counter = Counter()
    split_count: Counter = Counter()

    compounds = {t for it in items for t in it["tokens"] if "_" in t}
    for it in items:
        toks = it["tokens"]
        for t in toks:
            if "_" not in t:
                continue
            merged_count[t] += 1
            parts = t.split("_")
            if t not in vocab.stoi and all(p in vocab.stoi for p in parts):
                entry = merged_unk.setdefault(t, {"count": 0, "examples": []})
                entry["count"] += 1
                if len(entry["examples"]) < 3:
                    entry["examples"].append({"image": it["image"], "caption": it["caption"]})
        for i in range(len(toks) - 1):
            pair = f"{toks[i]}_{toks[i + 1]}"
            if pair in compounds:
                split_count[pair] += 1

    inconsistent = [
        {"compound": c, "merged": merged_count[c], "split": split_count[c],
         "in_vocab_merged": c in vocab.stoi}
        for c in split_count
        if merged_count[c] > 0
    ]
    inconsistent.sort(key=lambda x: -(x["merged"] + x["split"]))
    return {
        "merged_unk": dict(sorted(merged_unk.items(), key=lambda kv: -kv[1]["count"])),
        "inconsistent": inconsistent,
    }


def find_complex_images(items: list[dict], extra_images: list[str]) -> list[dict]:
    """Nhóm 3: ảnh ghép nhiều khung / phức tạp dựa vào từ khóa trong câu tham chiếu."""
    hits: dict[str, dict] = {}
    for it in items:
        cap = it["caption"].lower()
        kws = [k for k in COMPLEX_KEYWORDS if re.search(rf"\b{re.escape(k)}\b", cap)]
        if kws or it["image"] in extra_images:
            entry = hits.setdefault(it["image"], {"image": it["image"], "keywords": set(), "captions": []})
            entry["keywords"].update(kws)
            entry["captions"].append(it["caption"])
    result = []
    for e in hits.values():
        e["keywords"] = sorted(e["keywords"])
        result.append(e)
    result.sort(key=lambda e: (-len(e["keywords"]), e["image"]))
    return result


def link_with_predictions(eval_results_path: str | None, items: list[dict], vocab: Vocabulary) -> list[dict]:
    """Gắn câu dự đoán của các mô hình (eval_results.json) với từ <unk> trong câu tham chiếu."""
    if not eval_results_path or not os.path.exists(eval_results_path):
        return []
    samples = load_json(eval_results_path).get("qualitative_samples", [])
    unk_by_image: dict[str, set] = defaultdict(set)
    for it in items:
        unk_by_image[it["image"]].update(t for t in it["tokens"] if t not in vocab.stoi)
    linked = []
    for s in samples:
        linked.append({
            "image": s["image"],
            "unk_in_references": sorted(unk_by_image.get(s["image"], set())),
            "predictions": s.get("predictions", {}),
        })
    return linked


def to_markdown(report: dict) -> str:
    L: list[str] = [f"# Phân tích lỗi từ vựng & tách từ — tập `{report['split']}`", ""]
    s = report["summary"]
    L += [
        f"- Số câu tham chiếu: **{s['num_captions']}**, số ảnh: **{s['num_images']}**",
        f"- Số câu chứa `<unk>`: **{s['num_unk_captions']}** ({s['unk_caption_rate']:.2%}), "
        f"trên **{s['num_unk_images']}** ảnh",
        "",
        "## 1. Từ ngoài từ điển (`<unk>`) hay gặp",
        "",
        "| Từ | Số lần |",
        "|---|---:|",
    ]
    L += [f"| {w} | {n} |" for w, n in report["top_unk_words"]]
    L += ["", "**Ảnh có nhiều câu chứa `<unk>` nhất:**", ""]
    for c in report["unk_cases"][:10]:
        words = sorted({w for cap in c["captions"] for w in cap["unk"]})
        L.append(f"- `{c['image']}` — {c['num_unk_captions']} câu, từ `<unk>`: {', '.join(words)}")

    seg = report["segmentation"]
    L += ["", "## 2. Lỗi tách từ ghép của underthesea", "",
          "**2a. Từ ghép bị `<unk>` dù từng âm tiết đều có trong từ điển:**", "",
          "| Từ ghép | Số lần | Ví dụ |", "|---|---:|---|"]
    for w, e in list(seg["merged_unk"].items())[:15]:
        ex = e["examples"][0]
        L.append(f"| {w} | {e['count']} | `{ex['image']}`: {ex['caption']} |")
    L += ["", "**2b. Cùng cụm từ bị tách không nhất quán (lúc nối, lúc tách):**", "",
          "| Cụm từ | Số lần nối `a_b` | Số lần tách `a b` | `a_b` có trong từ điển? |",
          "|---|---:|---:|:---:|"]
    for x in seg["inconsistent"][:15]:
        L.append(f"| {x['compound']} | {x['merged']} | {x['split']} | {'có' if x['in_vocab_merged'] else 'không'} |")

    L += ["", "## 3. Ảnh phức tạp / ghép nhiều khung", ""]
    for e in report["complex_images"]:
        kw = ", ".join(e["keywords"]) or "(chỉ định thủ công)"
        L.append(f"- `{e['image']}` — từ khóa: {kw}. Ví dụ: _{e['captions'][0]}_")

    if report["linked_predictions"]:
        L += ["", "## 4. Đối chiếu với câu dự đoán của mô hình (eval_results.json)", ""]
        for x in report["linked_predictions"]:
            unk = ", ".join(x["unk_in_references"]) or "—"
            L.append(f"### `{x['image']}` — từ `<unk>` trong tham chiếu: {unk}")
            for model, pred in x["predictions"].items():
                L.append(f"- **{model}:** {pred}")
            L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phân tích lỗi từ vựng & tách từ UIT-ViIC")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--split", default="test", choices=list(SPLIT_KEYS))
    ap.add_argument("--eval-results", default="outputs/eval_final/eval_results.json")
    ap.add_argument("--extra-complex", nargs="*", default=["000000123697.jpg", "000000319731.jpg"],
                    help="Ảnh phức tạp chỉ định thủ công (ngoài việc dò từ khóa)")
    ap.add_argument("--out-dir", default="outputs/error_analysis")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]
    vocab_path = cfg.get("vocab_path", "outputs/vocab.pkl")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Không tìm thấy từ điển '{vocab_path}'. Chạy 'python -m datasets.build_vocab' trước.")
    vocab = Vocabulary()
    vocab.load(vocab_path)

    rows = load_json(cfg[SPLIT_KEYS[args.split]])
    print(f"Đang tách từ {len(rows)} câu của tập {args.split} bằng underthesea...")
    items = tokenize_split(rows, vocab)

    unk_cases, unk_counter = find_unk_cases(items, vocab)
    num_unk_caps = sum(c["num_unk_captions"] for c in unk_cases)
    report = {
        "split": args.split,
        "summary": {
            "num_captions": len(items),
            "num_images": len({it["image"] for it in items}),
            "num_unk_captions": num_unk_caps,
            "unk_caption_rate": round(num_unk_caps / max(len(items), 1), 4),
            "num_unk_images": len(unk_cases),
        },
        "top_unk_words": unk_counter.most_common(20),
        "unk_cases": unk_cases,
        "segmentation": find_segmentation_issues(items, vocab),
        "complex_images": find_complex_images(items, args.extra_complex),
        "linked_predictions": link_with_predictions(args.eval_results, items, vocab),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "error_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    md = to_markdown(report)
    with open(os.path.join(args.out_dir, "error_analysis.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")

    s = report["summary"]
    print(f"Câu chứa <unk>: {s['num_unk_captions']}/{s['num_captions']} trên {s['num_unk_images']} ảnh")
    print(f"Từ ghép <unk> do tách từ: {len(report['segmentation']['merged_unk'])}, "
          f"cụm tách không nhất quán: {len(report['segmentation']['inconsistent'])}")
    print(f"Ảnh phức tạp/ghép khung: {len(report['complex_images'])}")
    print(f"Đã lưu: {args.out_dir}/error_analysis.json và error_analysis.md")


if __name__ == "__main__":
    main()