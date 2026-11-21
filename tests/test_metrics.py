"""
Kịch bản kiểm thử tự động Tuần 4 cho Thành viên 3:
Bộ chỉ số đánh giá (BLEU-1..4 tự cài đặt, CIDEr-D tự cài đặt) & Pipeline `evaluate.py`.

Kiểm thử:
  1. test_bleu_exact_and_edge_cases: Khớp 100%, câu rỗng, Brevity Penalty & độ lệch chuẩn xác.
  2. test_bleu_matches_pycocoevalcap: Đối chiếu BLEU-1..4 tự cài đặt với `pycocoevalcap.bleu.Bleu`.
  3. test_cider_matches_pycocoevalcap: Đối chiếu CIDEr-D tự cài đặt với `pycocoevalcap.cider.Cider`.
  4. test_unified_evaluator_vietnamese: Kiểm thử `evaluate_captions` với tách từ tiếng Việt đối xứng.
  5. test_evaluate_cli_end_to_end: Kiểm thử chạy trọn vẹn `evaluate.py --mock-dataset` và xuất JSON/LaTeX/PNG.

Chạy kiểm thử:
    python -m tests.test_metrics
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from metrics.bleu import compute_corpus_bleu
from metrics.cider import compute_cider_d
from metrics.evaluator import evaluate_captions, verify_against_pycocoevalcap


def test_bleu_exact_and_edge_cases() -> None:
    refs = [
        [["một", "chú", "chó", "đang", "chạy", "trên", "bãi", "cỏ"]],
        [["người", "đàn_ông", "đang", "đi", "xe_máy", "trên", "đường"]],
    ]
    # 1. Khớp hoàn toàn -> BLEU-1..4 = 100.0
    perfect = compute_corpus_bleu(refs, [refs[0][0], refs[1][0]])
    for k in range(1, 5):
        assert abs(perfect[f"BLEU-{k}"] - 100.0) < 1e-6, f"Khớp hoàn toàn phải đạt 100%, nhận {perfect}"

    # 2. Câu dự đoán ngắn hơn tham chiếu -> chịu Brevity Penalty < 100
    short_hyps = [["một", "chú", "chó", "đang"], ["người", "đàn_ông", "đang", "đi"]]
    short_scores = compute_corpus_bleu(refs, short_hyps)
    assert 0.0 < short_scores["BLEU-4"] < 100.0, f"Brevity Penalty phải giảm điểm BLEU-4: {short_scores}"

    # 3. Câu dự đoán rỗng -> 0.0
    empty_scores = compute_corpus_bleu(refs, [[], []])
    assert all(empty_scores[f"BLEU-{k}"] == 0.0 for k in range(1, 5))
    print("[PASS] 1/5: BLEU-1..4 xử lý chuẩn xác trường hợp khớp 100%, câu ngắn (BP) & câu rỗng")


def test_bleu_matches_pycocoevalcap() -> None:
    refs = [
        [
            ["một", "chú", "chó", "màu", "nâu", "đang", "chạy", "trên", "bãi", "cỏ", "xanh"],
            ["con", "chó", "nâu", "chạy", "nhảy", "ngoài", "công_viên"],
        ],
        [
            ["hai", "cầu_thủ", "đang", "tranh", "bóng", "trên", "sân", "cỏ"],
            ["cầu_thủ", "mặc", "áo", "đỏ", "đang", "đá", "bóng", "trên", "sân"],
        ],
        [
            ["người", "phụ_nữ", "đang", "đánh", "cầu_lông", "trong", "nhà_thi_đấu"],
            ["vận_động_viên", "nữ", "chơi", "cầu_lông", "trên", "sân"],
        ],
    ]
    hyps = [
        ["một", "chú", "chó", "màu", "nâu", "đang", "chạy", "trên", "cỏ"],
        ["hai", "cầu_thủ", "đang", "đá", "bóng", "trên", "sân", "cỏ"],
        ["người", "phụ_nữ", "chơi", "cầu_lông", "trong", "nhà_thi_đấu"],
    ]

    ours = compute_corpus_bleu(refs, hyps, max_n=4, smooth=False, scale_100=True)
    coco = verify_against_pycocoevalcap(refs, hyps)

    max_diff = max(abs(ours[f"BLEU-{k}"] - coco[f"PyCOCO_BLEU-{k}"]) for k in range(1, 5))
    assert max_diff < 1e-4, f"Sai lệch BLEU với pycocoevalcap quá lớn ({max_diff}): {ours} vs {coco}"
    print(f"[PASS] 2/5: BLEU-1..4 tự cài đặt khớp 100% với pycocoevalcap (max diff={max_diff:.2e})")


def test_cider_matches_pycocoevalcap() -> None:
    refs = [
        [
            ["một", "chú", "chó", "màu", "nâu", "đang", "chạy", "trên", "bãi", "cỏ", "xanh"],
            ["con", "chó", "nâu", "chạy", "nhảy", "ngoài", "công_viên"],
        ],
        [
            ["hai", "cầu_thủ", "đang", "tranh", "bóng", "trên", "sân", "cỏ"],
            ["cầu_thủ", "mặc", "áo", "đỏ", "đang", "đá", "bóng", "trên", "sân"],
        ],
        [
            ["người", "phụ_nữ", "đang", "đánh", "cầu_lông", "trong", "nhà_thi_đấu"],
            ["vận_động_viên", "nữ", "chơi", "cầu_lông", "trên", "sân"],
        ],
    ]
    hyps = [
        ["một", "chú", "chó", "màu", "nâu", "đang", "chạy", "trên", "cỏ"],
        ["hai", "cầu_thủ", "đang", "đá", "bóng", "trên", "sân", "cỏ"],
        ["người", "phụ_nữ", "chơi", "cầu_lông", "trong", "nhà_thi_đấu"],
    ]

    ours_mean, per_img = compute_cider_d(refs, hyps)
    coco = verify_against_pycocoevalcap(refs, hyps)
    diff = abs(ours_mean - coco["PyCOCO_CIDEr"])

    assert len(per_img) == len(refs)
    assert diff < 1e-4, f"Sai lệch CIDEr-D với pycocoevalcap quá lớn ({diff}): {ours_mean} vs {coco['PyCOCO_CIDEr']}"
    print(f"[PASS] 3/5: CIDEr-D tự cài đặt ({ours_mean:.4f}) khớp với pycocoevalcap (diff={diff:.2e})")


def test_unified_evaluator_vietnamese() -> None:
    refs_by_img = {
        "img1.jpg": [
            "Một cầu thủ bóng đá đang sút bóng trên sân cỏ.",
            "Cầu thủ mặc áo trắng đang đá bóng ngoài sân.",
        ],
        "img2.jpg": [
            "Hai người phụ nữ đang chơi cầu lông trong nhà thi đấu.",
            "Hai vận động viên nữ đánh cầu lông trên sân.",
        ],
    }
    hyps_by_img = {
        "img1.jpg": "Một cầu thủ đang sút bóng trên sân cỏ.",
        "img2.jpg": "Hai người phụ nữ đang đánh cầu lông trong nhà.",
    }

    metrics = evaluate_captions(refs_by_img, hyps_by_img, verify_pycocoevalcap=True)
    assert metrics["BLEU-1"] > 0 and metrics["CIDEr-D"] > 0
    assert metrics["MaxDiff_BLEU"] < 1e-4
    assert metrics["Diff_CIDEr"] < 1e-4
    print(
        f"[PASS] 4/5: Unified Evaluator tiếng Việt "
        f"(BLEU-4={metrics['BLEU-4']:.2f}, CIDEr-D={metrics['CIDEr-D']:.4f}, PyCOCO diff={metrics['Diff_CIDEr']:.2e})"
    )


def test_evaluate_cli_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        cmd = [
            sys.executable,
            "evaluate.py",
            "--mock-dataset",
            "--beam-sizes",
            "1",
            "3",
            "--output-dir",
            tmp_dir,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"evaluate.py thất bại:\n{proc.stdout}\n{proc.stderr}"

        json_path = os.path.join(tmp_dir, "eval_results.json")
        tex_path = os.path.join(tmp_dir, "eval_comparison_table.tex")
        chart_path = os.path.join(tmp_dir, "eval_comparison_chart.png")

        assert os.path.exists(json_path) and os.path.exists(tex_path) and os.path.exists(chart_path)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        labels = [row["label"] for row in data["summary"]]
        assert "Baseline (CNN+LSTM Attn)" in labels
        assert "Transformer (Greedy)" in labels
        assert "Transformer (Beam-3)" in labels
        print(f"[PASS] 5/5: Pipeline evaluate.py --mock-dataset xuất đủ JSON/LaTeX/PNG ({len(labels)} cấu hình)")


def main() -> None:
    print("=== Chạy bộ kiểm thử Metrics & Evaluation (Tuần 4 - Thành viên 3) ===")
    test_bleu_exact_and_edge_cases()
    test_bleu_matches_pycocoevalcap()
    test_cider_matches_pycocoevalcap()
    test_unified_evaluator_vietnamese()
    test_evaluate_cli_end_to_end()
    print("=== TẤT CẢ KIỂM THỬ TUẦN 4 CỦA THÀNH VIÊN 3 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
