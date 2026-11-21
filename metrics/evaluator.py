"""
Module tổng hợp đánh giá chất lượng sinh chú thích ảnh tiếng Việt (Thành viên 3 - Tuần 4):
  - Kết nối `metrics/bleu.py` (BLEU-1..4 tự cài đặt) và `metrics/cider.py` (CIDEr-D tự cài đặt).
  - Hỗ trợ kiểm chứng chéo với `pycocoevalcap` (nếu đã cài đặt) và `nltk.translate.bleu_score`.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

from metrics.bleu import compute_corpus_bleu
from metrics.cider import compute_cider_d


def default_tokenize(text: str) -> list[str]:
    """
    Tách từ tiếng Việt đồng nhất cho cả câu tham chiếu và câu dự đoán.
    Ưu tiên `Vocabulary.tokenize` (underthesea); fallback tách khoảng trắng nếu thiếu thư viện.
    """
    try:
        from datasets.vocab import Vocabulary

        return Vocabulary.tokenize(text)
    except Exception:
        return text.lower().strip().split()


def compute_bleu_scores(references: list[list[list[str]]], hypotheses: list[list[str]]) -> dict[str, float]:
    """Hàm tương thích ngược tính BLEU-1..4 bằng NLTK."""
    smooth = SmoothingFunction().method1
    b1 = corpus_bleu(references, hypotheses, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    b2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    b3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)
    b4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    return {
        "BLEU-1": b1 * 100.0,
        "BLEU-2": b2 * 100.0,
        "BLEU-3": b3 * 100.0,
        "BLEU-4": b4 * 100.0,
    }


def verify_against_pycocoevalcap(
    references_tok: Sequence[Sequence[Sequence[str]]],
    hypotheses_tok: Sequence[Sequence[str]],
) -> dict[str, float]:
    """
    Tính BLEU-1..4 và CIDEr bằng `pycocoevalcap` để đối chiếu độ chính xác
    của module tự cài đặt `metrics/bleu.py` và `metrics/cider.py`.
    """
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

    gts = {idx: [" ".join(ref) for ref in refs] for idx, refs in enumerate(references_tok)}
    res = {idx: [" ".join(hyp)] for idx, hyp in enumerate(hypotheses_tok)}

    bleu_vals, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider_val, _ = Cider().compute_score(gts, res)

    return {
        "PyCOCO_BLEU-1": float(bleu_vals[0]) * 100.0,
        "PyCOCO_BLEU-2": float(bleu_vals[1]) * 100.0,
        "PyCOCO_BLEU-3": float(bleu_vals[2]) * 100.0,
        "PyCOCO_BLEU-4": float(bleu_vals[3]) * 100.0,
        "PyCOCO_CIDEr": float(cider_val),
    }


def evaluate_captions(
    references_by_image: Mapping[str, Sequence[str]],
    hypotheses_by_image: Mapping[str, str],
    tokenize_fn: Callable[[str], list[str]] | None = None,
    verify_pycocoevalcap: bool = False,
) -> dict[str, float]:
    """
    Đánh giá bộ dự đoán câu mô tả trên tập ảnh dùng chung.

    Args:
        references_by_image: `{image_id: [ref_caption_1, ..., ref_caption_k]}`.
        hypotheses_by_image: `{image_id: predicted_caption}`.
        tokenize_fn: Hàm tách token áp dụng đối xứng cho cả tham chiếu và dự đoán.
        verify_pycocoevalcap: Có đối chiếu với `pycocoevalcap` hay không.
    """
    tok = tokenize_fn or default_tokenize
    image_ids = [img for img in references_by_image if img in hypotheses_by_image]
    if not image_ids:
        raise ValueError("Không có ID ảnh nào trùng khớp giữa tập tham chiếu và tập dự đoán.")

    refs_tok = [[tok(cap) for cap in references_by_image[img]] for img in image_ids]
    hyps_tok = [tok(hypotheses_by_image[img]) for img in image_ids]

    metrics = compute_corpus_bleu(refs_tok, hyps_tok, max_n=4, smooth=False, scale_100=True)
    cider_mean, _ = compute_cider_d(refs_tok, hyps_tok)
    metrics["CIDEr-D"] = cider_mean

    if verify_pycocoevalcap:
        try:
            coco_scores = verify_against_pycocoevalcap(refs_tok, hyps_tok)
            metrics.update(coco_scores)
            metrics["MaxDiff_BLEU"] = max(
                abs(metrics[f"BLEU-{k}"] - coco_scores[f"PyCOCO_BLEU-{k}"]) for k in range(1, 5)
            )
            metrics["Diff_CIDEr"] = abs(metrics["CIDEr-D"] - coco_scores["PyCOCO_CIDEr"])
        except Exception as exc:
            metrics["PyCOCO_Error"] = str(exc)  # type: ignore[assignment]

    return metrics
