"""
Cài đặt chỉ số đánh giá Corpus-level BLEU-1..4 từ đầu (Papineni et al., 2002)
cho bài toán Sinh chú thích ảnh tiếng Việt (Thành viên 3 - Tuần 4).

Các thành phần chính:
  1. extract_ngrams: Trích xuất đếm tần suất n-gram cấp độ câu.
  2. clipped_precision_counts: Cộng dồn tử số (clipped count) và mẫu số trên toàn bộ tập kiểm thử.
  3. closest_reference_length & brevity_penalty: Hệ số phạt câu ngắn (Brevity Penalty).
  4. compute_corpus_bleu: Tính BLEU-1, BLEU-2, BLEU-3, BLEU-4 (thang 0..100).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


def extract_ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    """Trích xuất Counter các n-gram độ dài `n` từ danh sách token."""
    if n <= 0 or len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def closest_reference_length(ref_lens: Sequence[int], hyp_len: int) -> int:
    """
    Chọn độ dài câu tham chiếu gần nhất với độ dài câu dự đoán `hyp_len`.
    Khi có hai độ dài cách đều nhau, ưu tiên độ dài ngắn hơn (quy chuẩn Papineni / NIST).
    """
    if not ref_lens:
        return 0
    return min(ref_lens, key=lambda r_len: (abs(r_len - hyp_len), r_len))


def brevity_penalty(c_len: int, r_len: int) -> float:
    """Tính Brevity Penalty: BP = 1 nếu c > r, exp(1 - r/c) nếu 0 < c <= r, 0 nếu c == 0."""
    if c_len == 0:
        return 0.0
    if c_len > r_len:
        return 1.0
    return math.exp(1.0 - float(r_len) / float(c_len))


def clipped_precision_counts(
    references: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
    n: int,
) -> tuple[int, int]:
    """
    Tính tổng số n-gram khớp có cắt ngưỡng (clipped count) và tổng số n-gram dự đoán bậc `n`
    trên toàn bộ tập dữ liệu.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Số lượng tập tham chiếu ({len(references)}) phải bằng số câu dự đoán ({len(hypotheses)})."
        )

    total_clipped = 0
    total_hyp_ngrams = 0

    for refs, hyp in zip(references, hypotheses):
        hyp_ngrams = extract_ngrams(hyp, n)
        if not hyp_ngrams:
            continue

        total_hyp_ngrams += sum(hyp_ngrams.values())

        max_ref_counts: Counter[tuple[str, ...]] = Counter()
        for ref in refs:
            ref_ngrams = extract_ngrams(ref, n)
            for ngram, count in ref_ngrams.items():
                if count > max_ref_counts[ngram]:
                    max_ref_counts[ngram] = count

        for ngram, count in hyp_ngrams.items():
            total_clipped += min(count, max_ref_counts[ngram])

    return total_clipped, total_hyp_ngrams


def compute_corpus_bleu(
    references: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: bool = False,
    scale_100: bool = True,
) -> dict[str, float]:
    """
    Tính các chỉ số BLEU-1 .. BLEU-`max_n` cấp độ corpus.

    Args:
        references: Danh sách N ảnh, mỗi ảnh gồm K câu tham chiếu dạng list[str] token.
        hypotheses: Danh sách N câu dự đoán dạng list[str] token.
        max_n: Bậc n-gram tối đa (mặc định 4 -> BLEU-1..BLEU-4).
        smooth: Nếu True, áp dụng làm trơn +1 (Chen & Cherry method1) khi tử số == 0.
        scale_100: Nếu True, trả về phần trăm [0, 100]; nếu False, trả về [0, 1].
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Số lượng tập tham chiếu ({len(references)}) và câu dự đoán ({len(hypotheses)}) không khớp."
        )
    if not hypotheses:
        return {f"BLEU-{k}": 0.0 for k in range(1, max_n + 1)}

    total_c = 0
    total_r = 0
    for refs, hyp in zip(references, hypotheses):
        hyp_len = len(hyp)
        total_c += hyp_len
        total_r += closest_reference_length([len(r) for r in refs], hyp_len)

    bp = brevity_penalty(total_c, total_r)

    precisions: list[float] = []
    for n in range(1, max_n + 1):
        clipped, denom = clipped_precision_counts(references, hypotheses, n)
        if denom == 0:
            precisions.append(0.0)
        elif clipped == 0:
            precisions.append((1.0 / (denom + 1.0)) if smooth else 0.0)
        else:
            precisions.append(float(clipped) / float(denom))

    factor = 100.0 if scale_100 else 1.0
    scores: dict[str, float] = {}
    for k in range(1, max_n + 1):
        sub_p = precisions[:k]
        if any(p <= 0.0 for p in sub_p):
            scores[f"BLEU-{k}"] = 0.0
        else:
            log_avg = sum(math.log(p) for p in sub_p) / float(k)
            scores[f"BLEU-{k}"] = bp * math.exp(log_avg) * factor

    return scores
