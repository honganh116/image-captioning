"""
Cài đặt chỉ số đánh giá CIDEr-D (Vedantam et al., 2015) từ đầu
cho bài toán Sinh chú thích ảnh tiếng Việt (Thành viên 3 - Tuần 4).

Công thức CIDEr-D chuẩn:
  - Tính Document Frequency df(g) trên tập các ảnh tham chiếu (mỗi ảnh tính 1 lần/n-gram).
  - Biểu diễn câu thành vector trọng số TF-IDF g^n(.) với IDF(g) = ln(N / max(1, df(g))).
  - Tính độ tương đồng cosine có cắt ngưỡng (clipped TF-IDF) giữa câu dự đoán và từng câu tham chiếu,
    nhân hệ số phạt chênh lệch độ dài dạng Gaussian exp(-delta^2 / (2 * sigma^2)) với sigma = 6.0,
    nhân 10 và lấy trung bình qua n = 1..4 và qua các câu tham chiếu của mỗi ảnh.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Sequence


def _precook_ngrams(tokens: Sequence[str], max_n: int = 4) -> dict[tuple[str, ...], int]:
    """Đếm toàn bộ n-gram từ 1 đến `max_n` trong một câu đã tách token."""
    counts: Counter[tuple[str, ...]] = Counter()
    length = len(tokens)
    for n in range(1, max_n + 1):
        if length < n:
            break
        for i in range(length - n + 1):
            counts[tuple(tokens[i : i + n])] += 1
    return dict(counts)


def _counts_to_tfidf_vec(
    counts: dict[tuple[str, ...], int],
    doc_freq: dict[tuple[str, ...], int],
    log_num_docs: float,
    max_n: int = 4,
) -> tuple[list[dict[tuple[str, ...], float]], list[float], int]:
    """
    Chuyển từ điển tần suất n-gram thành vector TF-IDF theo từng bậc n = 1..`max_n`,
    norm L2 từng bậc, và độ dài chuẩn hóa (tương thích hoàn toàn với pycocoevalcap).
    """
    vec: list[dict[tuple[str, ...], float]] = [defaultdict(float) for _ in range(max_n)]
    norm_sq = [0.0 for _ in range(max_n)]
    bigram_count = 0

    for ngram, tf in counts.items():
        n_idx = len(ngram) - 1
        if n_idx >= max_n:
            continue
        df = math.log(max(1.0, float(doc_freq.get(ngram, 0))))
        idf = log_num_docs - df
        weight = float(tf) * idf
        vec[n_idx][ngram] = weight
        norm_sq[n_idx] += weight * weight
        if n_idx == 1:
            bigram_count += tf

    norms = [math.sqrt(val) for val in norm_sq]
    return vec, norms, bigram_count


def _cider_d_similarity(
    vec_hyp: list[dict[tuple[str, ...], float]],
    vec_ref: list[dict[tuple[str, ...], float]],
    norm_hyp: list[float],
    norm_ref: list[float],
    len_hyp: int,
    len_ref: int,
    sigma: float = 6.0,
    max_n: int = 4,
) -> list[float]:
    """Tính độ tương đồng CIDEr-D theo từng bậc n-gram (cắt ngưỡng + phạt Gaussian độ dài)."""
    delta = float(len_hyp - len_ref)
    length_penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
    scores: list[float] = []

    for n_idx in range(max_n):
        dot = 0.0
        for ngram, hyp_w in vec_hyp[n_idx].items():
            ref_w = vec_ref[n_idx].get(ngram, 0.0)
            if ref_w != 0.0:
                dot += min(hyp_w, ref_w) * ref_w

        if norm_hyp[n_idx] > 0.0 and norm_ref[n_idx] > 0.0:
            dot /= norm_hyp[n_idx] * norm_ref[n_idx]

        scores.append(dot * length_penalty)

    return scores


def compute_cider_d(
    references: Sequence[Sequence[Sequence[str]]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
    sigma: float = 6.0,
) -> tuple[float, list[float]]:
    """
    Tính điểm CIDEr-D trung bình trên toàn tập dữ liệu và điểm chi tiết cho từng ảnh.

    Lưu ý: Theo định nghĩa IDF = ln(N / df), khi corpus chỉ có N = 1 ảnh thì ln(1) = 0;
    với tập đánh giá chuẩn (N >= 2 ảnh), kết quả khớp với `pycocoevalcap.cider.Cider`.

    Returns:
        (mean_score, per_image_scores) theo thang chuẩn CIDEr [0, 10].
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Số lượng tập tham chiếu ({len(references)}) và câu dự đoán ({len(hypotheses)}) không khớp."
        )
    if not hypotheses:
        return 0.0, []

    cooked_refs = [
        [_precook_ngrams(ref, max_n=max_n) for ref in refs]
        for refs in references
    ]
    cooked_hyps = [_precook_ngrams(hyp, max_n=max_n) for hyp in hypotheses]

    doc_freq: dict[tuple[str, ...], int] = defaultdict(int)
    for refs_for_img in cooked_refs:
        unique_ngrams = {ngram for ref_cnt in refs_for_img for ngram in ref_cnt}
        for ngram in unique_ngrams:
            doc_freq[ngram] += 1

    log_num_docs = math.log(float(len(cooked_refs)))
    per_image_scores: list[float] = []

    for hyp_cnt, refs_for_img in zip(cooked_hyps, cooked_refs):
        vec_hyp, norm_hyp, len_hyp = _counts_to_tfidf_vec(
            hyp_cnt, doc_freq, log_num_docs, max_n=max_n
        )
        if not refs_for_img:
            per_image_scores.append(0.0)
            continue

        accum = [0.0 for _ in range(max_n)]
        for ref_cnt in refs_for_img:
            vec_ref, norm_ref, len_ref = _counts_to_tfidf_vec(
                ref_cnt, doc_freq, log_num_docs, max_n=max_n
            )
            sim_scores = _cider_d_similarity(
                vec_hyp, vec_ref, norm_hyp, norm_ref, len_hyp, len_ref, sigma=sigma, max_n=max_n
            )
            for n_idx in range(max_n):
                accum[n_idx] += sim_scores[n_idx]

        score_avg = (sum(accum) / float(max_n)) / float(len(refs_for_img))
        per_image_scores.append(score_avg * 10.0)

    mean_score = sum(per_image_scores) / float(len(per_image_scores))
    return mean_score, per_image_scores
