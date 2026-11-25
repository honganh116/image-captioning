"""
Bộ phát hiện ảnh ngoài miền (Out-of-Domain Detector) nhẹ cho Web Demo Gradio (`demo.py`).

Kết hợp 3 tín hiệu chi phí gần như bằng 0 (tái sử dụng đặc trưng ResNet-50 đã trích xuất):
  1. ResNet-50 ImageNet-1K Head (1.000 lớp): nhận diện vật thể/ngữ cảnh thực tế của ảnh.
  2. Độ tương đồng Cosine với ngân hàng đặc trưng UIT-ViIC (nếu có cache `resnet50_uitviic.pt`).
  3. Độ tin cậy của Transformer Decoder (xác suất token trung bình & entropy) để chỉ ra
     hiện tượng tự tin quá mức (Overconfident Hallucination) khi gặp ảnh ngoài miền.
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
import torchvision.models as models

# Các lớp ImageNet xuất hiện phổ biến trong miền UIT-ViIC (thể thao & một số bối cảnh gần)
UIT_VIIC_SPORT_CATEGORIES: frozenset[str] = frozenset({
    "racket",
    "ballplayer",
    "soccer ball",
    "baseball",
    "rugby ball",
    "volleyball",
    "basketball",
    "tennis ball",
    "croquet ball",
    "football helmet",
    "scoreboard",
    "ping-pong ball",
    "ski",
    "surfboard",
    "skateboard",
    "balance beam",
    "horizontal bar",
    "parallel bars",
    "puck",
    "golf ball",
    "golfcart",
    "parachute",
    "unicycle",
    "paddle",
    "canoe",
    "mountain bike",
    "bicycle-built-for-two",
    "snowmobile",
    "bobsled",
})

_OOD_DETECTOR_CACHE: dict[str, "ResNetOODDetector"] = {}


def _load_imagenet_head() -> tuple[torch.Tensor, torch.Tensor, list[str]] | tuple[None, None, list[str]]:
    """Nạp trọng số lớp `fc` (2048 -> 1000) của ResNet-50 ImageNet-1K từ cache local."""
    try:
        weights = models.ResNet50_Weights.DEFAULT
        categories = list(weights.meta.get("categories", []))
        resnet = models.resnet50(weights=weights).eval()
        fc_weight = resnet.fc.weight.detach().float().cpu().clone()
        fc_bias = resnet.fc.bias.detach().float().cpu().clone()
        return fc_weight, fc_bias, categories
    except Exception:
        return None, None, []


def _load_domain_feature_bank(cache_path: str | None) -> torch.Tensor | None:
    """Nạp và chuẩn hóa L2 vector trung bình (N, 2048) từ cache đặc trưng UIT-ViIC."""
    if not cache_path or not os.path.exists(cache_path):
        return None
    try:
        loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict) or not loaded:
            return None
        pooled = torch.stack([v.float().mean(dim=0) for v in loaded.values()], dim=0)
        return F.normalize(pooled, dim=-1)
    except Exception:
        return None


class ResNetOODDetector:
    """Bộ kiểm tra mức độ phù hợp miền dữ liệu UIT-ViIC từ vector đặc trưng ResNet-50 (2048-d)."""

    def __init__(self, feature_cache_path: str | None = "outputs/cache/resnet50_uitviic.pt") -> None:
        self.feature_cache_path = feature_cache_path
        self.fc_weight, self.fc_bias, self.categories = _load_imagenet_head()
        self.domain_bank = _load_domain_feature_bank(feature_cache_path)
        self.sport_indices = [
            idx for idx, name in enumerate(self.categories) if name in UIT_VIIC_SPORT_CATEGORIES
        ]

    @torch.no_grad()
    def assess(
        self,
        pooled_feature: torch.Tensor,
        decoder_confidence: float | None = None,
        decoder_entropy: float | None = None,
    ) -> dict[str, Any]:
        """
        Đánh giá ảnh đầu vào có thuộc miền dữ liệu UIT-ViIC hay không.

        Args:
            pooled_feature: Tensor (1, 2048) hoặc (2048,) lấy từ `spatial_features.mean(dim=1)`.
            decoder_confidence: Xác suất trung bình của chuỗi token mà Transformer sinh ra.
            decoder_entropy: Entropy phân bố xác suất trung bình của Transformer Decoder.
        """
        vec = pooled_feature.detach().float().cpu()
        if vec.dim() == 1:
            vec = vec.unsqueeze(0)

        top5: list[tuple[str, float]] = []
        top1_label = "unknown"
        top1_prob = 0.0
        sport_hits: list[str] = []
        sport_prob_sum = 0.0

        if self.fc_weight is not None and self.fc_bias is not None and self.categories:
            logits = vec @ self.fc_weight.t() + self.fc_bias
            probs = F.softmax(logits, dim=-1)[0]
            top5_p, top5_i = torch.topk(probs, k=min(5, len(self.categories)))
            top5 = [(self.categories[i], float(p)) for p, i in zip(top5_p.tolist(), top5_i.tolist())]
            if top5:
                top1_label, top1_prob = top5[0]
            sport_hits = [label for label, _ in top5 if label in UIT_VIIC_SPORT_CATEGORIES]
            if self.sport_indices:
                sport_prob_sum = float(probs[self.sport_indices].sum().item())

        domain_sim_max: float | None = None
        domain_sim_top10: float | None = None
        if self.domain_bank is not None and self.domain_bank.size(0) > 0:
            vec_norm = F.normalize(vec, dim=-1)
            sims = (vec_norm @ self.domain_bank.t())[0]
            k = min(10, int(sims.numel()))
            top_vals = torch.topk(sims, k=k).values
            domain_sim_max = float(top_vals[0].item())
            domain_sim_top10 = float(top_vals.mean().item())

        status, reason = self._decide_status(
            domain_sim_top10=domain_sim_top10,
            sport_hits=sport_hits,
            sport_prob_sum=sport_prob_sum,
            top1_prob=top1_prob,
        )

        verdict_map = {
            "in_domain": "✅ Trong miền dữ liệu UIT-ViIC",
            "borderline": "⚠️ Cận miền / Bối cảnh hỗn hợp UIT-ViIC",
            "out_of_domain": "🚨 Cảnh báo: Ảnh ngoài miền UIT-ViIC (Out-of-Domain)",
        }

        return {
            "status": status,
            "is_ood": status == "out_of_domain",
            "verdict_label": verdict_map[status],
            "reason": reason,
            "imagenet_top3": top5[:3],
            "imagenet_top5": top5,
            "imagenet_top1_label": top1_label,
            "imagenet_top1_prob": top1_prob,
            "sport_hits": sport_hits,
            "sport_prob_sum": sport_prob_sum,
            "domain_sim_max": domain_sim_max,
            "domain_sim_top10": domain_sim_top10,
            "decoder_confidence": decoder_confidence,
            "decoder_entropy": decoder_entropy,
        }

    @staticmethod
    def _decide_status(
        domain_sim_top10: float | None,
        sport_hits: list[str],
        sport_prob_sum: float,
        top1_prob: float,
    ) -> tuple[str, str]:
        has_sport = bool(sport_hits)

        if domain_sim_top10 is not None:
            if domain_sim_top10 >= 0.52:
                return "in_domain", (
                    f"Độ tương đồng thị giác với tập UIT-ViIC cao (top10_sim={domain_sim_top10:.3f})."
                )
            if has_sport and top1_prob >= 0.08:
                return "in_domain", (
                    f"ResNet-50 ImageNet nhận diện đúng bối cảnh thể thao ({', '.join(sport_hits[:2])})."
                )
            if domain_sim_top10 < 0.42 and not has_sport:
                return "out_of_domain", (
                    f"Độ tương đồng miền thấp (top10_sim={domain_sim_top10:.3f} < 0.420) "
                    "và Top-5 ImageNet không có ngữ cảnh thể thao UIT-ViIC."
                )
            return "borderline", (
                f"Độ tương đồng miền ở mức trung bình (top10_sim={domain_sim_top10:.3f}); "
                "từ điển 678 từ của UIT-ViIC có thể mô tả chưa đầy đủ mọi chi tiết."
            )

        # Fallback khi không có file feature cache (vd. máy mới / môi trường kiểm thử)
        if has_sport and top1_prob >= 0.08:
            return "in_domain", (
                f"ResNet-50 ImageNet nhận diện rõ bối cảnh thể thao ({', '.join(sport_hits[:2])})."
            )
        if not has_sport and (top1_prob < 0.08 or sport_prob_sum < 0.02):
            return "out_of_domain", (
                "Top-5 ImageNet không chứa bối cảnh thể thao của UIT-ViIC "
                f"(xác suất ngữ cảnh thể thao = {sport_prob_sum * 100:.1f}%)."
            )
        return "borderline", "Tín hiệu ngữ cảnh thể thao yếu; chú thích chỉ mang tính tham khảo."


def get_ood_detector(feature_cache_path: str | None = "outputs/cache/resnet50_uitviic.pt") -> ResNetOODDetector:
    """Nạp và tái sử dụng `ResNetOODDetector` theo đường dẫn cache đặc trưng."""
    key = os.path.abspath(feature_cache_path) if feature_cache_path else "__none__"
    if key not in _OOD_DETECTOR_CACHE:
        _OOD_DETECTOR_CACHE[key] = ResNetOODDetector(feature_cache_path=feature_cache_path)
    return _OOD_DETECTOR_CACHE[key]


def format_ood_markdown(report: dict[str, Any]) -> str:
    """Định dạng báo cáo kiểm tra miền dữ liệu thành Markdown gọn gàng cho Gradio UI."""
    top3_str = (
        ", ".join(f"`{lbl}` ({prob * 100:.1f}%)" for lbl, prob in report.get("imagenet_top3", []))
        or "_(Không khả dụng)_"
    )
    parts = [
        f"**{report['verdict_label']}** — {report['reason']}",
        f"- **Nhận diện ResNet-50 ImageNet-1K (Top-3):** {top3_str}",
    ]
    if report.get("domain_sim_top10") is not None:
        parts.append(
            f"- **Độ tương đồng miền UIT-ViIC:** `top10_sim = {report['domain_sim_top10']:.3f}` "
            f"(ảnh gần nhất `max_sim = {report['domain_sim_max']:.3f}`)"
        )
    if report.get("decoder_confidence") is not None:
        conf_pct = report["decoder_confidence"] * 100.0
        ent = report.get("decoder_entropy", 0.0)
        note = ""
        if report.get("is_ood") and conf_pct >= 60.0:
            note = " *(⚠️ Decoder đang tự tin quá mức / Overconfident Hallucination trên ảnh ngoài miền)*"
        parts.append(
            f"- **Độ tin cậy Decoder:** `mean_prob = {conf_pct:.1f}%` | `entropy = {ent:.2f}`{note}"
        )
    if report.get("is_ood"):
        parts.append(
            "- **Gợi ý xử lý:** Mô hình chỉ được huấn luyện trên UIT-ViIC (678 từ, ~73% câu về tennis & bóng chày). "
            "Hãy thử ảnh thể thao UIT-ViIC ở mục **Ảnh mẫu** bên dưới để quan sát đúng năng lực mô hình."
        )
    return "\n".join(parts)
