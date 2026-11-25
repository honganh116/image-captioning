"""
Module đóng gói hàm suy luận Baseline (CNNEncoder + BahdanauAttention + LSTMDecoder)
dùng chung cho Web Demo Gradio (`demo.py`) và kịch bản đối chứng (`compare_models.py`).
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from datasets.vocab import Vocabulary
from models.baseline_lstm import LSTMDecoder
from models.encoder import CNNEncoder
from utils.checkpoints import load_checkpoint
from utils.experiment import decode_token_ids, load_config
from utils.visualizer import render_attention_image

_PREDICTOR_CACHE: dict[tuple[str, str, str], "BaselinePredictor"] = {}


def get_image_transform() -> transforms.Compose:
    """Chuẩn hóa ảnh đầu vào khớp với pipeline huấn luyện UIT-ViIC."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _coerce_pil_image(image: Image.Image | np.ndarray | str) -> Image.Image:
    """Chuyển đổi đầu vào (PIL, numpy array từ Gradio hoặc đường dẫn file) về ảnh RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    raise TypeError(f"Không hỗ trợ kiểu ảnh đầu vào: {type(image)}")


class BaselinePredictor:
    """Bộ suy luận đã nạp sẵn trọng số Baseline để tái sử dụng nhanh trên Demo/Compare."""

    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        checkpoint_path: str | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.cfg = load_config(config_path)
        b_cfg = self.cfg.get("baseline", self.cfg.get("model", {}))
        data_cfg = self.cfg["data"]

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = checkpoint_path or b_cfg.get("checkpoint_path", "checkpoints/baseline_best.pt")
        vocab_path = data_cfg.get("vocab_path", "outputs/vocab.pkl")

        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Không tìm thấy từ điển tại '{vocab_path}'.")
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Không tìm thấy checkpoint Baseline tại '{self.checkpoint_path}'.")

        self.vocab = Vocabulary(freq_threshold=data_cfg.get("freq_threshold", 3))
        self.vocab.load(vocab_path)

        embed_dim = b_cfg.get("embed_dim", 512)
        self.encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(self.device)
        self.decoder = LSTMDecoder(
            embed_dim=embed_dim,
            decoder_dim=b_cfg.get("decoder_dim", 512),
            vocab_size=len(self.vocab),
            attention_dim=b_cfg.get("attention_dim", 256),
        ).to(self.device)

        load_checkpoint(self.checkpoint_path, self.encoder, self.decoder, device=self.device)
        self.encoder.eval()
        self.decoder.eval()
        self.transform = get_image_transform()

    @torch.no_grad()
    def predict_with_details(
        self,
        image: Image.Image | np.ndarray | str,
        max_len: int = 25,
    ) -> dict[str, Any]:
        """Sinh caption tiếng Việt, bản đồ nhiệt Attention và thông số độ trễ/độ dài."""
        pil_img = _coerce_pil_image(image)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        sos_idx = self.vocab.stoi["<sos>"]
        eos_idx = self.vocab.stoi["<eos>"]

        start_t = time.perf_counter()
        spatial_features = self.encoder.extract_spatial_features(tensor)
        encoder_out = self.encoder.project_features(spatial_features)
        token_ids, alphas = self.decoder.generate(
            encoder_out, sos_idx=sos_idx, eos_idx=eos_idx, max_len=max_len
        )
        latency_ms = (time.perf_counter() - start_t) * 1000.0

        caption_text = decode_token_ids(token_ids, self.vocab)
        words = [self.vocab.itos.get(tid, "<unk>") for tid in token_ids]
        attention_overlay_image = render_attention_image(pil_img, words, alphas)

        return {
            "caption": caption_text,
            "attention_image": attention_overlay_image,
            "token_ids": token_ids,
            "words": words,
            "alphas": alphas,
            "num_tokens": len(token_ids),
            "num_words": len(caption_text.split()),
            "latency_ms": latency_ms,
            "pooled_visual_feature": spatial_features.mean(dim=1).detach().cpu(),
        }

    def predict(
        self,
        image: Image.Image | np.ndarray | str,
        max_len: int = 25,
    ) -> tuple[str, Image.Image]:
        """Trả về `(caption_text, attention_overlay_image)` cho giao diện Gradio."""
        details = self.predict_with_details(image, max_len=max_len)
        return details["caption"], details["attention_image"]


def get_baseline_predictor(
    config_path: str = "configs/config.yaml",
    checkpoint_path: str | None = None,
    device: str | torch.device | None = None,
) -> BaselinePredictor:
    """Nạp và cache `BaselinePredictor` theo `(config, checkpoint, device)` để tránh nạp lại model."""
    resolved_dev = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_abs = os.path.abspath(config_path)
    ckpt_key = os.path.abspath(checkpoint_path) if checkpoint_path else "__default__"
    cache_key = (cfg_abs, ckpt_key, resolved_dev)

    if cache_key not in _PREDICTOR_CACHE:
        _PREDICTOR_CACHE[cache_key] = BaselinePredictor(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=resolved_dev,
        )
    return _PREDICTOR_CACHE[cache_key]


def predict_baseline(
    image: Image.Image | np.ndarray | str,
    config_path: str = "configs/config.yaml",
    checkpoint_path: str | None = None,
    max_len: int = 25,
) -> tuple[str, Image.Image]:
    """
    Hàm suy luận chuẩn hóa cho Web Demo (`demo.py`):
      - Input : 1 ảnh PIL bất kỳ
      - Output: `(caption_text, attention_overlay_image)` từ `checkpoints/baseline_best.pt`
    """
    predictor = get_baseline_predictor(config_path=config_path, checkpoint_path=checkpoint_path)
    return predictor.predict(image, max_len=max_len)
