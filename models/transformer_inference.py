"""
Module đóng gói hàm suy luận Proposed Transformer (CNNEncoder + Pre-LN TransformerDecoderModel)
dùng chung cho Web Demo Gradio (`demo.py`) và kịch bản đối chứng (`compare_models.py`).

Hỗ trợ:
  - Giải mã linh hoạt Greedy Search (`beam_size=1`) và Beam Search (`beam_size=2..5`, GNMT length penalty).
  - Trích xuất bản đồ nhiệt Multi-Head Cross-Attention (7x7) cho từng từ sinh ra (thread-safe cho Gradio).
  - Cache bộ suy luận theo `(config, checkpoint, device)` tránh nạp lại ResNet-50 & Transformer mỗi lượt gọi.
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from datasets.vocab import Vocabulary
from models.baseline_inference import _coerce_pil_image, get_image_transform
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from utils.checkpoints import load_checkpoint
from utils.experiment import decode_token_ids, load_config
from utils.visualizer import render_attention_image

_TRANSFORMER_CACHE: dict[tuple[str, str, str], "TransformerPredictor"] = {}


class TransformerPredictor:
    """Bộ suy luận đã nạp sẵn trọng số Proposed Transformer để tái sử dụng nhanh trên Demo/Compare."""

    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        checkpoint_path: str | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.cfg = load_config(config_path)
        t_cfg = self.cfg.get("transformer", {})
        data_cfg = self.cfg["data"]

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_path = checkpoint_path or t_cfg.get("checkpoint_path", "checkpoints/transformer_best.pt")
        vocab_path = data_cfg.get("vocab_path", "outputs/vocab.pkl")

        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Không tìm thấy từ điển tại '{vocab_path}'.")
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Không tìm thấy checkpoint Transformer tại '{self.checkpoint_path}'.")

        self.vocab = Vocabulary(freq_threshold=data_cfg.get("freq_threshold", 3))
        self.vocab.load(vocab_path)

        embed_dim = t_cfg.get("embed_dim", 512)
        self.encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(self.device)
        self.decoder = TransformerDecoderModel(
            vocab_size=len(self.vocab),
            embed_dim=embed_dim,
            nhead=t_cfg.get("nhead", 8),
            num_layers=t_cfg.get("num_layers", 4),
            dim_feedforward=t_cfg.get("dim_feedforward", 2048),
            dropout=t_cfg.get("dropout", 0.1),
        ).to(self.device)

        ckpt = load_checkpoint(self.checkpoint_path, self.encoder, self.decoder, device=self.device)
        ckpt_vocab = ckpt.get("vocab_size")
        if ckpt_vocab is not None and ckpt_vocab != len(self.vocab):
            raise ValueError(
                f"Lệch kích thước từ điển: checkpoint dùng {ckpt_vocab} từ nhưng '{vocab_path}' có {len(self.vocab)} từ."
            )

        self.encoder.eval()
        self.decoder.eval()
        self.transform = get_image_transform()

    @torch.no_grad()
    def predict_with_details(
        self,
        image: Image.Image | np.ndarray | str,
        beam_size: int = 3,
        max_len: int = 25,
        length_penalty_alpha: float = 0.7,
        no_repeat_ngram_size: int = 0,
        render_attention: bool = True,
    ) -> dict[str, Any]:
        """Sinh caption tiếng Việt (Greedy/Beam), trích Cross-Attention 7x7 và đo tốc độ."""
        pil_img = _coerce_pil_image(image)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        sos_idx = self.vocab.stoi["<sos>"]
        eos_idx = self.vocab.stoi["<eos>"]
        pad_idx = self.vocab.stoi["<pad>"]

        start_t = time.perf_counter()
        spatial_features = self.encoder.extract_spatial_features(tensor)
        memory = self.encoder.project_features(spatial_features)
        token_ids = self.decoder.generate(
            memory,
            beam_size=beam_size,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_len=max_len,
            length_penalty_alpha=length_penalty_alpha,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        latency_ms = (time.perf_counter() - start_t) * 1000.0

        token_confidence: float | None = None
        token_entropy: float | None = None
        if token_ids:
            seq = [sos_idx, *token_ids, eos_idx]
            tgt_in = torch.tensor([seq[:-1]], dtype=torch.long, device=self.device)
            tgt_out = torch.tensor(seq[1:], dtype=torch.long, device=self.device)
            dec_logits = self.decoder(memory=memory, tgt=tgt_in, pad_idx=pad_idx)[0]
            dec_probs = F.softmax(dec_logits, dim=-1)
            selected_probs = dec_probs[torch.arange(len(tgt_out), device=self.device), tgt_out]
            token_confidence = float(selected_probs.mean().item())
            token_entropy = float(-(dec_probs * torch.log(dec_probs + 1e-9)).sum(dim=-1).mean().item())

        caption_text = decode_token_ids(token_ids, self.vocab)
        words = [self.vocab.itos.get(tid, "<unk>") for tid in token_ids]
        alphas = self.decoder.extract_cross_attention(memory, token_ids, sos_idx=sos_idx, pad_idx=pad_idx)
        attention_overlay = render_attention_image(pil_img, words, alphas) if render_attention else None

        strategy = "Greedy" if beam_size <= 1 else f"Beam-{beam_size}"
        return {
            "strategy": strategy,
            "beam_size": beam_size,
            "caption": caption_text,
            "attention_image": attention_overlay,
            "token_ids": token_ids,
            "words": words,
            "alphas": alphas,
            "num_tokens": len(token_ids),
            "num_words": len(caption_text.split()),
            "latency_ms": latency_ms,
            "token_confidence": token_confidence,
            "token_entropy": token_entropy,
            "pooled_visual_feature": spatial_features.mean(dim=1).detach().cpu(),
        }

    def predict(
        self,
        image: Image.Image | np.ndarray | str,
        beam_size: int = 3,
        max_len: int = 25,
        length_penalty_alpha: float = 0.7,
        no_repeat_ngram_size: int = 0,
    ) -> tuple[str, Image.Image]:
        """Trả về `(caption_text, cross_attention_overlay_image)` cho giao diện Gradio."""
        details = self.predict_with_details(
            image,
            beam_size=beam_size,
            max_len=max_len,
            length_penalty_alpha=length_penalty_alpha,
            no_repeat_ngram_size=no_repeat_ngram_size,
            render_attention=True,
        )
        return details["caption"], details["attention_image"]


def get_transformer_predictor(
    config_path: str = "configs/config.yaml",
    checkpoint_path: str | None = None,
    device: str | torch.device | None = None,
) -> TransformerPredictor:
    """Nạp và cache `TransformerPredictor` theo `(config, checkpoint, device)`."""
    resolved_dev = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_abs = os.path.abspath(config_path)
    ckpt_key = os.path.abspath(checkpoint_path) if checkpoint_path else "__default__"
    cache_key = (cfg_abs, ckpt_key, resolved_dev)

    if cache_key not in _TRANSFORMER_CACHE:
        _TRANSFORMER_CACHE[cache_key] = TransformerPredictor(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=resolved_dev,
        )
    return _TRANSFORMER_CACHE[cache_key]


def predict_transformer(
    image: Image.Image | np.ndarray | str,
    beam_size: int = 3,
    config_path: str = "configs/config.yaml",
    checkpoint_path: str | None = None,
    max_len: int = 25,
    length_penalty_alpha: float = 0.7,
    no_repeat_ngram_size: int = 0,
) -> tuple[str, Image.Image]:
    """
    Hàm suy luận chuẩn hóa cho Web Demo (`demo.py`):
      - Input : 1 ảnh PIL / numpy / đường dẫn bất kỳ
      - Output: `(caption_text, cross_attention_overlay_image)` từ `checkpoints/transformer_best.pt`
    """
    predictor = get_transformer_predictor(config_path=config_path, checkpoint_path=checkpoint_path)
    return predictor.predict(
        image,
        beam_size=beam_size,
        max_len=max_len,
        length_penalty_alpha=length_penalty_alpha,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
