"""
Kịch bản kiểm thử tự động Tuần 5 cho Thành viên 3:
  1. `TransformerDecoderModel.extract_cross_attention`: Trích xuất bản đồ Cross-Attention (49 vùng, tổng = 1).
  2. `models/transformer_inference.py`: Kiểm tra `TransformerPredictor` & `predict_transformer` (Greedy, Beam-3, RGBA).
  3. `demo.run_caption_inference`: Kiểm tra 3 chế độ Demo (So sánh cả hai, chỉ Transformer, chỉ Baseline).
  4. `compare_models.py`: Kiểm tra xuất đầy đủ JSON/MD, Baseline Attention, Transformer Cross-Attention & Comparison Cards.

Chạy kiểm thử:
    python -m tests.test_demo
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import torch
import yaml
from PIL import Image

from datasets.dataset import ImageCaptionDataset
from datasets.vocab import Vocabulary
from demo import (
    MODE_BASELINE,
    MODE_BOTH,
    MODE_TRANSFORMER,
    run_caption_inference,
    run_caption_inference_with_ood,
)
from models.baseline_lstm import LSTMDecoder
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from models.transformer_inference import TransformerPredictor, predict_transformer
from utils.checkpoints import save_checkpoint
from utils.ood_detector import ResNetOODDetector, format_ood_markdown


def test_transformer_cross_attention_extraction() -> None:
    decoder = TransformerDecoderModel(
        vocab_size=40, embed_dim=128, nhead=4, num_layers=2, dim_feedforward=256
    )
    decoder.eval()
    memory = torch.randn(1, 49, 128)
    tokens = [5, 8, 12, 19]
    alphas = decoder.extract_cross_attention(memory, tokens, sos_idx=1, pad_idx=0)

    assert len(alphas) == len(tokens)
    for alpha in alphas:
        assert alpha.shape == (49,), f"Sai shape Cross-Attention: {alpha.shape}"
        assert abs(alpha.sum().item() - 1.0) < 1e-4, f"Tổng trọng số chú ý phải = 1.0, nhận {alpha.sum().item()}"
    assert decoder.extract_cross_attention(memory, [], sos_idx=1, pad_idx=0) == []
    print("[PASS] 1/7: TransformerDecoderModel.extract_cross_attention (49 vùng 7x7, tổng xác suất = 1.0)")


def test_transformer_predictor_and_demo_modes() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary([
            "một người phụ nữ đang chơi tennis trên sân cỏ .",
            "cầu thủ bóng chày đang ném quả bóng .",
        ])
        vocab_path = os.path.join(tmp_dir, "vocab.pkl")
        vocab.save(vocab_path)

        b_ckpt = os.path.join(tmp_dir, "baseline_mock.pt")
        b_enc = CNNEncoder(embed_dim=128, fine_tune=False)
        b_dec = LSTMDecoder(embed_dim=128, decoder_dim=128, vocab_size=len(vocab), attention_dim=64)
        save_checkpoint(b_ckpt, b_enc, b_dec, torch.optim.Adam(b_dec.parameters()), 1, 1.0, extra={"vocab_size": len(vocab)})

        t_ckpt = os.path.join(tmp_dir, "transformer_mock.pt")
        t_enc = CNNEncoder(embed_dim=128, fine_tune=False)
        t_dec = TransformerDecoderModel(
            vocab_size=len(vocab), embed_dim=128, nhead=4, num_layers=2, dim_feedforward=256
        )
        save_checkpoint(t_ckpt, t_enc, t_dec, torch.optim.AdamW(t_dec.parameters()), 1, 1.0, extra={"vocab_size": len(vocab)})

        cfg = {
            "data": {"vocab_path": vocab_path, "freq_threshold": 1},
            "baseline": {"embed_dim": 128, "decoder_dim": 128, "attention_dim": 64, "checkpoint_path": b_ckpt},
            "transformer": {
                "embed_dim": 128, "nhead": 4, "num_layers": 2, "dim_feedforward": 256, "dropout": 0.1, "checkpoint_path": t_ckpt
            },
        }
        cfg_path = os.path.join(tmp_dir, "config.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)

        # Ảnh RGBA để kiểm chứng khả năng chịu lỗi ảnh PNG có kênh alpha trên Gradio
        rgba_img = Image.new("RGBA", (280, 220), color=(110, 160, 210, 255))

        cap_beam, attn_img = predict_transformer(
            rgba_img, beam_size=3, config_path=cfg_path, checkpoint_path=t_ckpt, max_len=10
        )
        assert isinstance(cap_beam, str)
        assert isinstance(attn_img, Image.Image) and attn_img.size[0] > 0

        pred = TransformerPredictor(config_path=cfg_path, checkpoint_path=t_ckpt, device="cpu")
        greedy_res = pred.predict_with_details(rgba_img, beam_size=1, max_len=10)
        assert greedy_res["strategy"] == "Greedy" and greedy_res["latency_ms"] >= 0
        print(f"[PASS] 2/7: TransformerPredictor & predict_transformer (Greedy + Beam-3 + RGBA + Cross-Attention {attn_img.size})")

        # Kiểm tra cả 3 chế độ của demo.run_caption_inference
        tf_t, tf_i, bl_t, bl_i, summary = run_caption_inference(
            rgba_img, mode=MODE_BOTH, beam_size=3, max_len=10,
            config_path=cfg_path, baseline_ckpt=b_ckpt, transformer_ckpt=t_ckpt,
        )
        assert tf_i is not None and bl_i is not None and "Proposed Transformer" in summary and "Baseline" in summary

        _, tf_only_i, _, bl_none_i, _ = run_caption_inference(
            rgba_img, mode=MODE_TRANSFORMER, beam_size=1, max_len=10,
            config_path=cfg_path, baseline_ckpt=b_ckpt, transformer_ckpt=t_ckpt,
        )
        assert tf_only_i is not None and bl_none_i is None

        _, tf_none_i, _, bl_only_i, _ = run_caption_inference(
            rgba_img, mode=MODE_BASELINE, beam_size=3, max_len=10,
            config_path=cfg_path, baseline_ckpt=b_ckpt, transformer_ckpt=t_ckpt,
        )
        assert tf_none_i is None and bl_only_i is not None
        print("[PASS] 3/7: demo.run_caption_inference hoạt động đủ 3 chế độ (So sánh / Transformer / Baseline)")


def test_compare_models_cards_and_cross_attention() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = os.path.join(tmp_dir, "cmp")
        proc = subprocess.run(
            [sys.executable, "compare_models.py", "--mock-dataset", "--num-samples", "1", "--output-dir", out_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"compare_models.py thất bại:\n{proc.stdout}\n{proc.stderr}"
        assert len(os.listdir(os.path.join(out_dir, "attention_maps"))) == 1
        assert len(os.listdir(os.path.join(out_dir, "transformer_attention_maps"))) == 1
        assert len(os.listdir(os.path.join(out_dir, "comparison_cards"))) == 1
        with open(os.path.join(out_dir, "comparison_report.json"), "r", encoding="utf-8") as f:
            report = json.load(f)
        sample = report["samples"][0]
        assert "baseline" in sample and "transformer_greedy" in sample and "transformer" in sample
        print("[PASS] 4/7: compare_models.py xuất đủ Baseline + TF Greedy + TF Beam + Cross-Attention + Comparison Cards")


def test_data_augmentation_dataset() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        img = Image.new("RGB", (320, 240), color=(90, 140, 200))
        img_path = os.path.join(tmp_dir, "aug_sample.jpg")
        img.save(img_path)

        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary(["một vận động viên đang đánh bóng tennis ."])
        ann = [{"image": "aug_sample.jpg", "caption": "một vận động viên đang đánh bóng tennis ."}]

        ds_eval = ImageCaptionDataset(tmp_dir, ann, vocab, augment=False)
        ds_aug = ImageCaptionDataset(tmp_dir, ann, vocab, augment=True)
        t_eval, cap_eval = ds_eval[0]
        t_aug, cap_aug = ds_aug[0]

        assert t_eval.shape == (3, 224, 224) and t_aug.shape == (3, 224, 224)
        assert torch.equal(cap_eval, cap_aug)
        print("[PASS] 5/7: ImageCaptionDataset(augment=True) trả về tensor (3, 224, 224) hợp lệ")


def test_no_repeat_ngram_blocking() -> None:
    """Kiểm chứng no_repeat_ngram_size=3 chặn hoàn toàn lặp 3-gram ở cả Greedy lẫn Beam Search."""
    decoder = TransformerDecoderModel(
        vocab_size=20, embed_dim=64, nhead=4, num_layers=1, dim_feedforward=128
    )
    decoder.eval()

    # Giả lập logits luôn ưu tiên cứng 1 token (ID=5) để ép trường hợp lặp tối đa
    def _forced_repeat_forward(memory, tgt, pad_idx=0):
        bsz, seq_len = tgt.shape
        logits = torch.full((bsz, seq_len, 20), -10.0, device=tgt.device)
        logits[:, :, 5] = 10.0
        logits[:, :, 6] = 8.0
        logits[:, :, 7] = 6.0
        logits[:, :, 8] = 4.0
        logits[:, :, 9] = 2.0
        return logits

    decoder.forward = _forced_repeat_forward  # type: ignore[method-assign]
    memory = torch.zeros(1, 49, 64)

    for beam_k in (1, 3):
        out = decoder.generate(memory, beam_size=beam_k, max_len=12, no_repeat_ngram_size=3)
        ngrams = [tuple(out[i : i + 3]) for i in range(len(out) - 2)]
        assert len(ngrams) == len(set(ngrams)), f"Phát hiện lặp 3-gram ở beam={beam_k}: {out}"
    print("[PASS] 6/7: no_repeat_ngram_size=3 chặn lặp n-gram thành công cho cả Greedy và Beam Search")


def test_ood_detector_and_demo_integration() -> None:
    """Kiểm chứng ResNetOODDetector phân biệt đúng In-Domain vs Out-of-Domain & format Markdown."""
    detector = ResNetOODDetector(feature_cache_path=None)
    if detector.fc_weight is not None and detector.sport_indices:
        # Tạo vector kích hoạt mạnh theo lớp thể thao (vd. 'racket' / 'ballplayer')
        sport_idx = detector.sport_indices[0]
        in_vec = detector.fc_weight[sport_idx].unsqueeze(0) * 5.0
        in_rep = detector.assess(in_vec, decoder_confidence=0.82, decoder_entropy=0.70)
        assert in_rep["status"] == "in_domain" and not in_rep["is_ood"]

        # Vector trung tính / nhiễu không mang tín hiệu thể thao
        ood_vec = torch.zeros(1, detector.fc_weight.size(1))
        ood_rep = detector.assess(ood_vec, decoder_confidence=0.78, decoder_entropy=0.85)
        assert ood_rep["is_ood"] is True
        md = format_ood_markdown(ood_rep)
        assert "Out-of-Domain" in md and "Overconfident Hallucination" in md

    # Kiểm tra end-to-end qua run_caption_inference_with_ood
    with tempfile.TemporaryDirectory() as tmp_dir:
        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary(["một vận động viên tennis đang cầm vợt ."])
        vocab_path = os.path.join(tmp_dir, "vocab.pkl")
        vocab.save(vocab_path)

        t_ckpt = os.path.join(tmp_dir, "tf.pt")
        t_enc = CNNEncoder(embed_dim=128, fine_tune=False)
        t_dec = TransformerDecoderModel(vocab_size=len(vocab), embed_dim=128, nhead=4, num_layers=2, dim_feedforward=256)
        save_checkpoint(t_ckpt, t_enc, t_dec, torch.optim.AdamW(t_dec.parameters()), 1, 1.0, extra={"vocab_size": len(vocab)})

        cfg = {
            "data": {"vocab_path": vocab_path, "freq_threshold": 1},
            "transformer": {"embed_dim": 128, "nhead": 4, "num_layers": 2, "dim_feedforward": 256, "dropout": 0.1, "checkpoint_path": t_ckpt},
        }
        cfg_path = os.path.join(tmp_dir, "cfg.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)

        blank_img = Image.new("RGB", (224, 224), color=(210, 210, 210))
        ood_rep, tf_md, tf_img, _, _, summary = run_caption_inference_with_ood(
            blank_img,
            mode=MODE_TRANSFORMER,
            beam_size=1,
            max_len=8,
            enable_ood_guard=True,
            config_path=cfg_path,
            transformer_ckpt=t_ckpt,
            feature_cache_path=None,
        )
        assert ood_rep is not None and ood_rep["is_ood"] is True
        assert "Ngoài miền UIT-ViIC" in tf_md
        assert tf_img is not None and "Phân tích miền dữ liệu" in summary
    print("[PASS] 7/7: ResNetOODDetector & OOD Guard trong demo.py phân biệt chuẩn In-Domain vs OOD")


def main() -> None:
    print("=== Chạy bộ kiểm thử Tuần 5 (Thành viên 3: Transformer Inference, Compare & Gradio Demo) ===")
    test_transformer_cross_attention_extraction()
    test_transformer_predictor_and_demo_modes()
    test_compare_models_cards_and_cross_attention()
    test_data_augmentation_dataset()
    test_no_repeat_ngram_blocking()
    test_ood_detector_and_demo_integration()
    print("=== TẤT CẢ KIỂM THỬ TUẦN 5 CỦA THÀNH VIÊN 3 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
