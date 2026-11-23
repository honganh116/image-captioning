"""
Kiểm thử Tuần 5 cho Thành viên 2:
  1. Hàm suy luận đóng gói `predict_baseline(image)` trả về `(caption_text, PIL.Image)` cho `demo.py`.
  2. Kịch bản đối sánh song song `compare_models.py` (chế độ `--mock-dataset`).

Chạy kiểm thử:
    python -m tests.test_week5_baseline
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import torch
import yaml
from PIL import Image

from datasets.vocab import Vocabulary
from models.baseline_inference import BaselinePredictor, predict_baseline
from models.baseline_lstm import LSTMDecoder
from models.encoder import CNNEncoder
from utils.checkpoints import save_checkpoint


def test_predict_baseline_api() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary(["một chú chó đang chạy trên sân cỏ ."])
        vocab_path = os.path.join(tmp_dir, "vocab.pkl")
        vocab.save(vocab_path)

        ckpt_path = os.path.join(tmp_dir, "baseline_test.pt")
        encoder = CNNEncoder(embed_dim=512, fine_tune=False)
        decoder = LSTMDecoder(embed_dim=512, decoder_dim=512, vocab_size=len(vocab), attention_dim=256)
        save_checkpoint(ckpt_path, encoder, decoder, torch.optim.Adam(decoder.parameters()), 1, 1.0)

        cfg = {
            "data": {"vocab_path": vocab_path, "freq_threshold": 1},
            "baseline": {"embed_dim": 512, "decoder_dim": 512, "attention_dim": 256, "checkpoint_path": ckpt_path},
        }
        cfg_path = os.path.join(tmp_dir, "config.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True)

        sample_img = Image.new("RGB", (320, 240), color=(90, 140, 210))
        caption, overlay_img = predict_baseline(
            sample_img,
            config_path=cfg_path,
            checkpoint_path=ckpt_path,
            max_len=12,
        )

        assert isinstance(caption, str), f"Caption phải là str, nhận {type(caption)}"
        assert isinstance(overlay_img, Image.Image), f"Attention overlay phải là PIL.Image, nhận {type(overlay_img)}"
        assert overlay_img.size[0] > 0 and overlay_img.size[1] > 0

        # Kiểm tra cả predict_with_details dùng cho compare_models
        predictor = BaselinePredictor(config_path=cfg_path, checkpoint_path=ckpt_path, device="cpu")
        details = predictor.predict_with_details(sample_img, max_len=12)
        assert "latency_ms" in details and details["latency_ms"] >= 0
        print(f"[PASS] 1/2: predict_baseline() trả về (caption='{caption}', overlay={overlay_img.size})")


def test_compare_models_cli_mock() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = os.path.join(tmp_dir, "compare_out")
        cmd = [
            sys.executable,
            "compare_models.py",
            "--mock-dataset",
            "--num-samples",
            "1",
            "--output-dir",
            out_dir,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"compare_models.py thất bại:\n{res.stdout}\n{res.stderr}"
        assert os.path.exists(os.path.join(out_dir, "comparison_report.json"))
        assert os.path.exists(os.path.join(out_dir, "comparison_report.md"))
        attn_files = os.listdir(os.path.join(out_dir, "attention_maps"))
        assert len(attn_files) == 1
        print(f"[PASS] 2/2: compare_models.py --mock-dataset xuất đủ JSON/MD và {len(attn_files)} Attention Map")


def main() -> None:
    print("=== Chạy kiểm thử Tuần 5 (Thành viên 2: predict_baseline & compare_models) ===")
    test_predict_baseline_api()
    test_compare_models_cli_mock()
    print("=== TẤT CẢ KIỂM THỬ TUẦN 5 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
