"""
Kịch bản kiểm thử tự động Tuần 3 cho Thành viên 3:
Quy trình Huấn luyện Mô hình Đề xuất (Proposed Transformer Decoder Pipeline).

Kiểm thử:
  1. test_config_loading: Xác thực cấu trúc siêu tham số trong `configs/config.yaml`.
  2. test_image_level_splitting: Đảm bảo phân chia dữ liệu theo ID ảnh triệt tiêu rò rỉ (0% data leakage).
  3. test_generation_algorithms: Kiểm thử giải mã Greedy Search và Beam Search (GNMT length penalty).
  4. test_one_epoch_step_and_scheduler: Kiểm thử lan truyền ngược và cập nhật learning rate.
  5. test_save_and_load_checkpoint: Kiểm thử lưu và phục hồi checkpoint mô hình.

Chạy kiểm thử:
    python -m tests.test_train_pipeline
"""
from __future__ import annotations

import os
import tempfile
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from datasets.vocab import Vocabulary
from datasets.dataset import ImageCaptionDataset, CollateFn
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from train_transformer import load_config, split_annotations_by_image, train_one_epoch, evaluate_loss
from utils.checkpoints import save_checkpoint, load_checkpoint


def test_config_loading() -> None:
    config_path = "configs/config.yaml"
    assert os.path.exists(config_path), f"Không tìm thấy file cấu hình: {config_path}"
    cfg = load_config(config_path)

    assert "data" in cfg, "Thiếu mục 'data' trong configs/config.yaml"
    assert "transformer" in cfg, "Thiếu mục 'transformer' trong configs/config.yaml"
    assert "baseline" in cfg, "Thiếu mục 'baseline' trong configs/config.yaml"

    t_cfg = cfg["transformer"]
    assert t_cfg["embed_dim"] == 512
    assert t_cfg["nhead"] == 8
    assert t_cfg["num_layers"] == 4
    assert t_cfg["dim_feedforward"] == 2048
    print("[PASS] 1/5: Tải file cấu hình configs/config.yaml & Schema Validation")


def test_image_level_splitting() -> None:
    sample_annotations = [
        {"image": "dog_01.jpg", "caption": "chú chó lông vàng đang nhảy qua hàng rào"},
        {"image": "dog_01.jpg", "caption": "con chó màu vàng nhảy trên bãi cỏ"},
        {"image": "dog_01.jpg", "caption": "một chú chó chạy nhảy vui vẻ"},
        {"image": "car_02.jpg", "caption": "chiếc xe ô tô màu đỏ đậu bên đường"},
        {"image": "car_02.jpg", "caption": "ô tô thể thao màu đỏ trên phố"},
        {"image": "cat_03.jpg", "caption": "con mèo trắng nằm sưởi nắng bên cửa sổ"},
        {"image": "cat_03.jpg", "caption": "chú mèo trắng lười biếng trên bậu cửa"},
        {"image": "bird_04.jpg", "caption": "chú chim nhỏ đậu trên cành hoa đào"},
        {"image": "ship_05.jpg", "caption": "chiếc thuyền đánh cá ngoài khơi xa"},
    ]

    train_ann, val_ann = split_annotations_by_image(sample_annotations, val_split=0.2, seed=42)

    train_images = set(item["image"] for item in train_ann)
    val_images = set(item["image"] for item in val_ann)

    # 1. Tập train và val không được có bất kỳ ID ảnh nào trùng nhau
    intersection = train_images.intersection(val_images)
    assert len(intersection) == 0, f"Rò rỉ dữ liệu (Data Leakage)! Các ảnh trùng nhau: {intersection}"

    # 2. Toàn bộ chú thích ban đầu được bảo toàn
    assert len(train_ann) + len(val_ann) == len(sample_annotations)
    print(f"[PASS] 2/5: Phân chia Image-Level Splitting (Train: {len(train_images)} ảnh, Val: {len(val_images)} ảnh, Leakage: 0%)")


def test_generation_algorithms(device: torch.device) -> None:
    vocab_size = 100
    embed_dim = 256
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
    ).to(device)

    dummy_memory = torch.randn(1, 49, embed_dim, device=device)

    # 1. Greedy Search
    greedy_tokens = decoder.generate(dummy_memory, beam_size=1, max_len=15)
    assert isinstance(greedy_tokens, list)
    assert all(isinstance(t, int) for t in greedy_tokens)
    assert len(greedy_tokens) <= 15

    # 2. Beam Search
    beam_tokens = decoder.generate(dummy_memory, beam_size=3, max_len=15, length_penalty_alpha=0.7)
    assert isinstance(beam_tokens, list)
    assert all(isinstance(t, int) for t in beam_tokens)
    assert len(beam_tokens) <= 15

    print(f"[PASS] 3/5: Thuật toán giải mã Greedy & Beam Search (k=3, LP=0.7) hoạt động chuẩn xác")


def test_one_epoch_step_and_scheduler(device: torch.device) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Tạo 4 ảnh và caption mẫu
        for i in range(4):
            img = Image.new("RGB", (200, 200), color=(100 + i * 20, 120, 150))
            img.save(os.path.join(tmp_dir, f"sample_{i}.jpg"))

        annotations = [
            {"image": f"sample_{i}.jpg", "caption": f"bức ảnh thử nghiệm số {i} với độ phân giải chuẩn"}
            for i in range(4)
        ]

        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary([item["caption"] for item in annotations])
        pad_idx = vocab.stoi["<pad>"]

        dataset = ImageCaptionDataset(tmp_dir, annotations, vocab)
        loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=CollateFn(pad_idx=pad_idx))

        encoder = CNNEncoder(embed_dim=256, fine_tune=False).to(device)
        decoder = TransformerDecoderModel(vocab_size=len(vocab), embed_dim=256, nhead=4, num_layers=2, dim_feedforward=512).to(device)

        optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=1e-5)
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

        # Chạy 1 epoch train
        train_loss = train_one_epoch(
            encoder=encoder,
            decoder=decoder,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            vocab_size=len(vocab),
            pad_idx=pad_idx,
            grad_clip=1.0,
        )

        initial_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        next_lr = optimizer.param_groups[0]["lr"]

        # Chạy 1 epoch val
        val_loss = evaluate_loss(
            encoder=encoder,
            decoder=decoder,
            loader=loader,
            criterion=criterion,
            device=device,
            vocab_size=len(vocab),
            pad_idx=pad_idx,
        )

        assert train_loss > 0 and not torch.isnan(torch.tensor(train_loss))
        assert val_loss > 0 and not torch.isnan(torch.tensor(val_loss))
        assert next_lr <= initial_lr
        print(f"[PASS] 4/5: Huấn luyện 1 epoch với AdamW & Cosine Annealing LR (Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f})")


def test_save_and_load_checkpoint(device: torch.device) -> None:
    encoder = CNNEncoder(embed_dim=256, fine_tune=False).to(device)
    decoder = TransformerDecoderModel(vocab_size=50, embed_dim=256, nhead=4, num_layers=2, dim_feedforward=512).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-4)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = os.path.join(tmp_dir, "test_transformer_best.pt")

        save_checkpoint(
            path=ckpt_path,
            encoder=encoder,
            decoder=decoder,
            optimizer=optimizer,
            epoch=3,
            val_loss=2.4567,
            extra={"model_type": "transformer", "vocab_size": 50},
        )
        assert os.path.exists(ckpt_path), "File checkpoint chưa được tạo"

        # Phục hồi sang model mới
        new_encoder = CNNEncoder(embed_dim=256, fine_tune=False).to(device)
        new_decoder = TransformerDecoderModel(vocab_size=50, embed_dim=256, nhead=4, num_layers=2, dim_feedforward=512).to(device)
        new_opt = torch.optim.AdamW(new_decoder.parameters(), lr=1e-4)

        loaded_ckpt = load_checkpoint(ckpt_path, new_encoder, new_decoder, new_opt, device=device)
        assert loaded_ckpt["epoch"] == 3
        assert abs(loaded_ckpt["val_loss"] - 2.4567) < 1e-5
        assert loaded_ckpt.get("model_type") == "transformer"

        # So sánh trọng số giữa model cũ và model nạp lại
        p_orig = next(decoder.parameters())
        p_loaded = next(new_decoder.parameters())
        assert torch.allclose(p_orig, p_loaded), "Trọng số nạp lại từ checkpoint không khớp với ban đầu"
        print("[PASS] 5/5: Lưu và nạp checkpoint (save_checkpoint / load_checkpoint) hoàn hảo 100%")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chạy bộ kiểm thử Pipeline Huấn luyện Transformer (Tuần 3) trên {device} ===")
    test_config_loading()
    test_image_level_splitting()
    test_generation_algorithms(device)
    test_one_epoch_step_and_scheduler(device)
    test_save_and_load_checkpoint(device)
    print("=== TẤT CẢ KIỂM THỬ TUẦN 3 CỦA THÀNH VIÊN 3 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
