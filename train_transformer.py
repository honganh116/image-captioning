"""
Huấn luyện Transformer Decoder cho bài toán Chú thích ảnh tiếng Việt (Thành viên 3 - Tuần 3).

Các điểm cải tiến chính:
  1. Đọc cấu hình từ `configs/config.yaml` (mục `transformer` và `data`).
  2. Phân chia Train/Val THEO ẢNH (Image-level splitting): không để các câu mô tả
     của cùng 1 ảnh rơi vào cả train và val -> triệt tiêu nguy cơ rò rỉ dữ liệu (data leakage).
  3. Huấn luyện bằng Teacher Forcing:
       - tgt_input: bỏ <eos> cuối: [<sos>, w1, w2, ...]
       - targets  : bỏ <sos> đầu : [w1, w2, ..., <eos>]
  4. Tối ưu hóa AdamW, Gradient Clipping và Cosine Annealing Learning Rate Scheduler.
  5. Đánh giá Val Loss ở mỗi epoch; lưu best checkpoint bằng `save_checkpoint`.
  6. Tự động sinh câu thử nghiệm (Greedy & Beam Search) sau mỗi epoch để theo dõi chất lượng.
  7. Hỗ trợ ghi log Weights & Biases (W&B) và vẽ biểu đồ loss (`plot_loss_curves`).
  8. Hỗ trợ cờ `--sanity-check` và chế độ tự động Fallback Mock Data khi dữ liệu thực từ TV1 chưa xong.

Cách chạy:
  - Sanity check: python train_transformer.py --sanity-check
  - Huấn luyện : python train_transformer.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

import yaml
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.vocab import Vocabulary
from datasets.dataset import ImageCaptionDataset, CollateFn
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from utils.checkpoints import save_checkpoint
from utils.visualizer import plot_loss_curves

try:
    import wandb
except ImportError:
    wandb = None


def load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_annotations_by_image(
    annotations: list[dict[str, str]],
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """
    Phân chia train/val theo ID ảnh duy nhất để tránh rò rỉ dữ liệu (data leakage).
    Tất cả các caption của cùng 1 ảnh sẽ hoặc cùng nằm ở train, hoặc cùng ở val.
    """
    unique_images = list(dict.fromkeys(item["image"] for item in annotations))
    rng = random.Random(seed)
    rng.shuffle(unique_images)

    val_count = max(1, int(len(unique_images) * val_split))
    val_images = set(unique_images[:val_count])

    train_ann = [item for item in annotations if item["image"] not in val_images]
    val_ann = [item for item in annotations if item["image"] in val_images]
    return train_ann, val_ann


def train_one_epoch(
    encoder: CNNEncoder,
    decoder: TransformerDecoderModel,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    vocab_size: int,
    pad_idx: int,
    grad_clip: float = 1.0,
) -> float:
    """Huấn luyện 1 epoch với Teacher Forcing."""
    encoder.train()
    decoder.train()
    total_loss = 0.0

    for images, captions in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        captions = captions.to(device)

        # tgt_input: [<sos>, w1, w2, ...]
        # targets  : [w1, w2, ..., <eos>]
        tgt_input = captions[:, :-1]
        targets = captions[:, 1:]

        optimizer.zero_grad()

        features = encoder(images)  # (B, 49, embed_dim)
        logits = decoder(memory=features, tgt=tgt_input, pad_idx=pad_idx)  # (B, seq_len, vocab_size)

        loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), max_norm=grad_clip)
            if any(p.requires_grad for p in encoder.parameters()):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in encoder.parameters() if p.requires_grad], max_norm=grad_clip
                )

        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate_loss(
    encoder: CNNEncoder,
    decoder: TransformerDecoderModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    vocab_size: int,
    pad_idx: int,
) -> float:
    """Đánh giá loss trên tập Validation."""
    encoder.eval()
    decoder.eval()
    total_loss = 0.0

    for images, captions in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        captions = captions.to(device)

        tgt_input = captions[:, :-1]
        targets = captions[:, 1:]

        features = encoder(images)
        logits = decoder(memory=features, tgt=tgt_input, pad_idx=pad_idx)

        loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        total_loss += loss.item()

    return total_loss / max(1, len(loader))


def create_mock_dataset(temp_dir: str) -> tuple[str, list[dict[str, str]], list[dict[str, str]], Vocabulary]:
    """Tạo bộ dữ liệu giả lập có cấu trúc hoàn chỉnh khi TV1 chưa hoàn thành chuẩn bị dữ liệu."""
    img_dir = os.path.join(temp_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    sample_captions = [
        ("mock_01.jpg", "Một chú mèo con đang nằm ngủ trên ghế sô pha màu đỏ ."),
        ("mock_01.jpg", "Chú mèo màu xám ngủ say trên chiếc ghế êm ái ."),
        ("mock_02.jpg", "Người đàn ông đang lái xe máy chạy nhanh qua ngã tư đường ."),
        ("mock_02.jpg", "Một chiếc xe máy đang di chuyển trên đường phố đông đúc ."),
        ("mock_03.jpg", "Cậu bé vui vẻ thả diều trên bãi biển lộng gió hoàng hôn ."),
        ("mock_04.jpg", "Hai cô gái trẻ ngồi uống cà phê và trò chuyện vui vẻ ."),
        ("mock_05.jpg", "Chiếc thuyền buồm trắng trôi nhẹ nhàng trên mặt hồ phẳng lặng ."),
        ("mock_06.jpg", "Đĩa hoa quả tươi ngon gồm táo cam và chuối đặt trên bàn gỗ ."),
    ]

    # Tạo các file ảnh giả lập
    for img_name, _ in sample_captions:
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            img = Image.new("RGB", (256, 256), color=(random.randint(50, 200), random.randint(50, 200), random.randint(50, 200)))
            img.save(img_path)

    all_data = [{"image": item[0], "caption": item[1]} for item in sample_captions]
    vocab = Vocabulary(freq_threshold=1)
    vocab.build_vocabulary([item["caption"] for item in all_data])

    train_ann, val_ann = split_annotations_by_image(all_data, val_split=0.25, seed=42)
    return img_dir, train_ann, val_ann, vocab


def run_sanity_check(cfg: dict[str, Any], use_wandb: bool = False) -> None:
    """
    Kiểm thử nhanh toàn bộ luồng huấn luyện Transformer với dữ liệu giả lập.
    Đảm bảo encoder, decoder, backward, masking, checkpointing không có lỗi cú pháp/kích thước.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Sanity Check] Bắt đầu kiểm thử luồng Transformer trên {device}...")

    vocab_size = 500
    embed_dim = 256
    nhead = 4
    num_layers = 2
    dim_feedforward = 512
    pad_idx = 0

    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
    ).to(device)

    dummy_images = torch.randn(4, 3, 224, 224, device=device)
    dummy_captions = torch.randint(1, vocab_size, (4, 15), device=device)
    dummy_captions[:, 0] = 1   # <sos>
    dummy_captions[:, -1] = 2  # <eos>

    features = encoder(dummy_images)
    logits = decoder(memory=features, tgt=dummy_captions[:, :-1], pad_idx=pad_idx)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    loss = criterion(logits.reshape(-1, vocab_size), dummy_captions[:, 1:].reshape(-1))
    loss.backward()

    print(f"[Sanity Check] Features shape : {features.shape} (Expected: [4, 49, {embed_dim}])")
    print(f"[Sanity Check] Logits shape   : {logits.shape} (Expected: [4, 14, {vocab_size}])")
    print(f"[Sanity Check] Dummy Loss     : {loss.item():.4f}")

    # Thử nghiệm hàm sinh câu
    single_mem = features[:1]
    greedy_res = decoder.generate(single_mem, beam_size=1, max_len=10)
    beam_res = decoder.generate(single_mem, beam_size=3, max_len=10)
    print(f"[Sanity Check] Greedy Gen tokens : {greedy_res}")
    print(f"[Sanity Check] Beam-3 Gen tokens : {beam_res}")

    if use_wandb and wandb is not None:
        try:
            wandb.init(
                project=cfg.get("wandb", {}).get("project", "vietnamese-image-captioning"),
                name="tv3-transformer-sanity-check",
                mode="disabled",
            )
            wandb.log({"sanity_loss": loss.item()})
            wandb.finish()
            print("[Sanity Check] W&B integration check thành công.")
        except Exception as e:
            print(f"[Sanity Check] Bỏ qua kiểm thử W&B ({e}).")

    print("[Sanity Check] ==> TOÀN BỘ KIỂM THỬ TRANSFORMER ĐẠT YÊU CẦU!\n")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Transformer Decoder Image Captioning")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Đường dẫn file config.yaml")
    parser.add_argument("--sanity-check", action="store_true", help="Chạy sanity check nhanh với tensor giả lập")
    parser.add_argument("--mock-dataset", action="store_true", help="Chạy kiểm thử huấn luyện 2 epoch trên dữ liệu giả lập")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="disabled")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_cfg = cfg.get("transformer", cfg.get("model", {}))
    data_cfg = cfg["data"]

    if args.wandb_mode:
        cfg.setdefault("wandb", {})["mode"] = args.wandb_mode
        if args.wandb_mode == "disabled":
            cfg["wandb"]["enabled"] = False

    if args.sanity_check:
        run_sanity_check(cfg, use_wandb=cfg.get("wandb", {}).get("enabled", False))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Sử dụng thiết bị: {device}")

    # Kiểm tra xem dữ liệu của Thành viên 1 đã có chưa
    real_data_ready = (
        os.path.exists(data_cfg.get("annotations_path", "")) and
        os.path.exists(data_cfg.get("image_dir", ""))
    )

    temp_mock_ctx = None
    if not real_data_ready or args.mock_dataset:
        print("\n" + "=" * 80)
        print("[THÔNG BÁO TÍCH HỢP] Dữ liệu thực từ TV1 chưa đầy đủ hoặc bạn đang dùng cờ --mock-dataset.")
        print("[CHẾ ĐỘ TỰ ĐỘNG] Khởi tạo DataLoader giả lập độc lập để xác thực luồng huấn luyện...")
        print("=" * 80 + "\n")
        temp_mock_ctx = tempfile.TemporaryDirectory()
        image_dir, train_ann, val_ann, vocab = create_mock_dataset(temp_mock_ctx.name)
    else:
        # 1. Đọc chú thích thực
        with open(data_cfg["annotations_path"], "r", encoding="utf-8") as f:
            annotations = json.load(f)

        # 2. Xây dựng hoặc nạp Vocabulary
        vocab_path = data_cfg["vocab_path"]
        vocab = Vocabulary(freq_threshold=data_cfg.get("freq_threshold", 3))
        if os.path.exists(vocab_path):
            print(f"Đang nạp từ điển từ: {vocab_path}")
            vocab.load(vocab_path)
        else:
            print(f"Đang xây dựng từ điển mới từ {len(annotations)} mẫu...")
            os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
            vocab.build_vocabulary([item["caption"] for item in annotations])
            vocab.save(vocab_path)
            print(f"Đã lưu từ điển ({len(vocab)} từ) vào: {vocab_path}")

        # 3. Phân chia Train / Val
        val_ann_path = data_cfg.get("val_annotations_path")
        if val_ann_path and os.path.exists(val_ann_path):
            with open(val_ann_path, "r", encoding="utf-8") as f:
                val_ann = json.load(f)
            train_ann = annotations
            print(f"Tập Train: {len(train_ann)} câu | Tập Val chuẩn: {len(val_ann)} câu ({val_ann_path})")
        else:
            val_split = data_cfg.get("val_split", 0.1)
            train_ann, val_ann = split_annotations_by_image(annotations, val_split=val_split, seed=42)
            print(f"Tập Train: {len(train_ann)} câu | Tập Val: {len(val_ann)} câu (Tách theo ID ảnh)")

        image_dir = data_cfg["image_dir"]

    pad_idx = vocab.stoi["<pad>"]
    vocab_size = len(vocab)

    batch_size = 4 if temp_mock_ctx else data_cfg.get("batch_size", 32)
    num_workers = 0 if os.name == "nt" else data_cfg.get("num_workers", 2)

    train_dataset = ImageCaptionDataset(image_dir, train_ann, vocab)
    val_dataset = ImageCaptionDataset(image_dir, val_ann, vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=CollateFn(pad_idx=pad_idx),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=CollateFn(pad_idx=pad_idx),
    )

    # 4. Khởi tạo Mô hình
    embed_dim = t_cfg.get("embed_dim", 512)
    encoder = CNNEncoder(
        embed_dim=embed_dim,
        fine_tune=t_cfg.get("fine_tune_encoder", False),
    ).to(device)

    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=t_cfg.get("nhead", 8),
        num_layers=t_cfg.get("num_layers", 4),
        dim_feedforward=t_cfg.get("dim_feedforward", 2048),
        dropout=t_cfg.get("dropout", 0.1),
    ).to(device)

    # 5. Cấu hình Optimizer, Scheduler & Criterion
    lr_decoder = t_cfg.get("lr_decoder", t_cfg.get("lr", 2e-4))
    lr_encoder = t_cfg.get("lr_encoder", 5e-5)
    weight_decay = t_cfg.get("weight_decay", 1e-4)

    params = [{"params": decoder.parameters(), "lr": lr_decoder}]
    encoder_trainable = [p for p in encoder.parameters() if p.requires_grad]
    if encoder_trainable:
        params.append({"params": encoder_trainable, "lr": lr_encoder})

    optimizer = torch.optim.AdamW(params, weight_decay=weight_decay)
    epochs = 2 if temp_mock_ctx else t_cfg.get("epochs", cfg.get("training", {}).get("epochs", 20))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    # 6. Khởi tạo WandB nếu được bật
    use_wandb = cfg.get("wandb", {}).get("enabled", False) and wandb is not None
    if use_wandb:
        run_name = cfg["wandb"].get("run_name", "transformer-decoder")
        wandb_mode = cfg["wandb"].get("mode", "online")
        try:
            wandb.init(
                project=cfg["wandb"].get("project", "vietnamese-image-captioning"),
                name=run_name,
                config=cfg,
                mode=wandb_mode,
            )
        except Exception as e:
            print(f"Không thể kết nối W&B ({e}). Chuyển sang tắt WandB.")
            use_wandb = False

    # 7. Vòng lặp huấn luyện chính
    grad_clip = t_cfg.get("grad_clip", 1.0)
    checkpoint_path = t_cfg.get("checkpoint_path", "checkpoints/transformer_best.pt")
    loss_plot_path = t_cfg.get("loss_plot_path", "outputs/transformer_loss_curve.png")

    best_val_loss = float("inf")
    train_losses: list[float] = []
    val_losses: list[float] = []

    print(f"\nBắt đầu huấn luyện Transformer Decoder trong {epochs} epoch...")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            encoder=encoder,
            decoder=decoder,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            vocab_size=vocab_size,
            pad_idx=pad_idx,
            grad_clip=grad_clip,
        )
        val_loss = evaluate_loss(
            encoder=encoder,
            decoder=decoder,
            loader=val_loader,
            criterion=criterion,
            device=device,
            vocab_size=vocab_size,
            pad_idx=pad_idx,
        )

        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] - "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.6f}"
        )

        if use_wandb and wandb.run is not None:
            wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})

        # Lưu best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=checkpoint_path,
                encoder=encoder,
                decoder=decoder,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                extra={"model_type": "transformer", "vocab_size": vocab_size},
            )
            print(f"  ==> Đã lưu best checkpoint (val_loss: {val_loss:.4f}) vào: {checkpoint_path}")

        # Thử nghiệm sinh chú thích 1 ảnh mẫu bằng Beam Search
        try:
            sample_img, _ = next(iter(val_loader))
            sample_feat = encoder(sample_img[:1].to(device))
            gen_ids = decoder.generate(sample_feat, beam_size=3, max_len=20)
            words = [vocab.itos.get(idx, "<unk>") for idx in gen_ids]
            gen_caption = " ".join(words)
            print(f"  [Sample Caption (Beam-3)]: {gen_caption}")
        except Exception:
            pass

    # 8. Vẽ và lưu biểu đồ loss
    plot_loss_curves(
        train_losses,
        val_losses,
        save_path=loss_plot_path,
        title="Training & Validation Loss (Proposed CNN + Transformer Decoder)",
    )
    print(f"\nBiểu đồ học tập đã được lưu tại: {loss_plot_path}")

    if use_wandb and wandb.run is not None:
        wandb.finish()

    if temp_mock_ctx:
        temp_mock_ctx.cleanup()

    print("\n[THÀNH CÔNG] Hoàn tất chu trình huấn luyện Tuần 3!")


if __name__ == "__main__":
    main()
