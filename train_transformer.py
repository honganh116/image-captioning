"""
Huấn luyện Transformer Decoder cho bài toán Chú thích ảnh tiếng Việt (Thành viên 3 - Tuần 3).

Các điểm cải tiến chính:
  1. Đọc cấu hình từ `configs/config.yaml` (mục `transformer` và `data`).
  2. Kiểm tra ảnh tồn tại & phân chia Train/Val theo ID ảnh (`datasets.verify_data`)
     để triệt tiêu rò rỉ dữ liệu (0% data leakage).
  3. Huấn luyện bằng Teacher Forcing:
       - tgt_input: bỏ <eos> cuối: [<sos>, w1, w2, ...]
       - targets  : bỏ <sos> đầu : [w1, w2, ..., <eos>]
  4. Tối ưu hóa AdamW (luôn cập nhật `encoder.linear` kể cả khi `fine_tune_encoder=False`),
     Gradient Clipping trên toàn bộ tham số trainable và Cosine Annealing LR Scheduler.
  5. Giữ toàn bộ `BatchNorm2d` trong ResNet-50 ở chế độ `eval()` đóng băng (từ `CNNEncoder`).
  6. Lưu best checkpoint, xác thực nạp lại checkpoint (`load_checkpoint`), sinh caption thử nghiệm
     bằng cả Greedy Search & Beam Search, và xuất trọn bộ bằng chứng thực nghiệm ra `outputs/transformer_run/`.

Cách chạy:
  - Sanity check  : python train_transformer.py --sanity-check
  - Chạy thử mock : python train_transformer.py --mock-dataset --epochs 5 --wandb-mode disabled
  - Huấn luyện    : python train_transformer.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets.dataset import CollateFn, ImageCaptionDataset
from datasets.verify_data import split_by_image
from datasets.vocab import Vocabulary
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel
from utils.checkpoints import load_checkpoint, save_checkpoint
from utils.experiment import (
    decode_token_ids,
    load_config,
    prepare_training_splits,
    save_experimental_evidence,
)
from utils.visualizer import plot_loss_curves

try:
    import wandb
except ImportError:
    wandb = None


def split_annotations_by_image(
    annotations: list[dict[str, str]],
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Phân chia train/val theo ID ảnh duy nhất để triệt tiêu rò rỉ dữ liệu."""
    return split_by_image(annotations, val_split=val_split, seed=seed)


class CachedFeatureDataset(Dataset):
    """Dataset trả về cặp (đặc trưng ResNet-50 đã cache, caption token tensor) thay cho ảnh thô."""

    def __init__(self, annotations: list[dict[str, Any]], feature_cache: dict[str, torch.Tensor], vocab: Vocabulary):
        self.annotations = annotations
        self.feature_cache = feature_cache
        sos_id = vocab.stoi["<sos>"]
        eos_id = vocab.stoi["<eos>"]
        self.encoded_captions = [
            torch.tensor([sos_id, *vocab.numericalize(item["caption"]), eos_id], dtype=torch.long)
            for item in annotations
        ]

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_name = self.annotations[index]["image"]
        return self.feature_cache[img_name].float(), self.encoded_captions[index]


@torch.no_grad()
def build_or_load_feature_cache(
    encoder: CNNEncoder,
    image_dir: str,
    annotations: list[dict[str, Any]],
    cache_path: str,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """
    Trích xuất một lần đặc trưng (49, 2048) dạng float16 từ ResNet-50 đóng băng
    cho toàn bộ ảnh duy nhất và lưu đĩa tái sử dụng qua nhiều epoch.
    """
    feature_cache: dict[str, torch.Tensor] = {}
    if cache_path and os.path.exists(cache_path):
        loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            feature_cache.update(loaded)

    unique_images = list(dict.fromkeys(row["image"] for row in annotations))
    missing_images = [img for img in unique_images if img not in feature_cache]

    if missing_images:
        print(f"[Feature Cache] Đang trích xuất đặc trưng ResNet-50 cho {len(missing_images)} ảnh duy nhất...")
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        encoder.eval()
        for start in tqdm(range(0, len(missing_images), batch_size), desc="Cache ResNet-50", leave=False):
            batch_names = missing_images[start : start + batch_size]
            imgs = torch.stack([
                transform(Image.open(os.path.join(image_dir, name)).convert("RGB"))
                for name in batch_names
            ]).to(device)
            spatial = encoder.extract_spatial_features(imgs).half().cpu()
            for name, feat in zip(batch_names, spatial):
                feature_cache[name] = feat

        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            torch.save(feature_cache, cache_path)
            print(f"[Feature Cache] Đã lưu {len(feature_cache)} vector đặc trưng tại: {cache_path}")
    else:
        print(f"[Feature Cache] Tái sử dụng {len(unique_images)} vector đặc trưng từ '{cache_path}'.")

    return feature_cache


def get_trainable_params(encoder: CNNEncoder, decoder: TransformerDecoderModel) -> list[nn.Parameter]:
    """Lấy toàn bộ tham số cần cập nhật của encoder (tối thiểu gồm encoder.linear) và decoder."""
    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    decoder_params = [p for p in decoder.parameters() if p.requires_grad]
    return encoder_params + decoder_params


def build_optimizer_param_groups(
    encoder: CNNEncoder,
    decoder: TransformerDecoderModel,
    lr_decoder: float,
    lr_encoder: float,
) -> list[dict[str, Any]]:
    """
    Tạo danh sách parameter groups cho AdamW:
      - decoder + encoder.linear (khởi tạo mới) dùng `lr_decoder`.
      - encoder.resnet layer4 (khi fine_tune=True) dùng `lr_encoder`.
    """
    decoder_and_proj = [p for p in decoder.parameters() if p.requires_grad] + [
        p for p in encoder.linear.parameters() if p.requires_grad
    ]
    param_groups: list[dict[str, Any]] = [{"params": decoder_and_proj, "lr": lr_decoder}]

    resnet_trainable = [p for p in encoder.resnet.parameters() if p.requires_grad]
    if resnet_trainable:
        param_groups.append({"params": resnet_trainable, "lr": lr_encoder})
    return param_groups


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
    trainable_params = get_trainable_params(encoder, decoder)

    for images, captions in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        captions = captions.to(device)

        tgt_input = captions[:, :-1]
        targets = captions[:, 1:]

        optimizer.zero_grad()

        features = encoder(images)
        logits = decoder(memory=features, tgt=tgt_input, pad_idx=pad_idx)

        loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
        loss.backward()

        if grad_clip > 0 and trainable_params:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)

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
    """Đánh giá Cross-Entropy Loss trên tập Validation."""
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


@torch.no_grad()
def generate_sample_captions(
    encoder: CNNEncoder,
    decoder: TransformerDecoderModel,
    annotations: list[dict[str, Any]],
    image_dir: str,
    vocab: Vocabulary,
    device: torch.device,
    num_samples: int = 5,
    max_len: int = 25,
    beam_size: int = 3,
) -> list[dict[str, Any]]:
    """Sinh caption thử nghiệm bằng cả Greedy Search và Beam Search cho một số ảnh duy nhất."""
    encoder.eval()
    decoder.eval()

    refs_by_image: dict[str, list[str]] = {}
    for row in annotations:
        refs_by_image.setdefault(row["image"], []).append(row["caption"])

    sample_images = list(refs_by_image.keys())[:num_samples]
    if not sample_images:
        return []

    dataset = ImageCaptionDataset(
        image_dir=image_dir,
        annotations=[{"image": img_name, "caption": refs_by_image[img_name][0]} for img_name in sample_images],
        vocab=vocab,
    )

    sos_idx = vocab.stoi["<sos>"]
    eos_idx = vocab.stoi["<eos>"]
    pad_idx = vocab.stoi["<pad>"]
    results: list[dict[str, Any]] = []

    for idx, img_name in enumerate(sample_images):
        image_tensor, _ = dataset[idx]
        features = encoder(image_tensor.unsqueeze(0).to(device))

        greedy_ids = decoder.generate(
            features, beam_size=1, sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx, max_len=max_len
        )
        beam_ids = decoder.generate(
            features, beam_size=beam_size, sos_idx=sos_idx, eos_idx=eos_idx, pad_idx=pad_idx, max_len=max_len
        )
        results.append({
            "image": img_name,
            "predicted_greedy": decode_token_ids(greedy_ids, vocab),
            "predicted_beam": decode_token_ids(beam_ids, vocab),
            "greedy_token_ids": greedy_ids,
            "beam_token_ids": beam_ids,
            "ground_truths": refs_by_image[img_name],
        })

    return results


def run_sanity_check(cfg: dict[str, Any], use_wandb: bool = False) -> None:
    """Kiểm thử nhanh toàn bộ luồng Transformer (forward, backward, optimizer step, Greedy & Beam)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Sanity Check] Bắt đầu kiểm thử luồng Transformer trên {device}...")

    vocab_size = 500
    embed_dim = 256
    pad_idx = 0

    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
    ).to(device)

    encoder.train()
    decoder.train()
    param_groups = build_optimizer_param_groups(encoder, decoder, lr_decoder=2e-4, lr_encoder=5e-5)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    dummy_images = torch.randn(4, 3, 224, 224, device=device)
    dummy_captions = torch.randint(3, vocab_size, (4, 15), device=device)
    dummy_captions[:, 0] = 1
    dummy_captions[:, -1] = 2

    optimizer.zero_grad()
    features = encoder(dummy_images)
    logits = decoder(memory=features, tgt=dummy_captions[:, :-1], pad_idx=pad_idx)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    loss = criterion(logits.reshape(-1, vocab_size), dummy_captions[:, 1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(get_trainable_params(encoder, decoder), max_norm=1.0)
    optimizer.step()

    print(f"[Sanity Check] Features shape : {features.shape} (Expected: [4, 49, {embed_dim}])")
    print(f"[Sanity Check] Logits shape   : {logits.shape} (Expected: [4, 14, {vocab_size}])")
    print(f"[Sanity Check] Dummy Loss     : {loss.item():.4f}")

    encoder.eval()
    decoder.eval()
    single_mem = features[:1].detach()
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Transformer Decoder Image Captioning (Tuần 3)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Đường dẫn file config.yaml")
    parser.add_argument("--sanity-check", action="store_true", help="Chạy sanity check nhanh với tensor giả lập")
    parser.add_argument("--mock-dataset", action="store_true", help="Chạy kiểm thử trên dữ liệu giả lập")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch huấn luyện")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Giới hạn số mẫu train (chạy thử tập nhỏ)")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Giới hạn số mẫu val (chạy thử tập nhỏ)")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch_size trong config")
    parser.add_argument("--num-layers", type=int, default=None, help="Ghi đè số tầng Transformer Decoder (vd: 2 để giảm overfitting)")
    parser.add_argument("--dim-feedforward", type=int, default=None, help="Ghi đè kích thước FFN (vd: 1024)")
    parser.add_argument("--dropout", type=float, default=None, help="Ghi đè tỷ lệ dropout (vd: 0.3)")
    parser.add_argument("--weight-decay", type=float, default=None, help="Ghi đè weight_decay cho AdamW (vd: 0.01)")
    parser.add_argument("--label-smoothing", type=float, default=None, help="Hệ số label smoothing cho CrossEntropyLoss (vd: 0.1)")
    parser.add_argument("--augment", action="store_true", help="Bật Data Augmentation cho tập Train (RandomResizedCrop, Flip, ColorJitter)")
    parser.add_argument("--fine-tune-encoder", action="store_true", help="Bật fine-tune layer4 của ResNet50 (Ablation)")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Ghi đè đường dẫn lưu checkpoint")
    parser.add_argument("--cache-features", action="store_true", help="Cache đặc trưng ResNet-50 đóng băng để tăng tốc train")
    parser.add_argument("--feature-cache-path", type=str, default="outputs/cache/resnet50_uitviic.pt", help="Đường dẫn cache đặc trưng")
    parser.add_argument("--early-stopping", type=int, default=None, help="Dừng sớm nếu Val Loss không giảm sau N epoch")
    parser.add_argument("--beam-size", type=int, default=3, help="Kích thước beam khi sinh caption thử nghiệm")
    parser.add_argument("--evidence-dir", type=str, default="outputs/transformer_run", help="Thư mục lưu bằng chứng thực nghiệm")
    parser.add_argument("--num-sample-captions", type=int, default=5, help="Số ảnh sinh thử caption từ best checkpoint")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="disabled")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_cfg = cfg.setdefault("transformer", dict(cfg.get("model", {})))
    data_cfg = cfg["data"]

    cfg.setdefault("wandb", {})["mode"] = args.wandb_mode
    if args.wandb_mode == "disabled":
        cfg["wandb"]["enabled"] = False
    if args.epochs is not None:
        t_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        data_cfg["batch_size"] = args.batch_size
    if args.num_layers is not None:
        t_cfg["num_layers"] = args.num_layers
    if args.dim_feedforward is not None:
        t_cfg["dim_feedforward"] = args.dim_feedforward
    if args.dropout is not None:
        t_cfg["dropout"] = args.dropout
    if args.weight_decay is not None:
        t_cfg["weight_decay"] = args.weight_decay
    if args.label_smoothing is not None:
        t_cfg["label_smoothing"] = args.label_smoothing
    if args.augment:
        t_cfg["augment"] = True
    if args.fine_tune_encoder:
        t_cfg["fine_tune_encoder"] = True
    if args.checkpoint_path:
        t_cfg["checkpoint_path"] = args.checkpoint_path

    if args.sanity_check:
        run_sanity_check(cfg, use_wandb=cfg["wandb"].get("enabled", False))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện Transformer: {device}")

    temp_mock_ctx = tempfile.TemporaryDirectory()
    image_dir, train_ann, val_ann, vocab, data_report, using_mock = prepare_training_splits(
        cfg=cfg,
        temp_mock_dir=temp_mock_ctx.name,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        allow_mock_fallback=args.mock_dataset,
    )
    if using_mock:
        print("\n[CHẾ ĐỘ MOCK] Đang chạy luồng Transformer trên tập dữ liệu giả lập (0% data leakage).\n")

    pad_idx = vocab.stoi["<pad>"]
    vocab_size = len(vocab)

    embed_dim = t_cfg.get("embed_dim", 512)
    fine_tune_encoder = t_cfg.get("fine_tune_encoder", False)
    encoder = CNNEncoder(
        embed_dim=embed_dim,
        fine_tune=fine_tune_encoder,
    ).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=t_cfg.get("nhead", 8),
        num_layers=t_cfg.get("num_layers", 4),
        dim_feedforward=t_cfg.get("dim_feedforward", 2048),
        dropout=t_cfg.get("dropout", 0.1),
    ).to(device)

    use_augment = bool(t_cfg.get("augment", False))
    use_feature_cache = bool(args.cache_features and not fine_tune_encoder and not use_augment)
    if args.cache_features and fine_tune_encoder:
        print("[Cảnh báo] Bỏ qua --cache-features vì đang bật fine_tune_encoder=True.")
    elif args.cache_features and use_augment:
        print("[Cảnh báo] Bỏ qua --cache-features vì đang bật Data Augmentation (--augment).")

    if use_feature_cache:
        cache_path = "" if using_mock else args.feature_cache_path
        feature_cache = build_or_load_feature_cache(
            encoder=encoder,
            image_dir=image_dir,
            annotations=train_ann + val_ann,
            cache_path=cache_path,
            device=device,
        )
        train_dataset: Dataset = CachedFeatureDataset(train_ann, feature_cache, vocab)
        val_dataset: Dataset = CachedFeatureDataset(val_ann, feature_cache, vocab)
    else:
        train_dataset = ImageCaptionDataset(image_dir, train_ann, vocab, augment=use_augment)
        val_dataset = ImageCaptionDataset(image_dir, val_ann, vocab, augment=False)

    default_bs = 4 if using_mock else data_cfg.get("batch_size", 32)
    batch_size = min(default_bs, max(1, len(train_dataset)))
    num_workers = 0 if (os.name == "nt" or use_feature_cache) else data_cfg.get("num_workers", 2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=CollateFn(pad_idx=pad_idx),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(batch_size, max(1, len(val_dataset))),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=CollateFn(pad_idx=pad_idx),
    )

    lr_decoder = t_cfg.get("lr_decoder", t_cfg.get("lr", 2e-4))
    lr_encoder = t_cfg.get("lr_encoder", 5e-5)
    weight_decay = t_cfg.get("weight_decay", 1e-4)

    param_groups = build_optimizer_param_groups(encoder, decoder, lr_decoder=lr_decoder, lr_encoder=lr_encoder)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    epochs = t_cfg.get("epochs", 5 if using_mock else 20)
    if using_mock and args.epochs is None:
        epochs = 5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    label_smoothing = float(t_cfg.get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=label_smoothing)

    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    trainable_param_count = sum(p.numel() for p in get_trainable_params(encoder, decoder))

    use_wandb = cfg.get("wandb", {}).get("enabled", False) and wandb is not None
    if use_wandb:
        try:
            wandb.init(
                project=cfg["wandb"].get("project", "vietnamese-image-captioning"),
                name=cfg["wandb"].get("run_name", "transformer-decoder"),
                config=cfg,
                mode=cfg["wandb"].get("mode", "online"),
            )
        except Exception as exc:
            print(f"[Cảnh báo] Không thể khởi tạo W&B ({exc}). Tiếp tục chạy không dùng W&B.")
            use_wandb = False

    grad_clip = t_cfg.get("grad_clip", 1.0)
    checkpoint_path = t_cfg.get("checkpoint_path", "checkpoints/transformer_best.pt")
    loss_plot_path = t_cfg.get("loss_plot_path", "outputs/transformer_loss_curve.png")

    best_val_loss = float("inf")
    no_improve_epochs = 0
    train_losses: list[float] = []
    val_losses: list[float] = []
    history: list[dict[str, Any]] = []

    print(f"\nBắt đầu huấn luyện Transformer Decoder trong tối đa {epochs} epoch...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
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
        dt = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "lr": round(current_lr, 8),
            "epoch_time_sec": round(dt, 2),
        })

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] - "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.6f} ({dt:.1f}s)"
        )

        if use_wandb and wandb.run is not None:
            wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": current_lr})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve_epochs = 0
            save_checkpoint(
                path=checkpoint_path,
                encoder=encoder,
                decoder=decoder,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                extra={
                    "model_type": "transformer",
                    "vocab_size": vocab_size,
                    "num_layers": t_cfg.get("num_layers", 4),
                    "dim_feedforward": t_cfg.get("dim_feedforward", 2048),
                    "dropout": t_cfg.get("dropout", 0.1),
                    "label_smoothing": label_smoothing,
                    "augment": use_augment,
                },
            )
            print(f"  ==> Đã lưu best checkpoint (val_loss: {val_loss:.4f}) vào: {checkpoint_path}")
        else:
            no_improve_epochs += 1
            if args.early_stopping and no_improve_epochs >= args.early_stopping:
                print(f"  [Early Stopping] Val Loss không giảm sau {args.early_stopping} epoch liên tiếp. Dừng sớm tại epoch {epoch}.")
                break

    # Vẽ biểu đồ loss
    plot_loss_curves(
        train_losses,
        val_losses,
        save_path=loss_plot_path,
        title="Training & Validation Loss (Proposed CNN + Transformer Decoder)",
    )
    evidence_plot_path = os.path.join(args.evidence_dir, "loss_curve.png")
    plot_loss_curves(
        train_losses,
        val_losses,
        save_path=evidence_plot_path,
        title="Training & Validation Loss (Proposed CNN + Transformer Decoder)",
    )

    # Xác thực nạp lại best checkpoint & sinh caption bằng Greedy + Beam Search
    ckpt = load_checkpoint(checkpoint_path, encoder, decoder, optimizer=optimizer, device=device)
    print(f"\n[Checkpoint Verify] Nạp lại '{checkpoint_path}' thành công (epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f}).")

    sample_captions = generate_sample_captions(
        encoder=encoder,
        decoder=decoder,
        annotations=val_ann if val_ann else train_ann,
        image_dir=image_dir,
        vocab=vocab,
        device=device,
        num_samples=args.num_sample_captions,
        beam_size=args.beam_size,
    )

    print("\n--- Caption sinh thử từ best checkpoint (Greedy vs Beam Search) ---")
    for item in sample_captions:
        print(f"  Ảnh: {item['image']}")
        print(f"    Greedy Search : {item['predicted_greedy']}")
        print(f"    Beam-{args.beam_size}        : {item['predicted_beam']}")
        print(f"    Tham chiếu    : {item['ground_truths'][0]}")

    model_stats = {
        "model_type": "proposed_transformer",
        "device": str(device),
        "vocab_size": vocab_size,
        "total_params": total_params,
        "trainable_params": trainable_param_count,
        "initial_train_loss": train_losses[0],
        "final_train_loss": train_losses[-1],
        "best_val_loss": best_val_loss,
        "loss_reduced": train_losses[-1] < train_losses[0],
        "beam_size": args.beam_size,
        "num_layers": t_cfg.get("num_layers", 4),
        "dim_feedforward": t_cfg.get("dim_feedforward", 2048),
        "dropout": t_cfg.get("dropout", 0.1),
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "augment": use_augment,
        "mock_dataset": using_mock,
    }
    save_experimental_evidence(
        evidence_dir=args.evidence_dir,
        cfg=cfg,
        data_report=data_report,
        history=history,
        checkpoint_path=checkpoint_path,
        loss_plot_path=loss_plot_path,
        sample_captions=sample_captions,
        model_stats=model_stats,
    )
    print(f"\n[Bằng chứng thực nghiệm] Đã lưu đầy đủ tại: {args.evidence_dir}/")

    if use_wandb and wandb.run is not None:
        wandb.finish()
    temp_mock_ctx.cleanup()
    print("\n[THÀNH CÔNG] Hoàn tất chu trình huấn luyện Transformer Tuần 3!")


if __name__ == "__main__":
    main()
