"""
Huấn luyện Mô hình Baseline (CNNEncoder + BahdanauAttention + LSTMDecoder).

Tích hợp đầy đủ quy trình Tuần 2 (Phần 1, 2, 3, 4):
  - Kiểm tra dữ liệu & xác thực tách biệt train-val-test theo ảnh (`datasets.verify_data`).
  - Hỗ trợ chạy thử tập nhỏ (`--epochs`, `--max-train-samples`, `--mock-dataset`)
    để xác nhận loss giảm và lưu/nạp checkpoint.
  - Lưu trọn bộ bằng chứng thực nghiệm ra `outputs/baseline_run/` (cấu hình, thống kê dữ liệu,
    log train/val loss JSON & CSV, biểu đồ loss, checkpoint tốt nhất và vài caption sinh thử).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import tempfile
import time
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "outputs/.matplotlib")

import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset import CollateFn, ImageCaptionDataset
from datasets.verify_data import (
    audit_splits,
    filter_existing_images,
    load_annotations_safe,
    print_audit_report,
    split_by_image,
)
from datasets.vocab import Vocabulary
from models.baseline_lstm import LSTMDecoder
from models.encoder import CNNEncoder
from utils.checkpoints import load_checkpoint, save_checkpoint
from utils.visualizer import plot_loss_curves, visualize_attention

try:
    import wandb
except ImportError:
    wandb = None


def load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _decode_token_ids(token_ids: list[int], vocab: Vocabulary) -> str:
    """Chuyển chuỗi token ID thành câu tiếng Việt bỏ dấu nối từ ghép `_`."""
    special = {"<pad>", "<sos>", "<eos>"}
    words = [vocab.itos.get(idx, "<unk>") for idx in token_ids]
    words = [w.replace("_", " ") for w in words if w not in special]
    return " ".join(words)


def _subset_by_image(annotations: list[dict[str, Any]], max_samples: int | None) -> list[dict[str, Any]]:
    """Cắt tập con theo nguyên ảnh để không làm vỡ cấu trúc multi-caption của một ảnh."""
    if not max_samples or max_samples >= len(annotations):
        return annotations
    selected: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    by_image: dict[str, list[dict[str, Any]]] = {}
    for row in annotations:
        by_image.setdefault(row["image"], []).append(row)
    for img_name, rows in by_image.items():
        if img_name in seen_images:
            continue
        selected.extend(rows)
        seen_images.add(img_name)
        if len(selected) >= max_samples:
            break
    return selected


def _create_mock_dataset(temp_dir: str) -> tuple[str, list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], Vocabulary]:
    """Tạo bộ dữ liệu giả lập tách biệt hoàn toàn theo ảnh khi dữ liệu thật chưa sẵn sàng."""
    img_dir = os.path.join(temp_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    train_samples = [
        ("mock_train_01.jpg", "một chú chó màu nâu đang chạy trên bãi cỏ xanh ."),
        ("mock_train_01.jpg", "con chó đang chơi đùa ngoài công viên dưới trời nắng ."),
        ("mock_train_02.jpg", "người đàn ông đang đi xe máy trên đường phố đông đúc ."),
        ("mock_train_02.jpg", "một chiếc xe máy chạy nhanh qua ngã tư đường ."),
        ("mock_train_03.jpg", "một đĩa thức ăn gồm cơm sườn và rau đặt trên bàn ."),
        ("mock_train_04.jpg", "nhóm sinh viên đang ngồi học bài trong thư viện ."),
        ("mock_train_05.jpg", "chiếc thuyền buồm nhỏ đang trôi trên mặt biển ."),
        ("mock_train_06.jpg", "con mèo trắng nằm ngủ trên ghế gỗ cạnh cửa sổ ."),
    ]
    val_samples = [
        ("mock_val_01.jpg", "một chú chó đang nằm trên bãi cỏ ."),
        ("mock_val_02.jpg", "chiếc thuyền nhỏ trôi trên mặt biển lúc hoàng hôn ."),
    ]
    test_samples = [
        ("mock_test_01.jpg", "người đàn ông ngồi trên ghế gỗ ngoài công viên ."),
    ]

    all_rows = train_samples + val_samples + test_samples
    for idx, (img_name, _) in enumerate(all_rows):
        p = os.path.join(img_dir, img_name)
        if not os.path.exists(p):
            img = Image.new("RGB", (224, 224), color=((idx * 37) % 255, 130, 180))
            img.save(p)

    train_ann = [{"image": img, "caption": cap} for img, cap in train_samples]
    val_ann = [{"image": img, "caption": cap} for img, cap in val_samples]
    test_ann = [{"image": img, "caption": cap} for img, cap in test_samples]

    vocab = Vocabulary(freq_threshold=1)
    vocab.build_vocabulary([item["caption"] for item in train_ann])
    return img_dir, train_ann, val_ann, test_ann, vocab


def train_one_epoch(
    encoder: CNNEncoder,
    decoder: LSTMDecoder,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    vocab_size: int,
    grad_clip: float = 5.0,
) -> float:
    encoder.train()
    decoder.train()
    total_loss = 0.0

    for images, captions in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        captions = captions.to(device)

        optimizer.zero_grad()
        features = encoder(images)
        outputs = decoder(features, captions)

        # captions[:, 1:] là chuỗi đích từ token đầu tiên sau <sos> đến <eos>
        targets = captions[:, 1:]
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), grad_clip)
            if any(p.requires_grad for p in encoder.parameters()):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in encoder.parameters() if p.requires_grad], grad_clip
                )
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate_loss(
    encoder: CNNEncoder,
    decoder: LSTMDecoder,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    vocab_size: int,
) -> float:
    encoder.eval()
    decoder.eval()
    total_loss = 0.0

    for images, captions in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        captions = captions.to(device)

        features = encoder(images)
        outputs = decoder(features, captions)
        targets = captions[:, 1:]
        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))
        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.no_grad()
def generate_sample_captions(
    encoder: CNNEncoder,
    decoder: LSTMDecoder,
    annotations: list[dict[str, Any]],
    image_dir: str,
    vocab: Vocabulary,
    device: torch.device,
    num_samples: int = 5,
    max_len: int = 25,
    attention_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Sinh câu thử nghiệm bằng Greedy Search và xuất bản đồ nhiệt Bahdanau Attention."""
    encoder.eval()
    decoder.eval()

    # Gom ground-truth theo từng ảnh duy nhất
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
    results: list[dict[str, Any]] = []
    if attention_dir:
        os.makedirs(attention_dir, exist_ok=True)

    for idx, img_name in enumerate(sample_images):
        image_tensor, _ = dataset[idx]
        encoder_out = encoder(image_tensor.unsqueeze(0).to(device))
        token_ids, alphas = decoder.generate(encoder_out, sos_idx=sos_idx, eos_idx=eos_idx, max_len=max_len)
        predicted = _decode_token_ids(token_ids, vocab)

        attn_path = None
        if attention_dir and alphas:
            words = [vocab.itos.get(tid, "<unk>") for tid in token_ids]
            stem = os.path.splitext(img_name)[0]
            attn_path = os.path.join(attention_dir, f"attn_{idx + 1:02d}_{stem}.png")
            img_full_path = os.path.join(image_dir, img_name)
            if os.path.exists(img_full_path):
                visualize_attention(img_full_path, words, alphas, save_path=attn_path)

        results.append({
            "image": img_name,
            "predicted_caption": predicted,
            "predicted_token_ids": token_ids,
            "ground_truths": refs_by_image[img_name],
            "attention_map_path": attn_path,
        })

    return results


def save_experimental_evidence(
    evidence_dir: str,
    cfg: dict[str, Any],
    data_report: dict[str, Any],
    history: list[dict[str, Any]],
    checkpoint_path: str,
    loss_plot_path: str,
    sample_captions: list[dict[str, Any]],
    model_stats: dict[str, Any],
) -> None:
    """Lưu trọn bộ bằng chứng thực nghiệm phục vụ đánh giá Tuần 2 & Milestone Tuần 3."""
    os.makedirs(evidence_dir, exist_ok=True)

    # 1. Lưu cấu hình + thống kê tham số
    config_out = {
        "config": cfg,
        "model_stats": model_stats,
        "checkpoint_path": checkpoint_path,
        "loss_plot_path": loss_plot_path,
    }
    with open(os.path.join(evidence_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(config_out, f, ensure_ascii=False, indent=2)

    # 2. Lưu báo cáo dữ liệu (kiểm tra ảnh tồn tại & tách biệt train-val-test)
    with open(os.path.join(evidence_dir, "data_audit.json"), "w", encoding="utf-8") as f:
        json.dump(data_report, f, ensure_ascii=False, indent=2)

    # 3. Lưu log train/val loss dưới cả JSON và CSV
    with open(os.path.join(evidence_dir, "train_val_loss.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    with open(os.path.join(evidence_dir, "train_val_loss.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "epoch_time_sec"])
        writer.writeheader()
        for row in history:
            writer.writerow(row)

    # 4. Lưu các câu caption sinh thử (JSON + TXT dễ đọc)
    with open(os.path.join(evidence_dir, "sample_captions.json"), "w", encoding="utf-8") as f:
        json.dump(sample_captions, f, ensure_ascii=False, indent=2)

    with open(os.path.join(evidence_dir, "sample_captions.txt"), "w", encoding="utf-8") as f:
        for i, item in enumerate(sample_captions, 1):
            f.write(f"[{i}] Image: {item['image']}\n")
            f.write(f"    Predicted   : {item['predicted_caption']}\n")
            for gt in item["ground_truths"]:
                f.write(f"    GroundTruth : {gt}\n")
            f.write("\n")


def run_sanity_check(cfg: dict[str, Any], use_wandb: bool = False) -> None:
    """Chạy kiểm thử nhanh luồng CNNEncoder + LSTMDecoder + W&B cho Tuần 1."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 1000
    embed_dim = cfg["model"]["embed_dim"]
    decoder_dim = cfg["model"]["decoder_dim"]
    attention_dim = cfg["model"]["attention_dim"]

    if use_wandb and wandb is not None:
        try:
            wandb.init(
                project=cfg["wandb"]["project"],
                name="tv2-week1-sanity-check",
                config=cfg,
                mode=cfg["wandb"].get("mode", "offline"),
            )
        except Exception:
            use_wandb = False

    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = LSTMDecoder(
        embed_dim=embed_dim,
        decoder_dim=decoder_dim,
        vocab_size=vocab_size,
        attention_dim=attention_dim,
    ).to(device)

    dummy_images = torch.randn(4, 3, 224, 224, device=device)
    dummy_captions = torch.randint(0, vocab_size, (4, 15), device=device)

    features = encoder(dummy_images)
    outputs = decoder(features, dummy_captions)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    loss = criterion(outputs.reshape(-1, vocab_size), dummy_captions[:, 1:].reshape(-1))

    print(f"[Sanity Check] Device        : {device}")
    print(f"[Sanity Check] Encoder shape : {features.shape} (Expected: [4, 49, {embed_dim}])")
    print(f"[Sanity Check] Decoder shape : {outputs.shape} (Expected: [4, 14, {vocab_size}])")
    print(f"[Sanity Check] Dummy Loss    : {loss.item():.4f}")

    if use_wandb and wandb is not None and wandb.run is not None:
        wandb.log({"sanity_check_loss": loss.item()})
        wandb.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Baseline CNN + LSTM Attention")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--sanity-check", action="store_true", help="Chạy sanity check 1 batch giả lập")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch huấn luyện (vd: chạy thử 3 epoch)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Giới hạn số mẫu train (chạy thử tập nhỏ)")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Giới hạn số mẫu val (chạy thử tập nhỏ)")
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch_size trong config")
    parser.add_argument("--fine-tune-encoder", action="store_true", help="Bật fine-tune layer4 của ResNet50 (Ablation)")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Ghi đè đường dẫn lưu checkpoint")
    parser.add_argument("--evidence-dir", type=str, default="outputs/baseline_run", help="Thư mục lưu bằng chứng thực nghiệm")
    parser.add_argument("--num-sample-captions", type=int, default=8, help="Số ảnh sinh thử caption & vẽ Attention Map từ best checkpoint")
    parser.add_argument("--mock-dataset", action="store_true", help="Chạy thử trên tập nhỏ giả lập khi chưa có dữ liệu thật")
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.wandb_mode:
        cfg["wandb"]["mode"] = args.wandb_mode
        if args.wandb_mode == "disabled":
            cfg["wandb"]["enabled"] = False
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.fine_tune_encoder:
        cfg["model"]["fine_tune_encoder"] = True
    if args.checkpoint_path:
        cfg["training"]["checkpoint_path"] = args.checkpoint_path

    if args.sanity_check:
        run_sanity_check(cfg, use_wandb=cfg["wandb"]["enabled"])
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện Baseline: {device}")

    temp_mock_ctx = None
    if args.mock_dataset:
        print("[CHẾ ĐỘ CHẠY THỬ MOCK] Tạo tập nhỏ tách biệt theo ảnh để kiểm chứng toàn bộ luồng Baseline...")
        temp_mock_ctx = tempfile.TemporaryDirectory()
        image_dir, train_ann, val_ann, test_ann, vocab = _create_mock_dataset(temp_mock_ctx.name)
        if args.epochs is None:
            cfg["training"]["epochs"] = 5
        if args.batch_size is None:
            cfg["data"]["batch_size"] = 4
    else:
        image_dir = cfg["data"]["image_dir"]
        train_ann = load_annotations_safe(cfg["data"]["annotations_path"])
        if not train_ann:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu train tại '{cfg['data']['annotations_path']}'. "
                "Vui lòng chạy 'python datasets/prepare_uitviic.py --apply' hoặc truyền '--mock-dataset' để chạy thử."
            )
        if not os.path.isdir(image_dir):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục ảnh '{image_dir}'. "
                "Hãy tải/copy ảnh COCO vào thư mục này hoặc truyền '--mock-dataset' để chạy thử."
            )

        val_ann = load_annotations_safe(cfg["data"].get("val_annotations_path"))
        test_ann = load_annotations_safe(cfg["data"].get("test_annotations_path"))

        if not val_ann:
            train_ann, val_ann = split_by_image(train_ann, val_split=cfg["data"]["val_split"], seed=42)

        # Nạp hoặc xây vocab CHỈ từ tập train
        vocab = Vocabulary(freq_threshold=cfg["data"]["freq_threshold"])
        vocab_path = cfg["data"]["vocab_path"]
        if os.path.exists(vocab_path):
            vocab.load(vocab_path)
            print(f"Đã nạp vocab từ '{vocab_path}' ({len(vocab)} từ).")
        else:
            os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
            vocab.build_vocabulary([item["caption"] for item in train_ann])
            vocab.save(vocab_path)
            print(f"Đã xây dựng và lưu vocab mới tại '{vocab_path}' ({len(vocab)} từ).")

    # Cắt tập nhỏ nếu người dùng chỉ định chạy smoke trên tập thật
    train_ann = _subset_by_image(train_ann, args.max_train_samples)
    val_ann = _subset_by_image(val_ann, args.max_val_samples)

    # 1. Kiểm tra ảnh tồn tại + thống kê train/val/test + bảo đảm tách biệt theo ảnh
    data_report = audit_splits(train_ann, val_ann, test_ann, image_dir=image_dir)
    print_audit_report(data_report)
    assert data_report["is_disjoint_by_image"], (
        f"Phát hiện rò rỉ dữ liệu giữa các tập! Ví dụ: {data_report['overlaps']['examples']}"
    )

    # Lọc bỏ các mẫu bị thiếu ảnh (nếu có) để tránh FileNotFoundError khi train
    train_ann, train_missing = filter_existing_images(train_ann, image_dir)
    val_ann, val_missing = filter_existing_images(val_ann, image_dir)
    if train_missing or val_missing:
        print(f"[Cảnh báo] Đã lọc bỏ mẫu thiếu ảnh (train missing: {len(train_missing)}, val missing: {len(val_missing)}).")

    if not train_ann or not val_ann:
        raise RuntimeError("Không đủ ảnh tồn tại trong train hoặc val để bắt đầu huấn luyện.")

    pad_idx = vocab.stoi["<pad>"]
    train_dataset = ImageCaptionDataset(image_dir, train_ann, vocab)
    val_dataset = ImageCaptionDataset(image_dir, val_ann, vocab)

    num_workers = 0 if os.name == "nt" else cfg["data"].get("num_workers", 2)
    batch_size = min(cfg["data"]["batch_size"], max(1, len(train_dataset)))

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

    # 2. Khởi tạo Encoder & Decoder Baseline
    vocab_size = len(vocab)
    encoder = CNNEncoder(
        embed_dim=cfg["model"]["embed_dim"],
        fine_tune=cfg["model"]["fine_tune_encoder"],
    ).to(device)
    decoder = LSTMDecoder(
        embed_dim=cfg["model"]["embed_dim"],
        decoder_dim=cfg["model"]["decoder_dim"],
        vocab_size=vocab_size,
        attention_dim=cfg["model"]["attention_dim"],
    ).to(device)

    params = [{"params": decoder.parameters(), "lr": cfg["training"]["lr_decoder"]}]
    encoder_trainable = [p for p in encoder.parameters() if p.requires_grad]
    if encoder_trainable:
        params.append({"params": encoder_trainable, "lr": cfg["training"]["lr_encoder"]})

    optimizer = torch.optim.Adam(params)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad) + sum(
        p.numel() for p in decoder.parameters() if p.requires_grad
    )

    use_wandb = cfg["wandb"]["enabled"] and wandb is not None
    if use_wandb:
        try:
            wandb.init(
                project=cfg["wandb"]["project"],
                name=cfg["wandb"]["run_name"],
                config=cfg,
                mode=cfg["wandb"].get("mode", "online"),
            )
        except Exception as exc:
            print(f"[Cảnh báo] Không thể khởi tạo W&B ({exc}). Tiếp tục chạy không dùng W&B.")
            use_wandb = False

    # 3. Huấn luyện + theo dõi Train/Val Loss + lưu Best Checkpoint
    best_val_loss = float("inf")
    train_losses: list[float] = []
    val_losses: list[float] = []
    history: list[dict[str, Any]] = []
    epochs = cfg["training"]["epochs"]
    checkpoint_path = cfg["training"]["checkpoint_path"]
    loss_plot_path = cfg["training"]["loss_plot_path"]

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            encoder,
            decoder,
            train_loader,
            criterion,
            optimizer,
            device,
            vocab_size,
            grad_clip=cfg["training"]["grad_clip"],
        )
        val_loss = evaluate_loss(encoder, decoder, val_loader, criterion, device, vocab_size)
        dt = time.time() - t0

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "epoch_time_sec": round(dt, 2),
        })

        print(f"Epoch [{epoch}/{epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} ({dt:.1f}s)")

        if use_wandb and wandb.run is not None:
            wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=checkpoint_path,
                encoder=encoder,
                decoder=decoder,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                extra={"vocab_size": vocab_size, "model_type": "baseline_lstm"},
            )
            print(f"  -> Đã lưu best checkpoint tới {checkpoint_path}")

    # 4. Vẽ biểu đồ loss
    plot_loss_curves(train_losses, val_losses, save_path=loss_plot_path)
    evidence_plot_path = os.path.join(args.evidence_dir, "loss_curve.png")
    plot_loss_curves(train_losses, val_losses, save_path=evidence_plot_path)

    # 5. Xác thực nạp lại checkpoint tốt nhất và sinh vài caption thử nghiệm
    ckpt = load_checkpoint(checkpoint_path, encoder, decoder, optimizer=optimizer, device=device)
    print(f"\n[Checkpoint Verify] Nạp lại '{checkpoint_path}' thành công (epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f}).")

    eval_source = test_ann if test_ann else (val_ann if val_ann else train_ann)
    attention_dir = os.path.join(args.evidence_dir, "attention_maps")
    sample_captions = generate_sample_captions(
        encoder=encoder,
        decoder=decoder,
        annotations=eval_source,
        image_dir=image_dir,
        vocab=vocab,
        device=device,
        num_samples=args.num_sample_captions,
        attention_dir=attention_dir,
    )

    print("\n--- Caption sinh thử từ best checkpoint ---")
    for item in sample_captions:
        print(f"  Ảnh: {item['image']}")
        print(f"    Dự đoán   : {item['predicted_caption']}")
        print(f"    Tham chiếu: {item['ground_truths'][0]}")

    # 6. Lưu đầy đủ bằng chứng thực nghiệm
    model_stats = {
        "device": str(device),
        "vocab_size": vocab_size,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "initial_train_loss": train_losses[0],
        "final_train_loss": train_losses[-1],
        "best_val_loss": best_val_loss,
        "loss_reduced": train_losses[-1] < train_losses[0],
        "mock_dataset": bool(args.mock_dataset),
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
    if temp_mock_ctx is not None:
        temp_mock_ctx.cleanup()


if __name__ == "__main__":
    main()
