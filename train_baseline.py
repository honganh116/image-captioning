import argparse
import json
import os
import random
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.vocab import Vocabulary
from datasets.dataset import ImageCaptionDataset, CollateFn
from models.encoder import CNNEncoder
from models.baseline_lstm import LSTMDecoder
from utils.checkpoints import save_checkpoint
from utils.visualizer import plot_loss_curves

try:
    import wandb
except ImportError:
    wandb = None


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def run_sanity_check(cfg: dict, use_wandb: bool = False) -> None:
    """Chạy kiểm thử nhanh luồng CNNEncoder + LSTMDecoder + W&B cho Tuần 1."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 1000
    embed_dim = cfg["model"]["embed_dim"]
    decoder_dim = cfg["model"]["decoder_dim"]
    attention_dim = cfg["model"]["attention_dim"]

    if use_wandb and wandb is not None:
        wandb.init(
            project=cfg["wandb"]["project"],
            name="tv2-week1-sanity-check",
            config=cfg,
            mode=cfg["wandb"].get("mode", "offline"),
        )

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


def main():
    parser = argparse.ArgumentParser(description="Train Baseline CNN + LSTM Attention")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--sanity-check", action="store_true", help="Chạy sanity check Tuần 1 với dữ liệu giả lập")
    parser.add_argument("--wandb-mode", type=str, default=None, choices=["online", "offline", "disabled"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.wandb_mode:
        cfg["wandb"]["mode"] = args.wandb_mode
        if args.wandb_mode == "disabled":
            cfg["wandb"]["enabled"] = False

    if args.sanity_check:
        run_sanity_check(cfg, use_wandb=cfg["wandb"]["enabled"])
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(cfg["data"]["annotations_path"], "r", encoding="utf-8") as f:
        annotations = json.load(f)

    vocab = Vocabulary(freq_threshold=cfg["data"]["freq_threshold"])
    vocab_path = cfg["data"]["vocab_path"]
    if os.path.exists(vocab_path):
        vocab.load(vocab_path)
    else:
        os.makedirs(os.path.dirname(vocab_path) or ".", exist_ok=True)
        vocab.build_vocabulary([item["caption"] for item in annotations])
        vocab.save(vocab_path)

    val_ann_path = cfg["data"].get("val_annotations_path")
    val_ann = []
    if val_ann_path and os.path.exists(val_ann_path):
        with open(val_ann_path, "r", encoding="utf-8") as f:
            val_ann = json.load(f)

    if val_ann:
        train_ann = annotations
    else:
        # Nếu chưa có file val riêng hoặc captions_val.json rỗng (chế độ --only-val2014),
        # tự động chia theo ID ảnh duy nhất từ tập train để tránh rò rỉ dữ liệu
        unique_images = list(dict.fromkeys(item["image"] for item in annotations))
        random.seed(42)
        random.shuffle(unique_images)
        val_count = max(1, int(len(unique_images) * cfg["data"]["val_split"]))
        val_images = set(unique_images[:val_count])
        train_ann = [item for item in annotations if item["image"] not in val_images]
        val_ann = [item for item in annotations if item["image"] in val_images]

    pad_idx = vocab.stoi["<pad>"]
    train_dataset = ImageCaptionDataset(cfg["data"]["image_dir"], train_ann, vocab)
    val_dataset = ImageCaptionDataset(cfg["data"]["image_dir"], val_ann, vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=CollateFn(pad_idx=pad_idx),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        collate_fn=CollateFn(pad_idx=pad_idx),
    )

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

    use_wandb = cfg["wandb"]["enabled"] and wandb is not None
    if use_wandb:
        wandb.init(
            project=cfg["wandb"]["project"],
            name=cfg["wandb"]["run_name"],
            config=cfg,
            mode=cfg["wandb"].get("mode", "online"),
        )

    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    for epoch in range(1, cfg["training"]["epochs"] + 1):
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

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch [{epoch}/{cfg['training']['epochs']}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if use_wandb and wandb.run is not None:
            wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                path=cfg["training"]["checkpoint_path"],
                encoder=encoder,
                decoder=decoder,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                extra={"vocab_size": vocab_size},
            )
            print(f"  -> Saved best checkpoint to {cfg['training']['checkpoint_path']}")

    plot_loss_curves(train_losses, val_losses, save_path=cfg["training"]["loss_plot_path"])
    if use_wandb and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
