from __future__ import annotations

import argparse
import io
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import torch
import yaml


def plot_loss_curves(
    train_losses: list[float],
    val_losses: list[float],
    save_path: str = "outputs/baseline_loss_curve.png",
    title: str = "Training & Validation Loss",
) -> None:
    """Vẽ và lưu biểu đồ Train/Val Loss qua các epoch."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    if val_losses:
        plt.plot(epochs, val_losses, marker="s", label="Val Loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def render_attention_image(
    image: Image.Image,
    words: list[str],
    alphas: list[torch.Tensor],
    dpi: int = 150,
) -> Image.Image:
    """
    Vẽ lưới bản đồ nhiệt Bahdanau Attention (7x7) chồng lên ảnh PIL và trả về PIL.Image.
    Dùng matplotlib Figure/FigureCanvasAgg độc lập để an toàn đa luồng trên Gradio Web Demo.
    """
    resized = image.convert("RGB").resize((224, 224))
    pairs = list(zip(words, alphas))
    num_words = len(pairs)
    cols = min(5, max(1, num_words + 1))
    rows = int(np.ceil((num_words + 1) / cols))

    fig = Figure(figsize=(cols * 3, rows * 3), dpi=dpi)
    FigureCanvas(fig)

    ax0 = fig.add_subplot(rows, cols, 1)
    ax0.imshow(resized)
    ax0.set_title("<start>")
    ax0.axis("off")

    for i, (word, alpha) in enumerate(pairs):
        ax = fig.add_subplot(rows, cols, i + 2)
        ax.imshow(resized)
        attn_map = alpha.detach().cpu().view(7, 7).numpy()
        # Chuẩn hóa min-max về [0, 1] để làm nổi bật vùng ảnh được chú ý nhất ở mỗi bước sinh từ
        attn_norm = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        attn_img = Image.fromarray((attn_norm * 255).astype(np.uint8)).resize(
            (224, 224), resample=Image.Resampling.BILINEAR
        )
        ax.imshow(attn_img, cmap="jet", alpha=0.45)
        ax.set_title(word.replace("_", " "))
        ax.axis("off")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    overlay = Image.open(buf).convert("RGB")
    overlay.load()
    buf.close()
    return overlay


def visualize_attention(
    image_path: str,
    words: list[str],
    alphas: list[torch.Tensor],
    save_path: str = "outputs/attention_map.png",
) -> None:
    """Trực quan hóa trọng số Bahdanau Attention (7x7) chồng lên ảnh gốc và lưu ra file PNG."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    overlay = render_attention_image(image, words, alphas)
    overlay.save(save_path)


def main() -> None:
    """CLI xuất bản đồ nhiệt chú ý Bahdanau Attention cho 5-10 ảnh trên tập test/val."""
    from datasets.dataset import ImageCaptionDataset
    from datasets.verify_data import filter_existing_images, load_annotations_safe
    from datasets.vocab import Vocabulary
    from models.baseline_lstm import LSTMDecoder
    from models.encoder import CNNEncoder
    from utils.checkpoints import load_checkpoint

    parser = argparse.ArgumentParser(description="Trực quan hóa Bahdanau Attention Maps từ Baseline Checkpoint")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Đường dẫn tới baseline_best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train"])
    parser.add_argument("--num-samples", type=int, default=8, help="Số ảnh cần vẽ bản đồ chú ý (5-10 ảnh)")
    parser.add_argument("--out-dir", type=str, default="outputs/baseline_run/attention_maps")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_path = args.checkpoint or cfg["training"]["checkpoint_path"]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại '{ckpt_path}'. Hãy huấn luyện Baseline trước.")

    vocab = Vocabulary(freq_threshold=cfg["data"]["freq_threshold"])
    vocab.load(cfg["data"]["vocab_path"])

    split_key_map = {
        "test": "test_annotations_path",
        "val": "val_annotations_path",
        "train": "annotations_path",
    }
    ann_path = cfg["data"].get(split_key_map[args.split]) or cfg["data"]["annotations_path"]
    annotations = load_annotations_safe(ann_path)
    if not annotations:
        annotations = load_annotations_safe(cfg["data"]["annotations_path"])

    image_dir = cfg["data"]["image_dir"]
    annotations, _ = filter_existing_images(annotations, image_dir)
    if not annotations:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong '{image_dir}'.")

    refs_by_image: dict[str, list[str]] = {}
    for row in annotations:
        refs_by_image.setdefault(row["image"], []).append(row["caption"])
    sample_images = list(refs_by_image.keys())[: args.num_samples]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CNNEncoder(
        embed_dim=cfg["model"]["embed_dim"],
        fine_tune=cfg["model"]["fine_tune_encoder"],
    ).to(device)
    decoder = LSTMDecoder(
        embed_dim=cfg["model"]["embed_dim"],
        decoder_dim=cfg["model"]["decoder_dim"],
        vocab_size=len(vocab),
        attention_dim=cfg["model"]["attention_dim"],
    ).to(device)

    load_checkpoint(ckpt_path, encoder, decoder, device=device)
    encoder.eval()
    decoder.eval()

    dataset = ImageCaptionDataset(
        image_dir=image_dir,
        annotations=[{"image": img_name, "caption": refs_by_image[img_name][0]} for img_name in sample_images],
        vocab=vocab,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    sos_idx = vocab.stoi["<sos>"]
    eos_idx = vocab.stoi["<eos>"]

    for idx, img_name in enumerate(sample_images, 1):
        image_tensor, _ = dataset[idx - 1]
        with torch.no_grad():
            encoder_out = encoder(image_tensor.unsqueeze(0).to(device))
            token_ids, alphas = decoder.generate(encoder_out, sos_idx=sos_idx, eos_idx=eos_idx, max_len=25)

        words = [vocab.itos.get(tid, "<unk>") for tid in token_ids]
        stem = os.path.splitext(img_name)[0]
        save_path = os.path.join(args.out_dir, f"attn_{idx:02d}_{stem}.png")
        img_full_path = os.path.join(image_dir, img_name)

        visualize_attention(img_full_path, words, alphas, save_path=save_path)
        pred_sentence = " ".join(w.replace("_", " ") for w in words)
        print(f"[{idx}/{len(sample_images)}] {img_name} -> {save_path}")
        print(f"    Dự đoán   : {pred_sentence}")
        print(f"    Tham chiếu: {refs_by_image[img_name][0]}")


if __name__ == "__main__":
    main()
