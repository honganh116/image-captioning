import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch


def plot_loss_curves(
    train_losses: list[float],
    val_losses: list[float],
    save_path: str = "outputs/baseline_loss_curve.png",
) -> None:
    """Vẽ và lưu biểu đồ Train/Val Loss qua các epoch."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    if val_losses:
        plt.plot(epochs, val_losses, marker="s", label="Val Loss")
    plt.title("Training & Validation Loss (Baseline CNN + LSTM Attention)")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def visualize_attention(
    image_path: str,
    words: list[str],
    alphas: list[torch.Tensor],
    save_path: str = "outputs/attention_map.png",
) -> None:
    """Trực quan hóa trọng số Bahdanau Attention (7x7) chồng lên ảnh gốc cho từng từ."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    image = Image.open(image_path).convert("RGB").resize((224, 224))

    num_words = len(words)
    cols = min(5, num_words + 1)
    rows = int(np.ceil((num_words + 1) / cols))

    plt.figure(figsize=(cols * 3, rows * 3))
    plt.subplot(rows, cols, 1)
    plt.imshow(image)
    plt.title("<start>")
    plt.axis("off")

    for i, (word, alpha) in enumerate(zip(words, alphas)):
        plt.subplot(rows, cols, i + 2)
        plt.imshow(image)
        attn_map = alpha.view(7, 7).numpy()
        attn_img = Image.fromarray((attn_map * 255).astype(np.uint8)).resize(
            (224, 224), resample=Image.Resampling.BILINEAR
        )
        plt.imshow(attn_img, cmap="jet", alpha=0.5)
        plt.title(word)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
