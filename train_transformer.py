import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.vocab import Vocabulary
from datasets.dataset import ImageCaptionDataset, CollateFn
from models.encoder import CNNEncoder
from models.transformer_dec import TransformerDecoderModel

# ----------------- Cấu hình Siêu tham số -----------------
CONFIG = {
    "image_dir": "data/images",
    "vocab_path": "vocab.pkl",
    "embed_dim": 512,
    "nhead": 8,
    "num_layers": 4,
    "dim_feedforward": 2048,
    "batch_size": 32,
    "num_epochs": 20,
    "lr": 1e-4,
    "fine_tune_encoder": False,
    "checkpoint_dir": "outputs/checkpoints",
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

def get_trainable_params(encoder: CNNEncoder, decoder: TransformerDecoderModel):
    """Lấy toàn bộ tham số cần cập nhật của encoder (tối thiểu gồm encoder.linear) và decoder."""
    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    decoder_params = [p for p in decoder.parameters() if p.requires_grad]
    return encoder_params + decoder_params


def train_epoch(encoder, decoder, dataloader, criterion, optimizer, device, pad_idx):
    encoder.train()
    decoder.train()
    total_loss = 0.0
    trainable_params = get_trainable_params(encoder, decoder)

    progress_bar = tqdm(dataloader, desc="Training")
    for images, captions in progress_bar:
        images = images.to(device)
        captions = captions.to(device)

        # Teacher Forcing:
        # tgt_input: bỏ token <eos> cuối: [<sos>, w1, w2, ...]
        # targets: bỏ token <sos> đầu: [w1, w2, ..., <eos>]
        tgt_input = captions[:, :-1]
        targets = captions[:, 1:]

        optimizer.zero_grad()

        # Trích xuất đặc trưng ảnh và giải mã Transformer
        features = encoder(images)
        logits = decoder(memory=features, tgt=tgt_input, pad_idx=pad_idx)

        # Reshape để tính hàm mất mát Cross-Entropy
        # logits: (B * seq_len, vocab_size), targets: (B * seq_len)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / len(dataloader)

def main():
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    device = torch.device(CONFIG["device"])

    # 1. Tải Vocabulary
    vocab = Vocabulary()
    vocab.load(CONFIG["vocab_path"])
    vocab_size = len(vocab)
    pad_idx = vocab.stoi["<pad>"]

    # 2. Chuẩn bị DataLoader (Giả định mock annotations mẫu để chạy kiểm thử)
    # Thay dummy_annotations bằng dữ liệu parse từ UIT-ViIC/KTVIC
    dummy_annotations = [{"image": "sample.jpg", "caption": "một người đang đi bộ"}]
    dataset = ImageCaptionDataset(
        image_dir=CONFIG["image_dir"],
        annotations=dummy_annotations,
        vocab=vocab
    )
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        collate_fn=CollateFn(pad_idx=pad_idx),
        num_workers=0 if os.name == "nt" else 2
    )

    # 3. Khởi tạo Mô hình
    encoder = CNNEncoder(embed_dim=CONFIG["embed_dim"], fine_tune=CONFIG["fine_tune_encoder"]).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=CONFIG["embed_dim"],
        nhead=CONFIG["nhead"],
        num_layers=CONFIG["num_layers"],
        dim_feedforward=CONFIG["dim_feedforward"]
    ).to(device)

    # 4. Optimizer & Loss
    params = get_trainable_params(encoder, decoder)
    optimizer = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    # 5. Vòng lặp huấn luyện
    best_loss = float("inf")
    for epoch in range(CONFIG["num_epochs"]):
        print(f"\nEpoch [{epoch + 1}/{CONFIG['num_epochs']}]")
        epoch_loss = train_epoch(encoder, decoder, dataloader, criterion, optimizer, device, pad_idx)
        print(f"Epoch {epoch + 1} - Average Loss: {epoch_loss:.4f}")

        # Lưu checkpoint tối ưu
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint_path = os.path.join(CONFIG["checkpoint_dir"], "transformer_best.pt")
            torch.save({
                "epoch": epoch + 1,
                "encoder_state_dict": encoder.state_dict(),
                "decoder_state_dict": decoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_loss,
            }, checkpoint_path)
            print(f"Checkpoint đã được lưu tại: {checkpoint_path}")

if __name__ == "__main__":
    main()