"""
Kịch bản kiểm thử tự động Tuần 2 cho Thành viên 2 (Mô hình Baseline: CNNEncoder + BahdanauAttention + LSTMDecoder).

Chạy kiểm thử:
    python -m tests.test_baseline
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
from models.baseline_lstm import BahdanauAttention, LSTMDecoder


def test_bahdanau_attention(device: torch.device) -> None:
    batch_size = 4
    encoder_dim = 512
    decoder_dim = 512
    attention_dim = 256

    attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim).to(device)
    encoder_out = torch.randn(batch_size, 49, encoder_dim, device=device)
    decoder_hidden = torch.randn(batch_size, decoder_dim, device=device)

    context, alpha = attention(encoder_out, decoder_hidden)
    assert context.shape == (batch_size, encoder_dim), f"Sai shape context: {context.shape}"
    assert alpha.shape == (batch_size, 49), f"Sai shape alpha: {alpha.shape}"
    assert torch.allclose(alpha.sum(dim=1), torch.ones(batch_size, device=device), atol=1e-5), (
        "Tổng trọng số chú ý alpha trên 49 vùng ảnh phải bằng 1.0"
    )
    print("[PASS] 1/4: BahdanauAttention (Additive Attention & Softmax 49 vùng ảnh)")


def test_lstm_init_and_step(device: torch.device) -> None:
    batch_size = 4
    embed_dim = 512
    decoder_dim = 512
    vocab_size = 500
    attention_dim = 256

    decoder = LSTMDecoder(embed_dim, decoder_dim, vocab_size, attention_dim).to(device)
    encoder_out = torch.randn(batch_size, 49, embed_dim, device=device)
    h0, c0 = decoder.init_hidden_state(encoder_out)

    assert h0.shape == (batch_size, decoder_dim), f"Sai shape h0: {h0.shape}"
    assert c0.shape == (batch_size, decoder_dim), f"Sai shape c0: {c0.shape}"
    assert (h0.abs() <= 1.0).all() and (c0.abs() <= 1.0).all(), "h0, c0 phải qua hàm kích hoạt tanh [-1, 1]"
    print("[PASS] 2/4: LSTMDecoder.init_hidden_state (h0, c0 từ mean feature)")


def test_end_to_end_forward_and_loss(device: torch.device) -> None:
    batch_size = 4
    seq_len = 15
    vocab_size = 1000
    embed_dim = 512
    decoder_dim = 512
    attention_dim = 256
    pad_idx = 0

    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = LSTMDecoder(embed_dim, decoder_dim, vocab_size, attention_dim).to(device)

    images = torch.randn(batch_size, 3, 224, 224, device=device)
    captions = torch.randint(1, vocab_size, (batch_size, seq_len), device=device)
    captions[:, 0] = 1
    captions[-1, 10:] = pad_idx

    features = encoder(images)
    assert features.shape == (batch_size, 49, embed_dim)

    logits = decoder(features, captions)
    assert logits.shape == (batch_size, seq_len - 1, vocab_size)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    targets = captions[:, 1:]
    loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
    loss.backward()

    assert not torch.isnan(loss) and loss.item() > 0
    print(f"[PASS] 3/4: Luồng CNNEncoder -> LSTMDecoder & CrossEntropyLoss = {loss.item():.4f}")


def test_integration_with_dataloader(device: torch.device) -> None:
    """Kiểm tra tích hợp chéo (Integration Test) với DataLoader của TV1."""
    sample_annotations = [
        {"image": "img1.jpg", "caption": "Một chú chó đang chạy trên bãi cỏ xanh."},
        {"image": "img2.jpg", "caption": "Người đàn ông đang đi xe máy trên đường phố."},
        {"image": "img3.jpg", "caption": "Nhóm sinh viên đang ngồi học bài trong thư viện."},
        {"image": "img4.jpg", "caption": "Chiếc thuyền nhỏ trôi trên mặt biển lúc hoàng hôn."},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        for item in sample_annotations:
            img = Image.new("RGB", (300, 250), color=(120, 150, 200))
            img.save(os.path.join(tmp_dir, item["image"]))

        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary([item["caption"] for item in sample_annotations])
        pad_idx = vocab.stoi["<pad>"]

        dataset = ImageCaptionDataset(tmp_dir, sample_annotations, vocab)
        loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=CollateFn(pad_idx=pad_idx))

        batch_images, batch_captions = next(iter(loader))
        batch_images = batch_images.to(device)
        batch_captions = batch_captions.to(device)

        encoder = CNNEncoder(embed_dim=512, fine_tune=False).to(device)
        decoder = LSTMDecoder(512, 512, len(vocab), 256).to(device)
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

        features = encoder(batch_images)
        logits = decoder(features, batch_captions)
        loss = criterion(logits.reshape(-1, len(vocab)), batch_captions[:, 1:].reshape(-1))

        assert batch_images.shape == (4, 3, 224, 224)
        assert logits.shape == (4, batch_captions.size(1) - 1, len(vocab))
        assert not torch.isnan(loss)
        print(
            f"[PASS] 4/4: Integration Test với DataLoader TV1 "
            f"(Images: {tuple(batch_images.shape)}, Captions: {tuple(batch_captions.shape)}, Loss: {loss.item():.4f})"
        )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chạy bộ kiểm thử Baseline LSTM-Attention (Tuần 2) trên {device} ===")
    test_bahdanau_attention(device)
    test_lstm_init_and_step(device)
    test_end_to_end_forward_and_loss(device)
    test_integration_with_dataloader(device)
    print("=== TẤT CẢ KIỂM THỬ TUẦN 2 CỦA THÀNH VIÊN 2 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
