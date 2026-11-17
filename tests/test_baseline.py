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
from train_baseline import train_one_epoch
from utils.checkpoints import save_checkpoint, load_checkpoint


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
    print("[PASS] 1/6: BahdanauAttention (Additive Attention & Softmax 49 vùng ảnh)")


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
    print("[PASS] 2/6: LSTMDecoder.init_hidden_state (h0, c0 từ mean feature)")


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
    print(f"[PASS] 3/6: Luồng CNNEncoder -> LSTMDecoder & CrossEntropyLoss = {loss.item():.4f}")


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
            f"[PASS] 4/6: Integration Test với DataLoader TV1 "
            f"(Images: {tuple(batch_images.shape)}, Captions: {tuple(batch_captions.shape)}, Loss: {loss.item():.4f})"
        )


def test_encoder_batchnorm_frozen(device: torch.device) -> None:
    """Đảm bảo BatchNorm2d của CNNEncoder giữ nguyên eval() và running stats khi gọi encoder.train()."""
    for fine_tune_flag in (False, True):
        encoder = CNNEncoder(embed_dim=512, fine_tune=fine_tune_flag).to(device)
        encoder.train()

        assert encoder.dropout.training is True, "Dropout của encoder.linear phải hoạt động khi train()"
        bns = [m for m in encoder.resnet.modules() if isinstance(m, nn.BatchNorm2d)]
        assert len(bns) > 0
        means_before = [bn.running_mean.clone() for bn in bns]
        vars_before = [bn.running_var.clone() for bn in bns]

        x = torch.randn(4, 3, 224, 224, device=device) * 4.0 + 2.0
        out = encoder(x)
        assert out.shape == (4, 49, 512)

        for bn, m0, v0 in zip(bns, means_before, vars_before):
            assert bn.training is False, f"BatchNorm2d phải giữ eval() (fine_tune={fine_tune_flag})"
            assert torch.allclose(bn.running_mean, m0), "running_mean không được thay đổi"
            assert torch.allclose(bn.running_var, v0), "running_var không được thay đổi"

        # Kiểm tra layer4 Conv chỉ mở grad khi fine_tune=True
        layer4_convs = [m for m in list(encoder.resnet.children())[7].modules() if isinstance(m, nn.Conv2d)]
        assert all(p.requires_grad is fine_tune_flag for conv in layer4_convs for p in conv.parameters())

    print("[PASS] 5/6: CNNEncoder BatchNorm2d đóng băng (eval + running stats bất biến ở cả fine_tune=False/True)")


def test_small_train_loss_decreases_and_checkpoint(device: torch.device) -> None:
    """Kiểm tra chạy thử tập nhỏ: loss giảm qua các epoch và lưu/nạp checkpoint khớp 100%."""
    torch.manual_seed(42)
    sample_annotations = [
        {"image": "s1.jpg", "caption": "một chú chó đang chạy trên bãi cỏ ."},
        {"image": "s2.jpg", "caption": "người đàn ông đang đi xe máy trên đường ."},
        {"image": "s3.jpg", "caption": "chiếc thuyền nhỏ trôi trên mặt biển ."},
        {"image": "s4.jpg", "caption": "nhóm sinh viên ngồi học trong thư viện ."},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, item in enumerate(sample_annotations):
            Image.new("RGB", (224, 224), color=(i * 50, 120, 180)).save(os.path.join(tmp_dir, item["image"]))

        vocab = Vocabulary(freq_threshold=1)
        vocab.build_vocabulary([item["caption"] for item in sample_annotations])
        pad_idx = vocab.stoi["<pad>"]

        dataset = ImageCaptionDataset(tmp_dir, sample_annotations, vocab)
        loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=CollateFn(pad_idx=pad_idx))

        encoder = CNNEncoder(embed_dim=256, fine_tune=False).to(device)
        decoder = LSTMDecoder(256, 256, len(vocab), 128).to(device)
        optimizer = torch.optim.Adam(
            [
                {"params": decoder.parameters(), "lr": 5e-3},
                {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": 1e-3},
            ]
        )
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

        losses = []
        for _ in range(5):
            loss_val = train_one_epoch(encoder, decoder, loader, criterion, optimizer, device, len(vocab), grad_clip=5.0)
            losses.append(loss_val)

        assert losses[-1] < losses[0], f"Loss không giảm qua 5 epoch: {losses}"

        # Lưu & nạp checkpoint
        ckpt_path = os.path.join(tmp_dir, "baseline_test.pt")
        save_checkpoint(ckpt_path, encoder, decoder, optimizer, epoch=5, val_loss=losses[-1], extra={"vocab_size": len(vocab)})

        new_encoder = CNNEncoder(embed_dim=256, fine_tune=False).to(device)
        new_decoder = LSTMDecoder(256, 256, len(vocab), 128).to(device)
        loaded = load_checkpoint(ckpt_path, new_encoder, new_decoder, device=device)
        assert loaded["epoch"] == 5 and loaded["vocab_size"] == len(vocab)

        # Kiểm tra đầu ra generate khớp giữa model cũ và model nạp lại
        encoder.eval()
        decoder.eval()
        new_encoder.eval()
        new_decoder.eval()
        img_tensor, _ = dataset[0]
        with torch.no_grad():
            toks_a, _ = decoder.generate(encoder(img_tensor.unsqueeze(0).to(device)), max_len=12)
            toks_b, _ = new_decoder.generate(new_encoder(img_tensor.unsqueeze(0).to(device)), max_len=12)
        assert toks_a == toks_b, f"Kết quả sinh câu sau khi nạp checkpoint không khớp: {toks_a} vs {toks_b}"

        print(f"[PASS] 6/6: Chạy thử tập nhỏ loss giảm ({losses[0]:.4f} -> {losses[-1]:.4f}) & Lưu/Nạp checkpoint khớp 100%")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chạy bộ kiểm thử Baseline LSTM-Attention (Tuần 2) trên {device} ===")
    test_bahdanau_attention(device)
    test_lstm_init_and_step(device)
    test_end_to_end_forward_and_loss(device)
    test_integration_with_dataloader(device)
    test_encoder_batchnorm_frozen(device)
    test_small_train_loss_decreases_and_checkpoint(device)
    print("=== TẤT CẢ KIỂM THỬ TUẦN 2 CỦA THÀNH VIÊN 2 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
