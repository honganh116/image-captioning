"""
Kịch bản kiểm thử tự động Tuần 2 cho Thành viên 3 (Mô hình Đề xuất: CNNEncoder + TransformerDecoderModel nâng cấp).

Bao gồm kiểm thử:
  1. PositionalEncoding: Mã hóa vị trí Sin/Cos cho chuỗi token.
  2. Visual Positional Embedding & Pre-LayerNorm: Mã hóa vị trí 49 vùng ảnh và cấu hình Pre-LN.
  3. Causal Mask & Key Padding Mask: Mặt nạ nhân quả tam giác trên và che token <pad>.
  4. End-to-End Forward & Backward: Luồng xử lý qua CNN + Transformer, tính Loss và lan truyền ngược.
  5. Integration with DataLoader: Tích hợp chéo với pipeline dữ liệu của TV1.

Chạy kiểm thử:
    python -m tests.test_transformer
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
from models.transformer_dec import TransformerDecoderModel, PositionalEncoding
from train_transformer import get_trainable_params


def test_positional_encoding(device: torch.device) -> None:
    embed_dim = 512
    max_len = 100
    pe = PositionalEncoding(d_model=embed_dim, max_len=max_len).to(device)

    x = torch.zeros(4, 20, embed_dim, device=device)
    out = pe(x)

    assert out.shape == (4, 20, embed_dim), f"Sai shape PositionalEncoding: {out.shape}"
    # Các vị trí khác nhau trong câu phải có vector mã hóa vị trí khác nhau
    assert not torch.allclose(out[:, 0, :], out[:, 1, :]), "Vị trí 0 và 1 không được trùng vector PE"
    print("[PASS] 1/5: PositionalEncoding (Mã hóa vị trí Sin/Cos)")


def test_visual_pos_embed_and_pre_ln(device: torch.device) -> None:
    vocab_size = 500
    embed_dim = 256
    model = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
    ).to(device)

    # 1. Kiểm tra tham số visual positional embedding
    assert hasattr(model, "visual_pos_embed"), "Thiếu thuộc tính visual_pos_embed"
    assert model.visual_pos_embed.shape == (1, 49, embed_dim), f"Sai shape visual_pos_embed: {model.visual_pos_embed.shape}"

    # 2. Kiểm tra cấu hình Pre-LayerNorm (norm_first=True)
    first_layer = model.decoder.layers[0]
    assert getattr(first_layer, "norm_first", False) is True, "Pre-LayerNorm (norm_first=True) chưa được bật"
    assert model.decoder.norm is not None, "Pre-LN Transformer cần có Final LayerNorm ở đầu ra của Decoder"

    # 3. Kiểm tra cấu hình padding_idx=0 và vector nhúng khởi tạo = 0
    assert model.embedding.padding_idx == 0, "Embedding padding_idx phải bằng 0"
    assert torch.all(model.embedding.weight[0] == 0.0), "Vector nhúng padding_idx=0 phải bằng 0"

    print("[PASS] 2/5: Nâng cấp Visual Positional Embedding & Pre-LayerNorm (norm_first=True, padding_idx=0)")


def test_causal_and_padding_mask(device: torch.device) -> None:
    sz = 6
    mask = TransformerDecoderModel.generate_square_subsequent_mask(sz, device)

    assert mask.shape == (sz, sz), f"Sai shape Causal Mask: {mask.shape}"
    assert mask.dtype == torch.bool, "Mặt nạ Causal Mask phải có kiểu boolean để tối ưu PyTorch SDPA"

    # Tam giác trên (j > i) phải là True (bị che không cho nhìn tương lai)
    # Đường chéo chính và tam giác dưới (j <= i) phải là False
    for i in range(sz):
        for j in range(sz):
            if j > i:
                assert mask[i, j].item() is True, f"Vị trí ({i}, {j}) phải bị che (True)"
            else:
                assert mask[i, j].item() is False, f"Vị trí ({i}, {j}) không được che (False)"

    # Kiểm tra key padding mask
    pad_idx = 0
    tgt = torch.tensor([[1, 25, 30, 2, 0, 0]], dtype=torch.long, device=device)
    key_padding_mask = (tgt == pad_idx)
    assert key_padding_mask.tolist() == [[False, False, False, False, True, True]]
    print("[PASS] 3/5: Causal Subsequent Mask & Key Padding Mask (Chặn nhìn trước và bỏ qua <pad>)")


def test_end_to_end_forward_and_loss(device: torch.device) -> None:
    batch_size = 4
    seq_len = 15
    vocab_size = 1000
    embed_dim = 512
    nhead = 8
    num_layers = 4
    dim_feedforward = 2048
    pad_idx = 0

    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
    ).to(device)

    images = torch.randn(batch_size, 3, 224, 224, device=device)
    captions = torch.randint(1, vocab_size, (batch_size, seq_len), device=device)
    captions[:, 0] = 1   # <sos>
    captions[-1, 10:] = pad_idx  # Giả lập padding ở câu cuối

    # 1. Trích xuất đặc trưng ảnh: (B, 49, 512)
    memory = encoder(images)
    assert memory.shape == (batch_size, 49, embed_dim), f"Sai shape memory: {memory.shape}"

    # 2. Teacher Forcing: đầu vào bỏ token cuối, nhãn bỏ token đầu
    tgt_input = captions[:, :-1]
    targets = captions[:, 1:]

    # 3. Forward qua Transformer Decoder
    logits = decoder(memory=memory, tgt=tgt_input, pad_idx=pad_idx)
    assert logits.shape == (batch_size, seq_len - 1, vocab_size), f"Sai shape logits: {logits.shape}"

    # 4. Tính CrossEntropyLoss và lan truyền ngược
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
    loss.backward()

    assert not torch.isnan(loss) and loss.item() > 0, "Loss phải là số dương hợp lệ"
    assert decoder.visual_pos_embed.grad is not None, "visual_pos_embed phải nhận gradient để học vị trí không gian"
    assert torch.all(decoder.embedding.weight[pad_idx] == 0.0), "Vector padding_idx phải luôn giữ giá trị 0"
    print(f"[PASS] 4/5: Luồng CNNEncoder -> TransformerDecoder & CrossEntropyLoss = {loss.item():.4f}")


def test_integration_with_dataloader(device: torch.device) -> None:
    """Kiểm tra tích hợp chéo (Integration Test) giữa CNN + Transformer với DataLoader của TV1."""
    sample_annotations = [
        {"image": "img1.jpg", "caption": "Một chú chó đang chạy trên bãi cỏ xanh."},
        {"image": "img2.jpg", "caption": "Người đàn ông đang đi xe máy trên đường phố."},
        {"image": "img3.jpg", "caption": "Nhóm sinh viên đang ngồi học bài trong thư viện."},
        {"image": "img4.jpg", "caption": "Chiếc thuyền nhỏ trôi trên mặt biển lúc hoàng hôn."},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        for item in sample_annotations:
            img = Image.new("RGB", (300, 250), color=(100, 180, 120))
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
        decoder = TransformerDecoderModel(
            vocab_size=len(vocab),
            embed_dim=512,
            nhead=8,
            num_layers=4,
            dim_feedforward=2048,
        ).to(device)
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

        # Forward pass 1 batch
        features = encoder(batch_images)
        tgt_input = batch_captions[:, :-1]
        targets = batch_captions[:, 1:]

        logits = decoder(memory=features, tgt=tgt_input, pad_idx=pad_idx)
        loss = criterion(logits.reshape(-1, len(vocab)), targets.reshape(-1))

        assert batch_images.shape == (4, 3, 224, 224)
        assert logits.shape == (4, batch_captions.size(1) - 1, len(vocab))
        assert not torch.isnan(loss)
        print(
            f"[PASS] 5/5: Integration Test với DataLoader TV1 "
            f"(Images: {tuple(batch_images.shape)}, Captions: {tuple(batch_captions.shape)}, Loss: {loss.item():.4f})"
        )


def test_optimizer_updates_encoder_projection_and_bn_frozen(device: torch.device) -> None:
    """Kiểm tra optimizer của train_transformer cập nhật encoder.linear khi fine_tune=False và giữ BatchNorm đóng băng."""
    encoder = CNNEncoder(embed_dim=128, fine_tune=False).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=50,
        embed_dim=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
    ).to(device)

    encoder.train()
    decoder.train()

    for module in encoder.resnet.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert not module.training, "BatchNorm2d của ResNet phải giữ trạng thái eval()"
            for p in module.parameters():
                assert not p.requires_grad, "Tham số BatchNorm2d phải có requires_grad=False"

    trainable = get_trainable_params(encoder, decoder)
    trainable_ids = {id(p) for p in trainable}
    assert id(encoder.linear.weight) in trainable_ids
    assert id(encoder.linear.bias) in trainable_ids
    for p in encoder.resnet.parameters():
        assert id(p) not in trainable_ids, "Không được đưa tham số ResNet đóng băng vào optimizer"

    optimizer = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    weight_before = encoder.linear.weight.detach().clone()
    images = torch.randn(2, 3, 224, 224, device=device)
    captions = torch.randint(1, 50, (2, 8), device=device)

    optimizer.zero_grad()
    features = encoder(images)
    logits = decoder(memory=features, tgt=captions[:, :-1], pad_idx=0)
    loss = criterion(logits.reshape(-1, 50), captions[:, 1:].reshape(-1))
    loss.backward()

    assert encoder.linear.weight.grad is not None
    assert encoder.linear.weight.grad.abs().sum().item() > 0.0
    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
    optimizer.step()

    weight_delta = (encoder.linear.weight.detach() - weight_before).abs().max().item()
    assert weight_delta > 0.0, "encoder.linear.weight phải được cập nhật sau optimizer.step()"
    print(f"[PASS] 6/6: Optimizer cập nhật encoder.linear khi fine_tune=False (delta={weight_delta:.6f}) & BatchNorm frozen")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Chạy bộ kiểm thử Transformer Decoder nâng cấp (Tuần 2) trên {device} ===")
    test_positional_encoding(device)
    test_visual_pos_embed_and_pre_ln(device)
    test_causal_and_padding_mask(device)
    test_end_to_end_forward_and_loss(device)
    test_integration_with_dataloader(device)
    test_optimizer_updates_encoder_projection_and_bn_frozen(device)
    print("=== TẤT CẢ KIỂM THỬ TUẦN 2 CỦA THÀNH VIÊN 3 ĐẠT [PASS] 100% ===")


if __name__ == "__main__":
    main()
