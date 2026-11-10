"""
Khung mô hình Transformer Decoder cho bài toán Sinh chú thích ảnh tiếng Việt (Tuần 1 - Thành viên 3).

Bao gồm:
  1. PositionalEncoding: Mã hóa vị trí dựa trên chu kỳ hàm lượng giác Sin/Cos
     theo Vaswani et al. (2017) "Attention Is All You Need".
  2. TransformerDecoderModel: Khung mạng giải mã dựa trên `nn.TransformerDecoder`
     kết hợp nhúng từ (Word Embedding), mã hóa vị trí (Positional Encoding)
     và tầng chiếu tuyến tính ra không gian từ vựng (`vocab_size`).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Mã hóa vị trí Sinusoidal cố định (không cần học tham số):
      PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    Giúp Transformer nhận biết thứ tự tương đối và tuyệt đối của các token trong câu.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Lưu dưới dạng buffer (1, max_len, d_model) để tự động chuyển theo device (CPU/GPU)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor nhúng từ có kích thước (B, seq_len, d_model)
        Returns:
            Tensor đã cộng mã hóa vị trí cùng kích thước (B, seq_len, d_model)
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerDecoderModel(nn.Module):
    """
    Khung mô hình Transformer Decoder cho Image Captioning.
    Nhận đặc trưng vùng ảnh từ CNNEncoder `memory` (B, 49, embed_dim)
    và chuỗi token mục tiêu `tgt` (B, seq_len) để dự đoán phân phối từ tiếp theo.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoder = PositionalEncoding(embed_dim, dropout=dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    @staticmethod
    def generate_square_subsequent_mask(sz: int, device: torch.device) -> torch.Tensor:
        """Tạo mặt nạ tam giác trên (Causal Mask) chặn nhìn trước tương lai."""
        return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)

    def forward(
        self,
        memory: torch.Tensor,
        tgt: torch.Tensor,
        pad_idx: int = 0,
    ) -> torch.Tensor:
        """
        Args:
            memory : Đặc trưng ảnh từ CNNEncoder, shape (B, 49, embed_dim)
            tgt    : Chuỗi chỉ số token đầu vào, shape (B, seq_len)
            pad_idx: Chỉ số của token <pad> trong từ điển
        Returns:
            logits : Điểm số dự đoán trên tập từ vựng, shape (B, seq_len, vocab_size)
        """
        tgt_seq_len = tgt.size(1)
        tgt_mask = self.generate_square_subsequent_mask(tgt_seq_len, tgt.device)
        tgt_key_padding_mask = (tgt == pad_idx)

        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.embed_dim))
        out = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.fc_out(out)


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from models.encoder import CNNEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4
    seq_len = 15
    vocab_size = 1000
    embed_dim = 512
    nhead = 8
    num_layers = 4
    dim_feedforward = 2048
    pad_idx = 0

    print(f"=== Sanity Check Tuần 2: Luồng Proposed (CNNEncoder + TransformerDecoder) trên {device} ===")

    # 1. Khởi tạo CNNEncoder và TransformerDecoderModel
    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = TransformerDecoderModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
    ).to(device)

    # 2. Tạo batch ảnh giả lập (4, 3, 224, 224) và captions (4, 15) có kèm padding
    dummy_images = torch.randn(batch_size, 3, 224, 224, device=device)
    dummy_captions = torch.randint(1, vocab_size, (batch_size, seq_len), device=device)
    dummy_captions[:, 0] = 1   # <sos>
    dummy_captions[-1, 10:] = pad_idx  # Giả lập padding ở câu cuối

    # 3. Đưa ảnh qua CNNEncoder -> đặc trưng (4, 49, 512)
    memory = encoder(dummy_images)
    print(f"1. Input Images shape     : {dummy_images.shape}")
    print(f"2. CNNEncoder Output shape: {memory.shape} (Expected: [{batch_size}, 49, {embed_dim}])")
    assert memory.shape == (batch_size, 49, embed_dim)

    # 4. Kiểm tra PositionalEncoding và Causal Mask
    pe_out = decoder.pos_encoder(decoder.embedding(dummy_captions) * math.sqrt(embed_dim))
    mask = decoder.generate_square_subsequent_mask(seq_len - 1, device)
    print(f"3. PositionalEncoding     : {pe_out.shape} (Scaled by sqrt({embed_dim}))")
    print(f"4. Causal Mask shape/dtype: {mask.shape}, {mask.dtype} (Upper triangular is True)")
    assert mask.dtype == torch.bool

    # 5. Đưa qua TransformerDecoder với Teacher Forcing
    tgt_input = dummy_captions[:, :-1]
    targets = dummy_captions[:, 1:]
    logits = decoder(memory=memory, tgt=tgt_input, pad_idx=pad_idx)
    print(f"5. Transformer Logits     : {logits.shape} (Expected: [{batch_size}, {seq_len - 1}, {vocab_size}])")
    assert logits.shape == (batch_size, seq_len - 1, vocab_size)

    # 6. Tính CrossEntropyLoss và lan truyền ngược
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
    loss.backward()
    print(f"6. CrossEntropyLoss       : {loss.item():.4f} (Backward pass thành công!)")
    print("[PASS] Sanity check luồng Proposed Tuần 2 hoàn tất 100%!")
