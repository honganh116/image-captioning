"""
Mô hình Cơ sở (Baseline): Bahdanau Attention + LSTM Decoder cho Sinh chú thích ảnh tiếng Việt (Tuần 2 - Thành viên 2).

Dựa trên kiến trúc "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention" (Xu et al., 2015):
  1. BahdanauAttention: Cơ chế chú ý cộng tính (Additive Attention) tính phân phối trọng số alpha (B, 49)
     trên 49 vùng đặc trưng ảnh (7x7) dựa vào trạng thái ẩn trước đó h_{t-1} của LSTM.
  2. LSTMDecoder: Khởi tạo trạng thái ẩn ban đầu (h_0, c_0) từ trung bình cộng 49 vùng đặc trưng ảnh;
     tại mỗi bước thời gian t, ghép nối vector nhúng từ E(y_{t-1}) với vector ngữ cảnh c_t đưa qua LSTMCell.
"""
from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """
    Cơ chế chú ý cộng tính Bahdanau (Additive Attention):
      e_{t,i} = v_a^T * tanh(W_enc * V_i + W_dec * h_{t-1})
      alpha_t = softmax(e_t)                 -> shape: (B, 49)
      c_t     = sum_{i=1}^{49} alpha_{t,i} * V_i -> shape: (B, encoder_dim)
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(
        self, encoder_out: torch.Tensor, decoder_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            encoder_out   : Đặc trưng 49 vùng ảnh từ CNNEncoder, shape (B, 49, encoder_dim)
            decoder_hidden: Trạng thái ẩn h_{t-1} của LSTM, shape (B, decoder_dim)
        Returns:
            context       : Vector ngữ cảnh c_t có trọng số, shape (B, encoder_dim)
            alpha         : Trọng số chú ý trên 49 vùng ảnh (tổng bằng 1), shape (B, 49)
        """
        att1 = self.encoder_att(encoder_out)                    # (B, 49, attention_dim)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)    # (B, 1, attention_dim)
        att = self.full_att(torch.tanh(att1 + att2)).squeeze(2) # (B, 49)
        alpha = F.softmax(att, dim=1)                           # (B, 49)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1) # (B, encoder_dim)
        return context, alpha


class LSTMDecoder(nn.Module):
    """
    Mạng giải mã LSTM kết hợp Bahdanau Attention:
      - Khởi tạo (h_0, c_0) = tanh(Linear(mean(V)))
      - Mỗi bước thời gian t: ghép [E(y_{t-1}), c_t] -> LSTMCell -> Dropout -> Linear(vocab_size)
    """

    def __init__(
        self,
        embed_dim: int,
        decoder_dim: int,
        vocab_size: int,
        attention_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size
        self.attention_dim = attention_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = BahdanauAttention(embed_dim, decoder_dim, attention_dim)
        self.init_h = nn.Linear(embed_dim, decoder_dim)
        self.init_c = nn.Linear(embed_dim, decoder_dim)
        self.lstm = nn.LSTMCell(embed_dim + embed_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Khởi tạo trạng thái ẩn (h_0, c_0) từ trung bình cộng 49 vùng đặc trưng ảnh."""
        mean_encoder_out = encoder_out.mean(dim=1)              # (B, embed_dim)
        h = torch.tanh(self.init_h(mean_encoder_out))           # (B, decoder_dim)
        c = torch.tanh(self.init_c(mean_encoder_out))           # (B, decoder_dim)
        return h, c

    def forward(self, encoder_out: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        """
        Lan truyền tiến với Teacher Forcing.
        Args:
            encoder_out: Đặc trưng ảnh từ CNNEncoder, shape (B, 49, embed_dim)
            captions   : Chuỗi token câu chú thích [<sos>, w_1, ..., w_n, <eos>, <pad>...], shape (B, max_len)
        Returns:
            predictions: Logits dự đoán từ tiếp theo cho (max_len - 1) bước, shape (B, max_len - 1, vocab_size)
        """
        batch_size = encoder_out.size(0)
        seq_len = captions.size(1) - 1  # Không đưa token cuối (<eos>/<pad>) vào bước dự đoán tiếp theo

        embeddings = self.embedding(captions)                   # (B, max_len, embed_dim)
        h, c = self.init_hidden_state(encoder_out)
        predictions = torch.zeros(batch_size, seq_len, self.vocab_size, device=encoder_out.device)

        for t in range(seq_len):
            context, _ = self.attention(encoder_out, h)
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            preds = self.fc(self.dropout(h))
            predictions[:, t, :] = preds

        return predictions

    @torch.no_grad()
    def generate(
        self,
        encoder_out: torch.Tensor,
        sos_idx: int = 1,
        eos_idx: int = 2,
        max_len: int = 30,
    ) -> tuple[list[int], list[torch.Tensor]]:
        """Sinh câu chú thích ảnh bằng thuật toán Greedy Search kèm trọng số Attention."""
        h, c = self.init_hidden_state(encoder_out)
        word = torch.tensor([sos_idx], dtype=torch.long, device=encoder_out.device)

        generated_tokens: list[int] = []
        alphas: list[torch.Tensor] = []

        for _ in range(max_len):
            emb = self.embedding(word)
            context, alpha = self.attention(encoder_out, h)
            lstm_input = torch.cat([emb, context], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            logits = self.fc(h)
            next_word = logits.argmax(dim=-1)

            token_id = int(next_word.item())
            if token_id == eos_idx:
                break

            generated_tokens.append(token_id)
            alphas.append(alpha.squeeze(0).cpu())
            word = next_word

        return generated_tokens, alphas


if __name__ == "__main__":
    # Hỗ trợ chạy trực tiếp `python models/baseline_lstm.py` hoặc `python -m models.baseline_lstm`
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from models.encoder import CNNEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4
    seq_len = 15
    vocab_size = 1000
    embed_dim = 512
    decoder_dim = 512
    attention_dim = 256
    pad_idx = 0

    print(f"=== Sanity Check Tuần 2: Luồng Baseline (CNNEncoder + LSTMDecoder) trên {device} ===")

    # 1. Khởi tạo CNNEncoder và LSTMDecoder
    encoder = CNNEncoder(embed_dim=embed_dim, fine_tune=False).to(device)
    decoder = LSTMDecoder(
        embed_dim=embed_dim,
        decoder_dim=decoder_dim,
        vocab_size=vocab_size,
        attention_dim=attention_dim,
    ).to(device)

    # 2. Tạo batch ảnh giả lập (4, 3, 224, 224) và captions (4, 15) có kèm padding
    dummy_images = torch.randn(batch_size, 3, 224, 224, device=device)
    dummy_captions = torch.randint(1, vocab_size, (batch_size, seq_len), device=device)
    dummy_captions[:, 0] = 1   # <sos>
    dummy_captions[-1, 10:] = pad_idx  # Giả lập padding <pad> ở câu cuối

    # 3. Đưa ảnh qua CNNEncoder -> đặc trưng (4, 49, 512)
    encoder_out = encoder(dummy_images)
    print(f"1. Input Images shape     : {dummy_images.shape}")
    print(f"2. CNNEncoder Output shape: {encoder_out.shape} (Expected: [{batch_size}, 49, {embed_dim}])")
    assert encoder_out.shape == (batch_size, 49, embed_dim)

    # 4. Kiểm tra BahdanauAttention và khởi tạo trạng thái ẩn (h0, c0)
    h0, c0 = decoder.init_hidden_state(encoder_out)
    context, alpha = decoder.attention(encoder_out, h0)
    print(f"3. Initial (h0, c0) shape : {h0.shape}, {c0.shape}")
    print(f"4. Attention Context/Alpha: {context.shape}, {alpha.shape} (Sum alpha = {alpha.sum(dim=1).tolist()})")
    assert h0.shape == (batch_size, decoder_dim) and c0.shape == (batch_size, decoder_dim)
    assert context.shape == (batch_size, embed_dim) and alpha.shape == (batch_size, 49)
    assert torch.allclose(alpha.sum(dim=1), torch.ones(batch_size, device=device), atol=1e-5)

    # 5. Đưa qua LSTMDecoder dự đoán token tiếp theo
    outputs = decoder(encoder_out, dummy_captions)
    print(f"5. LSTMDecoder Logits     : {outputs.shape} (Expected: [{batch_size}, {seq_len - 1}, {vocab_size}])")
    assert outputs.shape == (batch_size, seq_len - 1, vocab_size)

    # 6. Tính CrossEntropyLoss (Teacher Forcing: dự đoán từ vị trí 1..seq_len-1, bỏ qua <pad>)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    targets = dummy_captions[:, 1:]
    loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))
    loss.backward()
    print(f"6. CrossEntropyLoss       : {loss.item():.4f} (Backward pass thành công!)")

    # 7. Kiểm tra hàm sinh câu Greedy Search
    tokens, attn_weights = decoder.generate(encoder_out[:1], sos_idx=1, eos_idx=2, max_len=10)
    print(f"7. Greedy Search Generate : Sinh được {len(tokens)} tokens, {len(attn_weights)} bản đồ chú ý 7x7")
    print("[PASS] Sanity check luồng Baseline Tuần 2 hoàn tất 100%!")
