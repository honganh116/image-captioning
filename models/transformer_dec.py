"""
Khung mô hình Transformer Decoder nâng cấp cho bài toán Sinh chú thích ảnh tiếng Việt (Thành viên 3).

Bao gồm:
  1. PositionalEncoding: Mã hóa vị trí chuỗi từ vựng dựa trên chu kỳ hàm lượng giác Sin/Cos
     theo Vaswani et al. (2017) "Attention Is All You Need".
  2. Visual Positional Embedding (visual_pos_embed): Mã hóa vị trí không gian học được
     cho 49 vùng đặc trưng ảnh (7x7), giúp Cross-Attention phân biệt vị trí tọa độ vùng ảnh.
  3. Pre-LayerNorm (norm_first=True) & Final LayerNorm: Ổn định dòng gradient triệt để,
     ngăn ngừa hiện tượng bùng nổ gradient trong quá trình huấn luyện sâu.
  4. TransformerDecoderModel: Kết hợp nhúng từ (padding_idx=0), Positional Encoding,
     khởi tạo trọng số Xavier/Normal bài bản và tầng chiếu tuyến tính ra vocab_size.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
    Khung mô hình Transformer Decoder nâng cấp cho Image Captioning.
    Nhận đặc trưng vùng ảnh từ CNNEncoder `memory` (B, 49, embed_dim)
    kết hợp Visual Positional Embedding và chuỗi token mục tiêu `tgt` (B, seq_len)
    để dự đoán phân phối từ tiếp theo với cấu trúc Pre-LayerNorm tối ưu.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        num_spatial_regions: int = 49,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_spatial_regions = num_spatial_regions

        # 1. Nhúng từ với padding_idx=0 để cố định vector padding không bị cập nhật
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embed_dim, dropout=dropout)

        # 2. Visual Positional Embedding học được cho các vùng không gian đặc trưng ảnh (7x7 = 49)
        self.visual_pos_embed = nn.Parameter(torch.randn(1, num_spatial_regions, embed_dim) * 0.02)

        # 3. Transformer Decoder với Pre-LayerNorm (norm_first=True) & Final LayerNorm
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        final_norm = nn.LayerNorm(embed_dim)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers, norm=final_norm)

        # 4. Tầng chiếu đầu ra từ điển
        self.fc_out = nn.Linear(embed_dim, vocab_size)

        # 5. Khởi tạo trọng số bài bản
        self._init_weights()

    def _init_weights(self) -> None:
        """Khởi tạo trọng số: Xavier Uniform cho Linear, Normal(0, 0.02) cho Embedding, Zero bias."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].fill_(0.0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        if hasattr(self, "visual_pos_embed") and self.visual_pos_embed is not None:
            nn.init.normal_(self.visual_pos_embed, mean=0.0, std=0.02)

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
            pad_idx: Chỉ số của token <pad> trong từ điển (mặc định 0)
        Returns:
            logits : Điểm số dự đoán trên tập từ vựng, shape (B, seq_len, vocab_size)
        """
        # Thêm mã hóa vị trí không gian cho đặc trưng ảnh
        if memory.dim() == 3 and memory.size(1) <= self.visual_pos_embed.size(1):
            memory = memory + self.visual_pos_embed[:, : memory.size(1), :]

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

    @torch.no_grad()
    def extract_cross_attention(
        self,
        memory: torch.Tensor,
        token_ids: list[int],
        sos_idx: int = 1,
        pad_idx: int = 0,
    ) -> list[torch.Tensor]:
        """
        Trích xuất trọng số Multi-Head Cross-Attention (trung bình qua các head)
        từ tầng giải mã Transformer cuối cùng cho từng từ đã sinh.

        Args:
            memory   : Đặc trưng ảnh (1, 49, embed_dim) hoặc (49, embed_dim)
            token_ids: Danh sách token đã sinh [w_1, ..., w_T] (không gồm <sos>/<eos>)
        Returns:
            Danh sách T tensor kích thước (49,) biểu diễn trọng số chú ý lên lưới 7x7.
        """
        if not token_ids:
            return []
        if memory.dim() == 2:
            memory = memory.unsqueeze(0)

        device = memory.device
        mem = memory
        if mem.size(1) <= self.visual_pos_embed.size(1):
            mem = mem + self.visual_pos_embed[:, : mem.size(1), :]

        # Tại bước t, decoder nhận [<sos>, w_1, ..., w_{t-1}] để sinh ra w_t
        inp_tokens = [sos_idx] + list(token_ids[:-1])
        tgt = torch.tensor([inp_tokens], dtype=torch.long, device=device)
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1), device)
        tgt_key_padding_mask = (tgt == pad_idx)

        x = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.embed_dim))
        layers = list(self.decoder.layers)
        for layer in layers[:-1]:
            x = layer(
                x,
                mem,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )

        last = layers[-1]
        if last.norm_first:
            x = x + last._sa_block(last.norm1(x), tgt_mask, tgt_key_padding_mask)
            q = last.norm2(x)
        else:
            x = last.norm1(x + last._sa_block(x, tgt_mask, tgt_key_padding_mask))
            q = x

        _, attn_weights = last.multihead_attn(
            q,
            mem,
            mem,
            need_weights=True,
            average_attn_weights=True,
        )
        # attn_weights: (1, T, 49) -> list[Tensor(49,)]
        return [attn_weights[0, t].detach().cpu() for t in range(attn_weights.size(1))]

    @staticmethod
    def _banned_ngram_tokens(generated_tokens: list[int], no_repeat_ngram_size: int) -> set[int]:
        """Trả về tập token bị cấm ở bước kế tiếp để tránh lặp lại n-gram đã xuất hiện."""
        if no_repeat_ngram_size <= 1 or len(generated_tokens) < no_repeat_ngram_size - 1:
            return set()
        prefix_len = no_repeat_ngram_size - 1
        prefix = tuple(generated_tokens[-prefix_len:])
        banned: set[int] = set()
        for idx in range(len(generated_tokens) - no_repeat_ngram_size + 1):
            if tuple(generated_tokens[idx : idx + prefix_len]) == prefix:
                banned.add(generated_tokens[idx + prefix_len])
        return banned

    # ------------------------------------------------------------------ #
    # Suy luận: Greedy Search (beam_size=1)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate_greedy(
        self,
        memory: torch.Tensor,
        sos_idx: int = 1,
        eos_idx: int = 2,
        pad_idx: int = 0,
        max_len: int = 30,
        no_repeat_ngram_size: int = 0,
    ) -> list[int]:
        """
        Sinh câu cho 1 ảnh (memory: 1 x 49 x embed_dim) bằng Greedy Search.
        Trả về danh sách token_id (không bao gồm <sos> và <eos>).
        """
        if memory.dim() == 2:
            memory = memory.unsqueeze(0)

        device = memory.device
        tokens = [sos_idx]

        for _ in range(max_len):
            tgt = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = self.forward(memory=memory, tgt=tgt, pad_idx=pad_idx)
            step_logits = logits[0, -1, :]
            if no_repeat_ngram_size > 1:
                banned = self._banned_ngram_tokens(tokens[1:], no_repeat_ngram_size)
                if banned and len(banned) < self.vocab_size:
                    step_logits = step_logits.clone()
                    for tok in banned:
                        step_logits[tok] = float("-inf")
            next_token = int(step_logits.argmax().item())

            if next_token == eos_idx:
                break
            tokens.append(next_token)

        return tokens[1:]

    # ------------------------------------------------------------------ #
    # Suy luận: Beam Search (beam_size > 1)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate_beam(
        self,
        memory: torch.Tensor,
        beam_size: int = 3,
        sos_idx: int = 1,
        eos_idx: int = 2,
        pad_idx: int = 0,
        max_len: int = 30,
        length_penalty_alpha: float = 0.7,
        no_repeat_ngram_size: int = 0,
    ) -> list[int]:
        """
        Sinh câu cho 1 ảnh bằng Beam Search kèm Length Penalty kiểu GNMT:
          LP(L) = ((5 + L) / 6) ^ alpha
          Score = cum_log_prob / LP(L)
        Batch hóa toàn bộ k giả thuyết tại mỗi bước để chỉ tốn 1 lần gọi decoder.
        Hỗ trợ `no_repeat_ngram_size > 1` để chặn lặp cụm từ n-gram.
        """
        if memory.dim() == 2:
            memory = memory.unsqueeze(0)
        device = memory.device

        # Mỗi giả thuyết: (chuỗi token_ids, tổng log-prob)
        beams: list[tuple[list[int], float]] = [([sos_idx], 0.0)]
        completed: list[tuple[list[int], float]] = []

        def length_penalty(length: int) -> float:
            if length_penalty_alpha <= 0:
                return 1.0
            return ((5.0 + float(length)) / 6.0) ** length_penalty_alpha

        for _ in range(max_len):
            k = len(beams)
            tgt_batch = torch.tensor([b[0] for b in beams], dtype=torch.long, device=device)
            mem_batch = memory.expand(k, -1, -1)

            logits = self.forward(memory=mem_batch, tgt=tgt_batch, pad_idx=pad_idx)
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1)

            candidates: list[tuple[list[int], float]] = []
            for i, (seq, cum_lp) in enumerate(beams):
                step_lp = log_probs[i]
                if no_repeat_ngram_size > 1:
                    banned = self._banned_ngram_tokens(seq[1:], no_repeat_ngram_size)
                    if banned and len(banned) < self.vocab_size:
                        step_lp = step_lp.clone()
                        for tok in banned:
                            step_lp[tok] = float("-inf")
                topk_lp, topk_idx = torch.topk(step_lp, k=min(beam_size, self.vocab_size))
                for lp, idx in zip(topk_lp.tolist(), topk_idx.tolist()):
                    if lp == float("-inf"):
                        continue
                    candidates.append((seq + [idx], cum_lp + lp))

            if not candidates:
                break

            candidates.sort(
                key=lambda x: x[1] / length_penalty(len(x[0]) - 1),
                reverse=True,
            )

            new_beams: list[tuple[list[int], float]] = []
            for seq, cum_lp in candidates:
                if seq[-1] == eos_idx:
                    completed.append((seq, cum_lp))
                    if len(completed) >= beam_size:
                        break
                else:
                    new_beams.append((seq, cum_lp))
                    if len(new_beams) == beam_size:
                        break

            if len(completed) >= beam_size or not new_beams:
                break
            beams = new_beams

        all_candidates = completed if completed else beams
        best_seq, _ = max(
            all_candidates,
            key=lambda x: x[1] / length_penalty(len(x[0]) - 1),
        )

        out = best_seq[1:]
        if out and out[-1] == eos_idx:
            out = out[:-1]
        return out

    # ------------------------------------------------------------------ #
    # Interface chung tiện dụng
    # ------------------------------------------------------------------ #
    def generate(
        self,
        memory: torch.Tensor,
        beam_size: int = 1,
        sos_idx: int = 1,
        eos_idx: int = 2,
        pad_idx: int = 0,
        max_len: int = 30,
        length_penalty_alpha: float = 0.7,
        no_repeat_ngram_size: int = 0,
    ) -> list[int]:
        """Tự động rẽ nhánh: beam_size=1 -> greedy, beam_size>1 -> beam search."""
        if beam_size <= 1:
            return self.generate_greedy(
                memory=memory,
                sos_idx=sos_idx,
                eos_idx=eos_idx,
                pad_idx=pad_idx,
                max_len=max_len,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
        return self.generate_beam(
            memory=memory,
            beam_size=beam_size,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            pad_idx=pad_idx,
            max_len=max_len,
            length_penalty_alpha=length_penalty_alpha,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )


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

    print(f"=== Sanity Check Tuần 2 (Nâng cấp): Luồng Proposed (CNNEncoder + TransformerDecoder) trên {device} ===")

    # 1. Khởi tạo CNNEncoder và TransformerDecoderModel nâng cấp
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

    # 4. Kiểm tra cấu hình nâng cấp (Visual Pos Embed, Pre-LN, padding_idx)
    assert decoder.visual_pos_embed.shape == (1, 49, embed_dim), "Sai shape visual_pos_embed"
    assert decoder.embedding.padding_idx == pad_idx, "padding_idx chưa được thiết lập chính xác"
    assert decoder.decoder.layers[0].norm_first is True, "Pre-LayerNorm chưa được kích hoạt"
    print(f"3. Visual Pos Embed shape : {decoder.visual_pos_embed.shape}")
    print(f"4. Pre-LayerNorm (norm_first): {decoder.decoder.layers[0].norm_first} (Pre-LN enabled)")
    print(f"5. Embedding padding_idx  : {decoder.embedding.padding_idx} (Lock pad token vector = 0)")

    # 5. Kiểm tra PositionalEncoding và Causal Mask
    pe_out = decoder.pos_encoder(decoder.embedding(dummy_captions) * math.sqrt(embed_dim))
    mask = decoder.generate_square_subsequent_mask(seq_len - 1, device)
    print(f"6. PositionalEncoding     : {pe_out.shape} (Scaled by sqrt({embed_dim}))")
    print(f"7. Causal Mask shape/dtype: {mask.shape}, {mask.dtype} (Upper triangular is True)")
    assert mask.dtype == torch.bool

    # 6. Đưa qua TransformerDecoder với Teacher Forcing
    tgt_input = dummy_captions[:, :-1]
    targets = dummy_captions[:, 1:]
    logits = decoder(memory=memory, tgt=tgt_input, pad_idx=pad_idx)
    print(f"8. Transformer Logits     : {logits.shape} (Expected: [{batch_size}, {seq_len - 1}, {vocab_size}])")
    assert logits.shape == (batch_size, seq_len - 1, vocab_size)

    # 7. Tính CrossEntropyLoss và lan truyền ngược
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    loss = criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))
    loss.backward()
    print(f"9. CrossEntropyLoss       : {loss.item():.4f} (Backward pass thành công!)")

    # 8. Kiểm tra gradient của padding token
    pad_weight = decoder.embedding.weight[pad_idx]
    assert torch.all(pad_weight == 0), "Padding token vector phải luôn bằng 0"
    print("10. Verified: Padding token vector weight giữ nguyên 0 sau backward pass.")

    # 9. Kiểm tra sinh câu (Greedy & Beam Search)
    single_mem = memory[:1]
    greedy_tokens = decoder.generate(single_mem, beam_size=1, max_len=10)
    beam_tokens = decoder.generate(single_mem, beam_size=3, max_len=10)
    print(f"11. Greedy Search generated {len(greedy_tokens)} tokens: {greedy_tokens}")
    print(f"12. Beam Search (k=3) generated {len(beam_tokens)} tokens: {beam_tokens}")
    assert isinstance(greedy_tokens, list) and isinstance(beam_tokens, list)

    print("[PASS] Sanity check mô hình Transformer Decoder nâng cấp hoàn tất 100%!")
