import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, encoder_out: torch.Tensor, decoder_hidden: torch.Tensor):
        # encoder_out: (B, 49, encoder_dim)
        # decoder_hidden: (B, decoder_dim)
        att1 = self.encoder_att(encoder_out)                    # (B, 49, attention_dim)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)    # (B, 1, attention_dim)
        att = self.full_att(torch.tanh(att1 + att2)).squeeze(2) # (B, 49)
        alpha = F.softmax(att, dim=1)                           # (B, 49)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1) # (B, encoder_dim)
        return context, alpha

class LSTMDecoder(nn.Module):
    def __init__(self, embed_dim: int, decoder_dim: int, vocab_size: int, attention_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = BahdanauAttention(embed_dim, decoder_dim, attention_dim)
        self.init_h = nn.Linear(embed_dim, decoder_dim)
        self.init_c = nn.Linear(embed_dim, decoder_dim)
        self.lstm = nn.LSTMCell(embed_dim + embed_dim, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)
        self.dropout = nn.Dropout(0.3)

    def init_hidden_state(self, encoder_out: torch.Tensor):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = torch.tanh(self.init_h(mean_encoder_out))
        c = torch.tanh(self.init_c(mean_encoder_out))
        return h, c

    def forward(self, encoder_out: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        batch_size = encoder_out.size(0)
        seq_len = captions.size(1) - 1  # Không dự đoán cho token cuối
        
        embeddings = self.embedding(captions)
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 1000
    decoder = LSTMDecoder(
        embed_dim=512,
        decoder_dim=512,
        vocab_size=vocab_size,
        attention_dim=256,
    ).to(device)

    dummy_encoder_out = torch.randn(4, 49, 512, device=device)
    dummy_captions = torch.randint(0, vocab_size, (4, 15), device=device)
    outputs = decoder(dummy_encoder_out, dummy_captions)
    print(f"Decoder output shape: {outputs.shape}")
    assert outputs.shape == (4, 14, vocab_size)

    tokens, attn_weights = decoder.generate(dummy_encoder_out[:1], sos_idx=1, eos_idx=2, max_len=10)
    print(f"Generated token count: {len(tokens)}")
    print("Sanity check LSTMDecoder passed!")
