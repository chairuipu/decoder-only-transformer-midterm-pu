# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils import create_causal_mask, positional_encoding


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):
        """
        Q, K, V: (batch_size, seq_len, d_k)
        mask: (seq_len, seq_len) 布尔张量，True 表示要 mask 的位置
        """
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)  # (B, L, L)

        if mask is not None:
            # mask 为 True 的位置填 -1e9（近似 -inf）
            scores = scores.masked_fill(mask, -1e9)

        attn_weights = F.softmax(scores, dim=-1)  # (B, L, L)
        output = torch.matmul(attn_weights, V)  # (B, L, d_k)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性投影层
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        B, L, _ = Q.shape

        # 线性变换
        Q = self.W_q(Q)  # (B, L, d_model)
        K = self.W_k(K)
        V = self.W_v(V)

        # 分头: (B, L, d_model) -> (B, L, num_heads, d_k) -> (B, num_heads, L, d_k)
        Q = Q.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled Dot-Product Attention
        attn_output, _ = ScaledDotProductAttention()(Q, K, V, mask)

        # 合并头: (B, num_heads, L, d_k) -> (B, L, num_heads, d_k) -> (B, L, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, self.d_model)

        # 最终线性投影
        output = self.W_o(attn_output)
        return output


class PositionWiseFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionWiseFFN(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        # Self-Attention + Residual + Norm
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # FFN + Residual + Norm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=512, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = positional_encoding(max_len, d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        x: (batch_size, seq_len)
        """
        B, L = x.shape
        device = x.device

        # Embedding + Positional Encoding
        x = self.embedding(x) * (self.embedding.embedding_dim ** 0.5)  # 缩放
        x = x + self.pos_encoding[:, :L, :].to(device)
        x = self.dropout(x)

        # Causal Mask
        causal_mask = create_causal_mask(L, device=device)

        # Pass through decoder layers
        for layer in self.layers:
            x = layer(x, causal_mask)

        # Output projection to vocab
        logits = self.output_proj(x)  # (B, L, vocab_size)
        return logits

    # 在 src/model.py 的 TransformerLM 类中添加
    def generate(self, prompt_ids, max_new_tokens, temperature=1.0):
        """
        自回归生成文本
        """
        self.eval()
        device = next(self.parameters()).device

        if isinstance(prompt_ids, list):
            prompt_ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0)
        prompt_ids = prompt_ids.to(device)

        generated = prompt_ids.clone()

        for _ in range(max_new_tokens):
            with torch.no_grad():
                logits = self(generated)
                next_token_logits = logits[:, -1, :] / temperature
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated = torch.cat([generated, next_token], dim=1)

        return generated.squeeze(0).tolist()