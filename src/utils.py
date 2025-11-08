# src/utils.py
import torch
import math


def create_causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """
    创建 causal mask，用于 decoder 的 self-attention。
    返回一个 (seq_len, seq_len) 的布尔张量，True 表示需要 mask（即未来位置）。
    """
    # 创建上三角矩阵（包含对角线为 False，上三角为 True）
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    if device is not None:
        mask = mask.to(device)
    return mask  # shape: (L, L)


def positional_encoding(max_len: int, d_model: int, device=None) -> torch.Tensor:
    """
    生成 sinusoidal positional encoding。
    返回 (max_len, d_model) 的浮点张量。
    """
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
    )  # (d_model // 2,)
    pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维度
    pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维度
    if device is not None:
        pe = pe.to(device)
    return pe.unsqueeze(0)  # shape: (1, max_len, d_model)
