# src/data.py
import torch
from torch.utils.data import Dataset


class ShakespeareDataset(Dataset):
    def __init__(self, data_path: str, block_size: int = 128):
        """
        Args:
            data_path (str): 路径 to tiny_shakespeare.txt
            block_size (int): 输入序列长度（例如 128）
        """
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 构建字符集
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}  # char -> id
        self.itos = {i: ch for i, ch in enumerate(chars)}  # id -> char

        # 编码整个文本
        self.data = [self.stoi[ch] for ch in text]
        self.block_size = block_size

    def __len__(self):
        # 最后 block_size 个字符无法作为输入（因为没有下一个 token）
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # x: 从 idx 开始的 block_size 个字符
        # y: x 的下一个字符（即 x 向右平移一位）
        x = torch.tensor(self.data[idx:idx + self.block_size], dtype=torch.long)
        y = torch.tensor(self.data[idx + 1:idx + 1 + self.block_size], dtype=torch.long)
        return x, y

    def decode(self, ids):
        """将 ID 列表转回字符串（用于生成文本）"""
        return ''.join([self.itos[i] for i in ids])
