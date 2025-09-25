"""解码器模块（学习用骨架）

目标：实现 DecoderLayer（自注意力+交叉注意力+FFN）与 Decoder。

提示：
- 自注意力使用因果 mask（下三角）与 padding mask 的组合。
- 交叉注意力使用来自编码器的 memory 与 src mask。
"""

from typing import Optional
import torch
from torch import nn
from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward
from .position_encoding import SinusoidalPositionalEncoding


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # TODO: 初始化自注意力、交叉注意力与前馈
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ):
        # TODO: 自注意力 -> 交叉注意力 -> 前馈
        print(f"[解码器层] 输入形状: {x.shape}, memory形状: {memory.shape}")
        x, _ = self.self_attn(x, x, tgt_mask)
        print(f"[解码器层] 自注意力后形状: {x.shape}")
        x, _ = self.cross_attn(x, memory, memory_mask)
        print(f"[解码器层] 交叉注意力后形状: {x.shape}")
        x = self.ff(x)
        print(f"[解码器层] 前馈后形状: {x.shape}")
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()
        # TODO: Embedding、位置编码、N 层 DecoderLayer、dropout、输出投影
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ):
        # TODO: 嵌入缩放 -> 加位置编码 -> 逐层前向 -> 线性映射到 vocab
        print(f"[解码器] 输入形状: {tgt.shape}, memory形状: {memory.shape}")
        x = self.embed(tgt) * (self.embed.embedding_dim ** 0.5)
        print(f"[解码器] 嵌入后形状: {x.shape}")
        x = self.pos(x)
        print(f"[解码器] 位置编码后形状: {x.shape}")
        x = self.dropout(x)
        for i, layer in enumerate(self.layers):
            print(f"[解码器] 第{i+1}层前形状: {x.shape}")
            x = layer(x, memory, tgt_mask, memory_mask)
            print(f"[解码器] 第{i+1}层后形状: {x.shape}")
        logits = self.proj(x)
        print(f"[解码器] 最终输出形状: {logits.shape}")
        return logits


