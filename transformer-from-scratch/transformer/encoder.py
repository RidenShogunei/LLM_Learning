"""编码器模块（学习用骨架）

目标：实现 EncoderLayer（自注意力+FFN）与 Encoder（Embedding+PosEnc+堆叠）。

提示：
- src_mask 形状通常是 (b,1,1,s)
- forward 中依次通过各层
"""

from typing import Optional
import torch
from torch import nn
from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward
from .position_encoding import SinusoidalPositionalEncoding
import math

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        # TODO: 初始化自注意力与前馈
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = PositionwiseFeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None):
        # TODO: 自注意力 -> 前馈
        print(f"[编码器层] 输入形状: {x.shape}")
        print(f"[编码器层] 输入内容前3个token: {x[0, :3, :3].detach().numpy()}")
        x, attn = self.self_attn(x, x, src_mask)
        print(f"[编码器层] 自注意力后形状: {x.shape}")
        print(f"[编码器层] 自注意力后内容前3个token: {x[0, :3, :3].detach().numpy()}")
        x = self.ff(x)
        print(f"[编码器层] 前馈后形状: {x.shape}")
        print(f"[编码器层] 前馈后内容前3个token: {x[0, :3, :3].detach().numpy()}")
        return x


class Encoder(nn.Module):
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
        # TODO: Embedding、位置编码、N 层 EncoderLayer、dropout
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)


    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None):
        # TODO: 嵌入缩放 -> 加位置编码 -> dropout -> 逐层前向
        print(f"[编码器] 输入形状: {src.shape}")
        print(f"[编码器] 输入内容: {src[0].tolist()}")
        x = self.embedding(src) * math.sqrt(self.embedding.embedding_dim)
        print(f"[编码器] 嵌入后形状: {x.shape}")
        print(f"[编码器] 嵌入后内容前3个token: {x[0, :3, :3].detach().numpy()}")
        x = self.pos_encoding(x)
        print(f"[编码器] 位置编码后形状: {x.shape}")
        print(f"[编码器] 位置编码后内容前3个token: {x[0, :3, :3].detach().numpy()}")
        x = self.dropout(x)
        for i, layer in enumerate(self.layers):
            print(f"[编码器] 第{i+1}层前形状: {x.shape}")
            x = layer(x, src_mask)
            print(f"[编码器] 第{i+1}层后形状: {x.shape}")
        print(f"[编码器] 最终输出形状: {x.shape}")
        print(f"[编码器] 最终输出内容前3个token: {x[0, :3, :3].detach().numpy()}")
        return x



