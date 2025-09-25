"""Transformer 模型（学习用骨架）

目标：组合 Encoder 与 Decoder，完成 mask 构造与前向。

包含：
- create_padding_mask(seq, pad_idx)
- generate_subsequent_mask(L)
"""

from typing import Tuple
import torch
from torch import nn
from .encoder import Encoder
from .decoder import Decoder


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 128,
    ):
        super().__init__()
        # TODO: 初始化 encoder 与 decoder
        self.encoder = Encoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
        )
        self.decoder = Decoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
        )

    @staticmethod
    def generate_subsequent_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        # TODO: 下三角 mask -> 形状 (1,1,L,L)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        return mask.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def create_padding_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
        # TODO: (b,s) -> (b,1,1,s)
        return (seq != pad_idx).unsqueeze(1).unsqueeze(1)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, pad_idx: int) -> Tuple[torch.Tensor, dict]:
        # TODO: 组合 mask；encoder(src)，decoder(tgt, memory)
        device = src.device
        print(f"[Transformer] src形状: {src.shape}, tgt形状: {tgt.shape}")
        # 编码器padding mask
        src_mask = self.create_padding_mask(src, pad_idx)
        print(f"[Transformer] src_mask形状: {src_mask.shape}")
        # 解码器mask = padding mask ∧ 因果mask
        tgt_pad_mask = self.create_padding_mask(tgt, pad_idx)  # (b,1,1,L)
        tgt_sub_mask = self.generate_subsequent_mask(tgt.size(1), device)  # (1,1,L,L)
        tgt_mask = tgt_pad_mask & tgt_sub_mask  # 广播到(b,1,L,L)
        print(f"[Transformer] tgt_mask形状: {tgt_mask.shape}")

        # 前向
        memory = self.encoder(src, src_mask)
        logits = self.decoder(tgt, memory, tgt_mask=tgt_mask, memory_mask=src_mask)

        aux = {
            "src_mask": src_mask,
            "tgt_mask": tgt_mask,
        }
        return logits, aux


