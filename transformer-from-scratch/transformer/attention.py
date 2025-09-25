"""注意力模块（学习用骨架）

目标：
- 实现 ScaledDotProductAttention(q,k,v,mask)
- 实现 MultiHeadAttention(d_model, num_heads)

提示：
- scores = q @ k^T / sqrt(d_k)
- mask==0 的位置设为 -inf，再 softmax
- 分头/合头：
  (b, s, d) -> (b, h, s, d_h) 与逆操作
- 残差 + LayerNorm
"""

from typing import Optional, Tuple
import torch
from torch import nn
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        # TODO: 可加入 dropout
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: 计算 scores、应用 mask、softmax 得到 attn，再乘 v 得到 output
        print(f"[缩放点积注意力] 输入形状 - Q:{q.shape}, K:{k.shape}, V:{v.shape}")
        print(f"[缩放点积注意力] Q内容前2个token: {q[0, 0, :2, :3].detach().numpy()}")
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        print(f"[缩放点积注意力] 分数形状: {scores.shape}")
        print(f"[缩放点积注意力] 分数内容前2x2: {scores[0, 0, :2, :2].detach().numpy()}")
        if mask is not None:
            print(f"[缩放点积注意力] 应用掩码，掩码形状: {mask.shape}")
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = scores.softmax(dim=-1)
        print(f"[缩放点积注意力] 注意力权重形状: {attn.shape}")
        print(f"[缩放点积注意力] 注意力权重前2x2: {attn[0, 0, :2, :2].detach().numpy()}")
        attn = self.dropout(attn)
        output = attn @ v
        print(f"[缩放点积注意力] 输出形状: {output.shape}")
        print(f"[缩放点积注意力] 输出内容前2个token: {output[0, 0, :2, :3].detach().numpy()}")
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        # TODO: 线性投影 q/k/v、输出投影、LayerNorm、Dropout 等
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = ScaledDotProductAttention(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: (b, s, d) -> (b, h, s, d_h)
        b, s, d = x.size()
        x = x.view(b, s, self.num_heads, self.head_dim)
        x = x.transpose(1, 2)
        return x

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: (b, h, s, d_h) -> (b, s, d)
        b, h, s, d_h = x.size()
        x = x.transpose(1, 2)
        x = x.contiguous().view(b, s, self.d_model)
        return x

    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: 残差连接+LayerNorm；返回 (out, attn)
        residual = x_q
        q = self.q_proj(x_q)
        k = self.k_proj(x_kv)
        v = self.v_proj(x_kv)
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)
        context, attn = self.attn(q, k, v, mask)
        context = self._combine_heads(context)
        out = self.out_proj(context)
        out = self.dropout(out)
        out = self.norm(residual + out)
        return out, attn


