"""前馈网络模块（学习用骨架）

目标：实现 PositionwiseFeedForward(d_model, d_ff) 带残差与 LayerNorm。

提示：两层线性，中间 ReLU，可加 dropout；输出与输入形状一致。
"""

from torch import nn
import torch


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        # TODO: 实现两层前馈、dropout、layernorm
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # TODO: 残差 + LayerNorm
        print(f"[前馈网络] 输入形状: {x.shape}")
        print(f"[前馈网络] 输入内容前3个token: {x[0, :3, :3].detach().numpy()}")
        residual = x
        x = self.linear1(x)
        print(f"[前馈网络] 第一层后形状: {x.shape}")
        print(f"[前馈网络] 第一层后内容前3个token: {x[0, :3, :3].detach().numpy()}")
        x = torch.relu(x)  # 添加 ReLU 激活函数
        x = self.dropout(x)
        x = self.linear2(x)
        print(f"[前馈网络] 第二层后形状: {x.shape}")
        print(f"[前馈网络] 第二层后内容前3个token: {x[0, :3, :3].detach().numpy()}")
        x = self.dropout(x)
        x = self.norm(residual + x)
        print(f"[前馈网络] 输出形状: {x.shape}")
        print(f"[前馈网络] 输出内容前3个token: {x[0, :3, :3].detach().numpy()}")
        return x


