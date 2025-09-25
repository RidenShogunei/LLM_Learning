"""位置编码模块（学习用骨架）

目标：实现正弦位置编码 SinusoidalPositionalEncoding。

提示：
- 公式：偶数维用 sin，奇数维用 cos。
- div_term = exp(arange(0, d_model, 2) * -log(10000)/d_model)
- 使用 register_buffer 保存 `pe`，不参与训练。
- forward: 将 `pe[:, :seq_len, :]` 与输入 x 相加。

建议测试：
- 输出形状与输入一致；batch 之间相同位置的编码应一致。
- `y = pe(zeros)` 时，y[0] 与 y[1] 完全相同。
"""

from torch import nn
import torch
import math

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        # TODO: 初始化并注册 self.pe (1, max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # (d_model//2,)
        pe[:, 0::2] = torch.sin(position * div_term)  # 广播: (max_len, 1) * (d_model//2,) -> (max_len, d_model//2)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: 将位置编码加到输入 x 上
        print(f"[位置编码] 输入形状: {x.shape}")
        seq_len = x.size(1)
        print(f"[位置编码] 序列长度: {seq_len}")
        print(f"[位置编码] PE形状: {self.pe.shape}")
        result = x + self.pe[:, :seq_len, :]
        print(f"[位置编码] 输出形状: {result.shape}")
        print(f"[位置编码] 前3个位置编码值:\n{self.pe[0, :3, :3].detach().numpy()}")
        return result


