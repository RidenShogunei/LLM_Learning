"""
BERT多头自注意力机制（学习用骨架）

目标：
- 实现多头自注意力机制，支持双向注意力（与Transformer不同）
- 实现缩放点积注意力
- 支持注意力掩码（用于padding和特殊token）

BERT与Transformer的区别：
- BERT使用双向注意力（可以看到前后文）
- 不需要因果掩码（causal mask）
- 主要用于理解任务，不是生成任务
"""

from typing import Optional, Tuple
import torch
from torch import nn
import math


class ScaledDotProductAttention(nn.Module):
    """缩放点积注意力机制
    
    实现公式：Attention(Q,K,V) = softmax(QK^T/√d_k)V
    
    Args:
        dropout: dropout概率
    """
    
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        q: torch.Tensor,  # [batch_size, num_heads, seq_len, head_dim]
        k: torch.Tensor,  # [batch_size, num_heads, seq_len, head_dim]
        v: torch.Tensor,  # [batch_size, num_heads, seq_len, head_dim]
        mask: Optional[torch.Tensor] = None,  # [batch_size, 1, 1, seq_len] 或 [batch_size, 1, seq_len, seq_len]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Returns:
            output: 注意力输出 [batch_size, num_heads, seq_len, head_dim]
            attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        """
        # TODO: 计算注意力分数
        # 1. 计算Q和K的点积
        # 2. 缩放（除以√d_k）
        # 3. 应用掩码（如果有）
        # 4. Softmax归一化
        # 5. 与V相乘得到输出
        
        head_dim = q.size(-1)
        
        # 计算注意力分数: Q @ K^T / √d_k
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        
        # 应用掩码（将需要掩码的位置设为-1e9）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        # Softmax归一化得到注意力权重
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 与V相乘得到最终输出
        output = torch.matmul(attention_weights, v)
        
        return output, attention_weights


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制
    
    BERT中的核心组件，用于捕获序列中token之间的双向关系
    
    Args:
        d_model: 模型维度
        num_heads: 注意力头数
        dropout: dropout概率
    """
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        # TODO: 初始化参数
        # 1. 验证d_model能被num_heads整除
        # 2. 定义每个头的维度
        # 3. 初始化Q、K、V的线性变换层
        # 4. 初始化输出投影层
        # 5. 初始化注意力机制
        
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # 线性变换层：将输入映射到Q、K、V
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        
        # 输出投影层
        self.out_linear = nn.Linear(d_model, d_model)
        
        # 缩放点积注意力
        self.attention = ScaledDotProductAttention(dropout)
        
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """将输入分割成多个注意力头
        
        Args:
            x: 输入张量 [batch_size, seq_len, d_model]
            
        Returns:
            分割后的张量 [batch_size, num_heads, seq_len, head_dim]
        """
        # TODO: 实现头分割
        batch_size, seq_len, d_model = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        # 转置以将头维度移到前面
        x = x.transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
        return x
        
    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """将多个注意力头的输出合并
        
        Args:
            x: 多头输出 [batch_size, num_heads, seq_len, head_dim]
            
        Returns:
            合并后的张量 [batch_size, seq_len, d_model]
        """
        # TODO: 实现头合并
        batch_size, num_heads, seq_len, head_dim = x.size()
        # 转置回原来的维度顺序
        x = x.transpose(1, 2)  # [batch_size, seq_len, num_heads, head_dim]
        # 重塑为原始形状
        x = x.contiguous().view(batch_size, seq_len, self.d_model)
        return x
        
    def forward(
        self,
        x: torch.Tensor,  # [batch_size, seq_len, d_model]
        mask: Optional[torch.Tensor] = None,  # [batch_size, 1, 1, seq_len] 或 [batch_size, 1, seq_len, seq_len]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入序列
            mask: 注意力掩码
            
        Returns:
            output: 多头注意力输出 [batch_size, seq_len, d_model]
            attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        """
        # TODO: 实现多头自注意力
        # 1. 通过线性层生成Q、K、V
        # 2. 分割成多个头
        # 3. 计算注意力
        # 4. 合并多头输出
        # 5. 通过输出投影层
        
        batch_size, seq_len, d_model = x.size()
        
        # 生成Q、K、V
        q = self.q_linear(x)  # [batch_size, seq_len, d_model]
        k = self.k_linear(x)  # [batch_size, seq_len, d_model]
        v = self.v_linear(x)  # [batch_size, seq_len, d_model]
        
        # 分割成多个头
        q = self._split_heads(q)  # [batch_size, num_heads, seq_len, head_dim]
        k = self._split_heads(k)  # [batch_size, num_heads, seq_len, head_dim]
        v = self._split_heads(v)  # [batch_size, num_heads, seq_len, head_dim]
        
        # 计算注意力
        attention_output, attention_weights = self.attention(q, k, v, mask)
        
        # 合并多头输出
        output = self._combine_heads(attention_output)  # [batch_size, seq_len, d_model]
        
        # 通过输出投影层
        output = self.out_linear(output)
        
        return output, attention_weights
