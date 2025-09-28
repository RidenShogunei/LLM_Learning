"""
BERT编码器模块（学习用骨架）

目标：
- 实现BERT编码器层（多头自注意力 + 前馈网络 + 残差连接）
- 实现BERT编码器（堆叠多个编码器层）
- 实现前馈网络（FFN）

BERT编码器的特点：
- 使用双向自注意力（可以看到前后文）
- 每个子层都有残差连接和LayerNorm
- 前馈网络使用GELU激活函数
- 支持注意力掩码
"""

from typing import Optional
import torch
from torch import nn
from .attention import MultiHeadSelfAttention


class PositionwiseFeedForward(nn.Module):
    """位置前馈网络（FFN）
    
    BERT中的前馈网络，包含两个线性变换和一个激活函数
    
    Args:
        d_model: 模型维度
        d_ff: 前馈网络隐藏层维度（通常是d_model的4倍）
        dropout: dropout概率
    """
    
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        # TODO: 实现前馈网络
        # 1. 第一个线性层：d_model -> d_ff
        # 2. 激活函数：GELU（BERT使用GELU而不是ReLU）
        # 3. 第二个线性层：d_ff -> d_model
        # 4. Dropout层
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # BERT使用GELU激活函数
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, d_model]
            
        Returns:
            前馈网络输出 [batch_size, seq_len, d_model]
        """
        # TODO: 实现前馈网络前向传播
        # 1. 第一个线性变换
        # 2. 激活函数
        # 3. Dropout
        # 4. 第二个线性变换
        
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        
        return x


class BertEncoderLayer(nn.Module):
    """BERT编码器层
    
    包含两个子层：
    1. 多头自注意力机制
    2. 位置前馈网络
    
    每个子层都有残差连接和LayerNorm
    
    Args:
        d_model: 模型维度
        num_heads: 注意力头数
        d_ff: 前馈网络隐藏层维度
        dropout: dropout概率
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # TODO: 初始化编码器层组件
        # 1. 多头自注意力层
        # 2. 前馈网络层
        # 3. 两个LayerNorm层（用于残差连接）
        # 4. Dropout层
        
        self.self_attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        # LayerNorm层（用于残差连接）
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,  # [batch_size, seq_len, d_model]
        attention_mask: Optional[torch.Tensor] = None,  # [batch_size, 1, 1, seq_len]
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            attention_mask: 注意力掩码
            
        Returns:
            编码器层输出 [batch_size, seq_len, d_model]
        """
        # TODO: 实现编码器层前向传播
        # 1. 多头自注意力 + 残差连接 + LayerNorm
        # 2. 前馈网络 + 残差连接 + LayerNorm
        
        # 第一个子层：多头自注意力
        # 计算自注意力
        attention_output, attention_weights = self.self_attention(x, attention_mask)
        
        # 残差连接和LayerNorm
        x = self.norm1(x + self.dropout(attention_output))
        
        # 第二个子层：前馈网络
        # 计算前馈网络输出
        ff_output = self.feed_forward(x)
        
        # 残差连接和LayerNorm
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class BertEncoder(nn.Module):
    """BERT编码器
    
    堆叠多个BERT编码器层
    
    Args:
        d_model: 模型维度
        num_layers: 编码器层数
        num_heads: 注意力头数
        d_ff: 前馈网络隐藏层维度
        dropout: dropout概率
    """
    
    def __init__(
        self,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # TODO: 初始化编码器
        # 1. 创建多个编码器层
        # 2. 使用ModuleList包装
        
        self.layers = nn.ModuleList([
            BertEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
    def forward(
        self,
        hidden_states: torch.Tensor,  # [batch_size, seq_len, d_model]
        attention_mask: Optional[torch.Tensor] = None,  # [batch_size, 1, 1, seq_len]
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            hidden_states: 输入隐藏状态
            attention_mask: 注意力掩码
            
        Returns:
            编码器输出 [batch_size, seq_len, d_model]
        """
        # TODO: 实现编码器前向传播
        # 依次通过每个编码器层
        
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
            
        return hidden_states
