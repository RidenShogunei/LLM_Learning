"""
BERT嵌入层（学习用骨架）

目标：
- 实现词嵌入（Token Embedding）
- 实现位置嵌入（Position Embedding）
- 实现段嵌入（Segment Embedding）
- 三种嵌入的相加和LayerNorm

BERT嵌入的特点：
- 使用可学习的位置嵌入（与Transformer的正弦位置编码不同）
- 包含段嵌入用于区分不同句子（NSP任务需要）
- 所有嵌入相加后进行LayerNorm和Dropout
"""

from typing import Optional
import torch
from torch import nn
import math


class BertEmbedding(nn.Module):
    """BERT嵌入层
    
    包含三种嵌入：
    1. Token Embedding: 词嵌入
    2. Position Embedding: 位置嵌入
    3. Segment Embedding: 段嵌入
    
    Args:
        vocab_size: 词汇表大小
        d_model: 模型维度
        max_position_embeddings: 最大位置编码长度
        type_vocab_size: 段类型数量（通常为2：句子A和句子B）
        dropout: dropout概率
        padding_idx: 填充token的索引
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()
        
        # TODO: 初始化三种嵌入层
        # 1. 词嵌入层
        # 2. 位置嵌入层
        # 3. 段嵌入层
        # 4. LayerNorm层
        # 5. Dropout层
        
        self.d_model = d_model
        
        # 词嵌入层
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=padding_idx
        )
        
        # 位置嵌入层（可学习的）
        self.position_embedding = nn.Embedding(max_position_embeddings, d_model)
        
        # 段嵌入层（用于区分不同句子）
        self.segment_embedding = nn.Embedding(type_vocab_size, d_model)
        
        # LayerNorm和Dropout
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        # TODO: 实现权重初始化
        # 1. 词嵌入使用正态分布初始化
        # 2. 位置嵌入使用正态分布初始化
        # 3. 段嵌入使用正态分布初始化
        
        # 词嵌入初始化
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        
        # 位置嵌入初始化
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        
        # 段嵌入初始化
        nn.init.normal_(self.segment_embedding.weight, mean=0.0, std=0.02)
        
    def forward(
        self,
        input_ids: torch.Tensor,  # [batch_size, seq_len]
        token_type_ids: Optional[torch.Tensor] = None,  # [batch_size, seq_len]
        position_ids: Optional[torch.Tensor] = None,  # [batch_size, seq_len]
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            input_ids: 输入token的ID
            token_type_ids: 段ID（0表示句子A，1表示句子B）
            position_ids: 位置ID
            
        Returns:
            嵌入后的张量 [batch_size, seq_len, d_model]
        """
        # TODO: 实现嵌入层前向传播
        # 1. 获取序列长度
        # 2. 生成位置ID（如果没有提供）
        # 3. 生成段ID（如果没有提供）
        # 4. 计算三种嵌入
        # 5. 相加并应用LayerNorm和Dropout
        
        batch_size, seq_len = input_ids.size()
        
        # 生成位置ID（如果没有提供）
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # 生成段ID（如果没有提供，默认为0）
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
            
        # 计算三种嵌入
        token_embeddings = self.token_embedding(input_ids)  # [batch_size, seq_len, d_model]
        position_embeddings = self.position_embedding(position_ids)  # [batch_size, seq_len, d_model]
        segment_embeddings = self.segment_embedding(token_type_ids)  # [batch_size, seq_len, d_model]
        
        # 三种嵌入相加
        embeddings = token_embeddings + position_embeddings + segment_embeddings
        
        # 应用LayerNorm和Dropout
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


class SinusoidalPositionalEncoding(nn.Module):
    """正弦位置编码（可选，用于对比实验）
    
    这是Transformer中使用的正弦位置编码，
    在BERT中通常不使用，但可以作为对比实验
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算div_term
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        # 应用正弦和余弦函数
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为缓冲区（不参与梯度更新）
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        添加位置编码
        
        Args:
            x: 输入张量 [batch_size, seq_len, d_model]
            
        Returns:
            添加位置编码后的张量
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]
