"""
BERT模型从零开始实现

这个包包含了BERT（Bidirectional Encoder Representations from Transformers）模型的完整实现，
包括：
- 多头自注意力机制
- 位置编码和词嵌入
- BERT编码器层
- 预训练任务（MLM和NSP）
- 完整的BERT模型

主要组件：
- attention: 多头自注意力机制
- embedding: 词嵌入、位置编码、段嵌入
- encoder: BERT编码器层和堆叠
- model: 完整的BERT模型
- trainer: 预训练和微调训练器
- utils: 工具函数
"""

from .attention import MultiHeadSelfAttention
from .embedding import BertEmbedding
from .encoder import BertEncoder, BertEncoderLayer
from .model import BertModel, BertForPreTraining
from .trainer import BertTrainer

__version__ = "1.0.0"
__all__ = [
    "MultiHeadSelfAttention",
    "BertEmbedding", 
    "BertEncoder",
    "BertEncoderLayer",
    "BertModel",
    "BertForPreTraining",
    "BertTrainer"
]
