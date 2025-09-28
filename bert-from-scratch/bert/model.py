"""
BERT模型（学习用骨架）

目标：
- 实现基础BERT模型
- 实现用于预训练的BERT模型（包含MLM和NSP任务头）
- 实现注意力掩码生成
- 提供模型配置类

BERT模型特点：
- 基于Transformer编码器
- 支持双向注意力
- 包含两个预训练任务：MLM和NSP
- 可以用于各种下游任务
"""

from typing import Optional, Tuple, Dict, Any
import torch
from torch import nn
from .embedding import BertEmbedding
from .encoder import BertEncoder


class BertConfig:
    """BERT模型配置类
    
    包含BERT模型的所有超参数
    """
    
    def __init__(
        self,
        vocab_size: int = 30522,  # BERT-base的词汇表大小
        d_model: int = 768,  # 模型维度
        num_layers: int = 12,  # 编码器层数
        num_heads: int = 12,  # 注意力头数
        d_ff: int = 3072,  # 前馈网络维度（通常是d_model的4倍）
        max_position_embeddings: int = 512,  # 最大位置编码长度
        type_vocab_size: int = 2,  # 段类型数量
        hidden_dropout_prob: float = 0.1,  # 隐藏层dropout概率
        attention_probs_dropout_prob: float = 0.1,  # 注意力dropout概率
        initializer_range: float = 0.02,  # 权重初始化范围
        layer_norm_eps: float = 1e-12,  # LayerNorm的epsilon
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps


class BertModel(nn.Module):
    """基础BERT模型
    
    包含嵌入层和编码器，输出隐藏状态
    
    Args:
        config: BERT配置
    """
    
    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        
        # TODO: 初始化BERT模型组件
        # 1. 嵌入层
        # 2. 编码器
        # 3. 池化层（用于CLS token的输出）
        
        # 嵌入层
        self.embeddings = BertEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=config.type_vocab_size,
            dropout=config.hidden_dropout_prob,
        )
        
        # 编码器
        self.encoder = BertEncoder(
            d_model=config.d_model,
            num_layers=config.num_layers, 
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            dropout=config.hidden_dropout_prob,
        )
        
        # 池化层（用于CLS token）
        self.pooler = nn.Linear(config.d_model, config.d_model)
        self.pooler_activation = nn.Tanh()
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        # TODO: 实现权重初始化
        # 1. 线性层使用正态分布初始化
        # 2. 偏置项初始化为0
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])
                    
    def create_attention_mask(self, input_ids: torch.Tensor, pad_token_id: int = 0) -> torch.Tensor:
        """创建注意力掩码
        
        Args:
            input_ids: 输入token ID [batch_size, seq_len]
            pad_token_id: 填充token的ID
            
        Returns:
            注意力掩码 [batch_size, 1, 1, seq_len]
        """
        # TODO: 实现注意力掩码创建
        # 1. 创建掩码：非填充位置为1，填充位置为0
        # 2. 扩展到正确的维度
        
        mask = (input_ids != pad_token_id).unsqueeze(1).unsqueeze(2)
        return mask.to(input_ids.dtype)
        
    def forward(
        self,
        input_ids: torch.Tensor,  # [batch_size, seq_len]
        token_type_ids: Optional[torch.Tensor] = None,  # [batch_size, seq_len]
        attention_mask: Optional[torch.Tensor] = None,  # [batch_size, 1, 1, seq_len]
        position_ids: Optional[torch.Tensor] = None,  # [batch_size, seq_len]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            input_ids: 输入token ID
            token_type_ids: 段ID
            attention_mask: 注意力掩码
            position_ids: 位置ID
            
        Returns:
            last_hidden_state: 最后一层的隐藏状态 [batch_size, seq_len, d_model]
            pooler_output: 池化后的CLS token输出 [batch_size, d_model]
        """
        # TODO: 实现BERT模型前向传播
        # 1. 创建注意力掩码（如果没有提供）
        # 2. 通过嵌入层
        # 3. 通过编码器
        # 4. 池化CLS token输出
        
        # 创建注意力掩码
        if attention_mask is None:
            attention_mask = self.create_attention_mask(input_ids)
            
        # 嵌入层
        embedding_output = self.embeddings(input_ids, token_type_ids, position_ids)
        
        # 编码器
        encoder_outputs = self.encoder(embedding_output, attention_mask)
        
        # 池化CLS token输出
        pooler_output = self.pooler_activation(self.pooler(encoder_outputs[:, 0]))
        
        return encoder_outputs, pooler_output


class BertForPreTraining(nn.Module):
    """用于预训练的BERT模型
    
    包含MLM（掩码语言模型）和NSP（下一句预测）任务头
    
    Args:
        config: BERT配置
    """
    
    def __init__(self, config: BertConfig):
        super().__init__()
        self.config = config
        
        # TODO: 初始化预训练BERT模型
        # 1. 基础BERT模型
        # 2. MLM任务头
        # 3. NSP任务头
        
        # 基础BERT模型
        self.bert = BertModel(config)
        
        # MLM任务头
        self.cls = BertOnlyMLMHead(config)
        
        # NSP任务头
        self.nsp = BertOnlyNSPHead(config)
        
    def forward(
        self,
        input_ids: torch.Tensor,  # [batch_size, seq_len]
        token_type_ids: Optional[torch.Tensor] = None,  # [batch_size, seq_len]
        attention_mask: Optional[torch.Tensor] = None,  # [batch_size, 1, 1, seq_len]
        labels: Optional[torch.Tensor] = None,  # [batch_size, seq_len] MLM标签
        next_sentence_label: Optional[torch.Tensor] = None,  # [batch_size] NSP标签
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Returns:
            包含MLM和NSP预测结果的字典
        """
        # TODO: 实现预训练BERT前向传播
        # 1. 通过基础BERT模型
        # 2. 计算MLM预测
        # 3. 计算NSP预测
        
        # 基础BERT模型前向传播
        outputs, pooler_output = self.bert(input_ids, token_type_ids, attention_mask)
        
        # MLM预测
        prediction_scores = self.cls(outputs)
        
        # NSP预测
        seq_relationship_scores = self.nsp(pooler_output)
        
        result = {
            "prediction_scores": prediction_scores,
            "seq_relationship_scores": seq_relationship_scores,
            "hidden_states": outputs,
            "pooler_output": pooler_output,
        }
        
        return result


class BertOnlyMLMHead(nn.Module):
    """MLM任务头
    
    用于掩码语言模型任务
    """
    
    def __init__(self, config: BertConfig):
        super().__init__()
        
        # TODO: 实现MLM任务头
        # 1. 线性变换层
        # 2. 激活函数
        # 3. LayerNorm
        # 4. 输出投影层
        
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.d_model, config.vocab_size)
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            hidden_states: 编码器输出 [batch_size, seq_len, d_model]
            
        Returns:
            MLM预测分数 [batch_size, seq_len, vocab_size]
        """
        # TODO: 实现MLM任务头前向传播
        
        x = self.dense(hidden_states)
        x = self.activation(x)
        x = self.layer_norm(x)
        x = self.decoder(x)
        
        return x


class BertOnlyNSPHead(nn.Module):
    """NSP任务头
    
    用于下一句预测任务
    """
    
    def __init__(self, config: BertConfig):
        super().__init__()
        
        # TODO: 实现NSP任务头
        # 1. 线性变换层（输出2个类别）
        
        self.seq_relationship = nn.Linear(config.d_model, 2)
        
    def forward(self, pooler_output: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            pooler_output: 池化后的CLS token输出 [batch_size, d_model]
            
        Returns:
            NSP预测分数 [batch_size, 2]
        """
        # TODO: 实现NSP任务头前向传播
        
        return self.seq_relationship(pooler_output)
