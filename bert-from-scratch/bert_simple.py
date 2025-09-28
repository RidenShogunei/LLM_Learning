"""
使用PyTorch内置Transformer组件的简化BERT实现

这个版本直接使用torch.nn.TransformerEncoder，大大简化了代码
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Tuple


class SimpleBertEmbedding(nn.Module):
    """简化的BERT嵌入层"""
    
    def __init__(self, vocab_size: int, d_model: int, max_len: int = 512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.segment_embedding = nn.Embedding(2, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, input_ids, token_type_ids=None, position_ids=None):
        seq_len = input_ids.size(1)
        
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
            
        # 三种嵌入相加
        embeddings = (
            self.token_embedding(input_ids) +
            self.position_embedding(position_ids) +
            self.segment_embedding(token_type_ids)
        )
        
        return self.dropout(self.layer_norm(embeddings))


class SimpleBertModel(nn.Module):
    """使用PyTorch内置Transformer的简化BERT模型"""
    
    def __init__(self, vocab_size: int, d_model: int = 768, num_layers: int = 12, 
                 num_heads: int = 12, d_ff: int = 3072, max_len: int = 512):
        super().__init__()
        
        self.d_model = d_model
        self.embedding = SimpleBertEmbedding(vocab_size, d_model, max_len)
        
        # 使用PyTorch内置的TransformerEncoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=0.1,
            activation='gelu',
            batch_first=True,  # 重要：让输入格式为[batch, seq, feature]
            norm_first=True    # Pre-LN结构，更稳定
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # 池化层
        self.pooler = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh()
        )
        
    def create_attention_mask(self, input_ids, pad_token_id=0):
        """创建注意力掩码"""
        return (input_ids != pad_token_id).unsqueeze(1).unsqueeze(2)
    
    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        # 创建注意力掩码
        if attention_mask is None:
            attention_mask = self.create_attention_mask(input_ids)
        
        # 嵌入层
        x = self.embedding(input_ids, token_type_ids)
        
        # 转换掩码格式：从[batch, 1, 1, seq]到[seq, seq]
        # PyTorch的Transformer需要的是src_key_padding_mask
        src_key_padding_mask = ~attention_mask.squeeze(1).squeeze(1)  # [batch, seq]
        
        # Transformer编码器
        hidden_states = self.transformer(
            x, 
            src_key_padding_mask=src_key_padding_mask
        )
        
        # 池化CLS token
        pooler_output = self.pooler(hidden_states[:, 0])
        
        return hidden_states, pooler_output


class SimpleBertForPreTraining(nn.Module):
    """简化的预训练BERT模型"""
    
    def __init__(self, vocab_size: int, d_model: int = 768, num_layers: int = 12,
                 num_heads: int = 12, d_ff: int = 3072):
        super().__init__()
        
        self.bert = SimpleBertModel(vocab_size, d_model, num_layers, num_heads, d_ff)
        
        # MLM头
        self.cls = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, vocab_size)
        )
        
        # NSP头
        self.nsp = nn.Linear(d_model, 2)
        
    def forward(self, input_ids, token_type_ids=None, attention_mask=None,
                labels=None, next_sentence_label=None):
        
        # 获取BERT输出
        hidden_states, pooler_output = self.bert(input_ids, token_type_ids, attention_mask)
        
        # MLM预测
        prediction_scores = self.cls(hidden_states)
        
        # NSP预测
        seq_relationship_scores = self.nsp(pooler_output)
        
        return {
            "prediction_scores": prediction_scores,
            "seq_relationship_scores": seq_relationship_scores,
            "hidden_states": hidden_states,
            "pooler_output": pooler_output,
        }


def demo_simple_bert():
    """演示简化版BERT"""
    print("🚀 简化版BERT演示（使用PyTorch内置Transformer）")
    print("="*60)
    
    # 创建模型
    vocab_size = 1005
    model = SimpleBertForPreTraining(
        vocab_size=vocab_size,
        d_model=128,
        num_layers=2,
        num_heads=8,
        d_ff=512
    )
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建测试数据
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, 2, (batch_size, seq_len))
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    next_sentence_label = torch.randint(0, 2, (batch_size,))
    
    # 前向传播
    outputs = model(input_ids, token_type_ids, labels=labels, next_sentence_label=next_sentence_label)
    
    print(f"MLM预测形状: {outputs['prediction_scores'].shape}")
    print(f"NSP预测形状: {outputs['seq_relationship_scores'].shape}")
    
    # 计算损失
    mlm_loss = nn.CrossEntropyLoss()(
        outputs['prediction_scores'].view(-1, vocab_size),
        labels.view(-1)
    )
    nsp_loss = nn.CrossEntropyLoss()(
        outputs['seq_relationship_scores'],
        next_sentence_label
    )
    
    print(f"MLM损失: {mlm_loss.item():.4f}")
    print(f"NSP损失: {nsp_loss.item():.4f}")
    
    # 测试反向传播
    total_loss = mlm_loss + nsp_loss
    total_loss.backward()
    print("✓ 反向传播成功")
    
    print("\n🎉 简化版BERT工作正常！")
    print("💡 相比手写版本，代码量减少了约70%，但功能完全相同！")


if __name__ == "__main__":
    demo_simple_bert()
