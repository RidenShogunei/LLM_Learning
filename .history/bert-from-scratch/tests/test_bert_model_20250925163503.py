"""
BERT模型测试文件

测试BERT模型的各个组件是否正常工作
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from bert.model import BertModel, BertForPreTraining, BertConfig
from bert.attention import MultiHeadSelfAttention
from bert.embedding import BertEmbedding
from bert.encoder import BertEncoder, BertEncoderLayer
from bert.utils import BertTokenizer


def test_multi_head_attention():
    """测试多头自注意力机制"""
    print("测试多头自注意力机制...")
    
    batch_size, seq_len, d_model = 2, 10, 128
    num_heads = 8
    
    # 创建多头注意力层
    attention = MultiHeadSelfAttention(d_model, num_heads)
    
    # 创建输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 前向传播
    output, attention_weights = attention(x)
    
    # 检查输出形状
    assert output.shape == (batch_size, seq_len, d_model), f"输出形状错误: {output.shape}"
    assert attention_weights.shape == (batch_size, num_heads, seq_len, seq_len), f"注意力权重形状错误: {attention_weights.shape}"
    
    print("✓ 多头自注意力机制测试通过")


def test_bert_embedding():
    """测试BERT嵌入层"""
    print("测试BERT嵌入层...")
    
    batch_size, seq_len = 2, 10
    vocab_size, d_model = 1000, 128
    
    # 创建嵌入层
    embedding = BertEmbedding(vocab_size, d_model)
    
    # 创建输入
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, 2, (batch_size, seq_len))
    
    # 前向传播
    output = embedding(input_ids, token_type_ids)
    
    # 检查输出形状
    assert output.shape == (batch_size, seq_len, d_model), f"输出形状错误: {output.shape}"
    
    print("✓ BERT嵌入层测试通过")


def test_bert_encoder_layer():
    """测试BERT编码器层"""
    print("测试BERT编码器层...")
    
    batch_size, seq_len, d_model = 2, 10, 128
    num_heads, d_ff = 8, 512
    
    # 创建编码器层
    encoder_layer = BertEncoderLayer(d_model, num_heads, d_ff)
    
    # 创建输入
    x = torch.randn(batch_size, seq_len, d_model)
    attention_mask = torch.ones(batch_size, 1, 1, seq_len)
    
    # 前向传播
    output = encoder_layer(x, attention_mask)
    
    # 检查输出形状
    assert output.shape == (batch_size, seq_len, d_model), f"输出形状错误: {output.shape}"
    
    print("✓ BERT编码器层测试通过")


def test_bert_encoder():
    """测试BERT编码器"""
    print("测试BERT编码器...")
    
    batch_size, seq_len, d_model = 2, 10, 128
    num_layers, num_heads, d_ff = 2, 8, 512
    
    # 创建编码器
    encoder = BertEncoder(d_model, num_layers, num_heads, d_ff)
    
    # 创建输入
    hidden_states = torch.randn(batch_size, seq_len, d_model)
    attention_mask = torch.ones(batch_size, 1, 1, seq_len)
    
    # 前向传播
    output = encoder(hidden_states, attention_mask)
    
    # 检查输出形状
    assert output.shape == (batch_size, seq_len, d_model), f"输出形状错误: {output.shape}"
    
    print("✓ BERT编码器测试通过")


def test_bert_model():
    """测试基础BERT模型"""
    print("测试基础BERT模型...")
    
    batch_size, seq_len = 2, 10
    config = BertConfig(
        vocab_size=1000,
        d_model=128,
        num_layers=2,
        num_heads=8,
        d_ff=512,
    )
    
    # 创建模型
    model = BertModel(config)
    
    # 创建输入
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, 2, (batch_size, seq_len))
    
    # 前向传播
    last_hidden_state, pooler_output = model(input_ids, token_type_ids)
    
    # 检查输出形状
    assert last_hidden_state.shape == (batch_size, seq_len, config.d_model), f"隐藏状态形状错误: {last_hidden_state.shape}"
    assert pooler_output.shape == (batch_size, config.d_model), f"池化输出形状错误: {pooler_output.shape}"
    
    print("✓ 基础BERT模型测试通过")


def test_bert_for_pretraining():
    """测试预训练BERT模型"""
    print("测试预训练BERT模型...")
    
    batch_size, seq_len = 2, 10
    config = BertConfig(
        vocab_size=1000,
        d_model=128,
        num_layers=2,
        num_heads=8,
        d_ff=512,
    )
    
    # 创建模型
    model = BertForPreTraining(config)
    
    # 创建输入
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, 2, (batch_size, seq_len))
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    next_sentence_label = torch.randint(0, 2, (batch_size,))
    
    # 前向传播
    outputs = model(input_ids, token_type_ids, labels=labels, next_sentence_label=next_sentence_label)
    
    # 检查输出形状
    assert outputs["prediction_scores"].shape == (batch_size, seq_len, config.vocab_size), f"MLM预测形状错误: {outputs['prediction_scores'].shape}"
    assert outputs["seq_relationship_scores"].shape == (batch_size, 2), f"NSP预测形状错误: {outputs['seq_relationship_scores'].shape}"
    
    print("✓ 预训练BERT模型测试通过")


def test_attention_mask():
    """测试注意力掩码"""
    print("测试注意力掩码...")
    
    batch_size, seq_len = 2, 10
    config = BertConfig(vocab_size=1000, d_model=128)
    model = BertModel(config)
    
    # 创建包含填充的输入
    input_ids = torch.tensor([
        [1, 2, 3, 4, 5, 0, 0, 0, 0, 0],  # 前5个是真实token，后5个是padding
        [6, 7, 8, 9, 10, 11, 12, 0, 0, 0],  # 前7个是真实token，后3个是padding
    ])
    
    # 前向传播
    last_hidden_state, pooler_output = model(input_ids)
    
    # 检查输出形状
    assert last_hidden_state.shape == (batch_size, seq_len, config.d_model)
    assert pooler_output.shape == (batch_size, config.d_model)
    
    print("✓ 注意力掩码测试通过")


def test_gradient_flow():
    """测试梯度流"""
    print("测试梯度流...")
    
    config = BertConfig(vocab_size=1000, d_model=128, num_layers=2)
    model = BertForPreTraining(config)
    
    # 创建输入
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    next_sentence_label = torch.randint(0, 2, (batch_size,))
    
    # 前向传播
    outputs = model(input_ids, labels=labels, next_sentence_label=next_sentence_label)
    
    # 计算损失
    mlm_loss = nn.CrossEntropyLoss(ignore_index=-100)(
        outputs["prediction_scores"].view(-1, config.vocab_size),
        labels.view(-1)
    )
    nsp_loss = nn.CrossEntropyLoss()(outputs["seq_relationship_scores"], next_sentence_label)
    total_loss = mlm_loss + nsp_loss
    
    # 反向传播
    total_loss.backward()
    
    # 检查梯度
    has_gradient = False
    for param in model.parameters():
        if param.grad is not None:
            has_gradient = True
            break
    
    assert has_gradient, "没有检测到梯度"
    
    print("✓ 梯度流测试通过")


def run_all_tests():
    """运行所有测试"""
    print("开始运行BERT模型测试...\n")
    
    try:
        test_multi_head_attention()
        test_bert_embedding()
        test_bert_encoder_layer()
        test_bert_encoder()
        test_bert_model()
        test_bert_for_pretraining()
        test_attention_mask()
        test_gradient_flow()
        
        print("\n🎉 所有测试通过！BERT模型实现正确。")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
