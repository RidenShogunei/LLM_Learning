"""
BERT模型演示脚本

展示如何使用手写的BERT模型进行预训练任务
"""

import torch
import torch.nn as nn
from bert.model import BertConfig, BertForPreTraining
from bert.utils import BertTokenizer, mask_tokens_for_mlm, set_seed
import random


def create_sample_data(batch_size=4, seq_len=20, vocab_size=1000):
    """创建示例数据"""
    print("创建示例数据...")
    
    # 创建简单的词汇表
    vocab = [f"word_{i}" for i in range(vocab_size)]
    vocab.extend(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    
    # 创建分词器
    tokenizer = BertTokenizer(vocab)
    
    # 创建示例句子对
    sentences = [
        ("This is the first sentence.", "This is the second sentence."),
        ("The weather is nice today.", "I like to go for a walk."),
        ("Machine learning is fascinating.", "Deep learning is a subset of ML."),
        ("Python is a great programming language.", "It has many useful libraries."),
    ]
    
    # 编码数据
    batch_data = []
    for text_a, text_b in sentences:
        encoded = tokenizer.encode_pair(text_a, text_b, max_length=seq_len)
        batch_data.append(encoded)
    
    # 转换为张量
    input_ids = torch.tensor([data["input_ids"] for data in batch_data])
    token_type_ids = torch.tensor([data["token_type_ids"] for data in batch_data])
    attention_mask = torch.tensor([data["attention_mask"] for data in batch_data])
    
    # 创建NSP标签（随机生成）
    next_sentence_label = torch.randint(0, 2, (batch_size,))
    
    # 为MLM任务掩码tokens
    masked_input_ids, mask_indices = mask_tokens_for_mlm(input_ids, tokenizer)
    
    # 创建MLM标签
    labels = torch.full_like(input_ids, -100)
    labels[mask_indices] = input_ids[mask_indices]
    
    print(f"输入形状: {input_ids.shape}")
    print(f"掩码位置数量: {mask_indices.sum().item()}")
    
    # 创建正确的注意力掩码形状 [batch_size, 1, 1, seq_len]
    attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
    
    return {
        "input_ids": masked_input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "next_sentence_label": next_sentence_label,
    }, tokenizer


def demo_model_forward():
    """演示模型前向传播"""
    print("\n" + "="*50)
    print("BERT模型前向传播演示")
    print("="*50)
    
    # 设置随机种子
    set_seed(42)
    
    # 创建模型配置
    config = BertConfig(
        vocab_size=1005,  # 1000个普通词 + 5个特殊token
        d_model=128,
        num_layers=2,
        num_heads=8,
        d_ff=512,
        max_position_embeddings=512,
    )
    
    print(f"模型配置:")
    print(f"  词汇表大小: {config.vocab_size}")
    print(f"  模型维度: {config.d_model}")
    print(f"  编码器层数: {config.num_layers}")
    print(f"  注意力头数: {config.num_heads}")
    
    # 创建模型
    model = BertForPreTraining(config)
    print(f"\n模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建示例数据
    batch_data, tokenizer = create_sample_data()
    
    # 前向传播
    print("\n执行前向传播...")
    with torch.no_grad():
        outputs = model(
            input_ids=batch_data["input_ids"],
            token_type_ids=batch_data["token_type_ids"],
            attention_mask=batch_data["attention_mask"],
            labels=batch_data["labels"],
            next_sentence_label=batch_data["next_sentence_label"],
        )
    
    # 显示输出信息
    print(f"MLM预测形状: {outputs['prediction_scores'].shape}")
    print(f"NSP预测形状: {outputs['seq_relationship_scores'].shape}")
    print(f"隐藏状态形状: {outputs['hidden_states'].shape}")
    print(f"池化输出形状: {outputs['pooler_output'].shape}")
    
    # 计算损失
    mlm_loss = nn.CrossEntropyLoss(ignore_index=-100)(
        outputs["prediction_scores"].view(-1, config.vocab_size),
        batch_data["labels"].view(-1)
    )
    nsp_loss = nn.CrossEntropyLoss()(
        outputs["seq_relationship_scores"],
        batch_data["next_sentence_label"]
    )
    total_loss = mlm_loss + nsp_loss
    
    print(f"\n损失值:")
    print(f"  MLM损失: {mlm_loss.item():.4f}")
    print(f"  NSP损失: {nsp_loss.item():.4f}")
    print(f"  总损失: {total_loss.item():.4f}")
    
    return model, batch_data, outputs


def demo_attention_weights():
    """演示注意力权重可视化"""
    print("\n" + "="*50)
    print("注意力权重演示")
    print("="*50)
    
    # 创建小模型用于演示
    config = BertConfig(
        vocab_size=1005,
        d_model=64,  # 小模型便于观察
        num_layers=1,
        num_heads=4,
        d_ff=256,
    )
    
    from bert.model import BertModel
    model = BertModel(config)
    
    # 创建简单输入
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 0, 0, 0]])  # 包含padding
    token_type_ids = torch.zeros_like(input_ids)
    
    # 获取注意力权重
    with torch.no_grad():
        # 需要修改模型以返回注意力权重（这里简化演示）
        outputs, pooler_output = model(input_ids, token_type_ids)
    
    print(f"输入token IDs: {input_ids[0].tolist()}")
    print(f"输出形状: {outputs.shape}")
    print("注意力权重信息需要修改模型代码才能获取，这里仅作演示")


def demo_training_step():
    """演示训练步骤"""
    print("\n" + "="*50)
    print("训练步骤演示")
    print("="*50)
    
    # 创建模型和数据
    config = BertConfig(
        vocab_size=1005,
        d_model=128,
        num_layers=2,
        num_heads=8,
        d_ff=512,
    )
    
    model = BertForPreTraining(config)
    batch_data, tokenizer = create_sample_data(batch_size=2, seq_len=10)  # 明确指定batch_size=2
    
    # 创建优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    
    print("执行一步训练...")
    
    # 训练模式
    model.train()
    
    # 前向传播
    outputs = model(
        input_ids=batch_data["input_ids"],
        token_type_ids=batch_data["token_type_ids"],
        attention_mask=batch_data["attention_mask"],
        labels=batch_data["labels"],
        next_sentence_label=batch_data["next_sentence_label"],
    )
    
    # 计算损失
    mlm_loss = nn.CrossEntropyLoss(ignore_index=-100)(
        outputs["prediction_scores"].view(-1, config.vocab_size),
        batch_data["labels"].view(-1)
    )
    nsp_loss = nn.CrossEntropyLoss()(
        outputs["seq_relationship_scores"],
        batch_data["next_sentence_label"]
    )
    total_loss = mlm_loss + nsp_loss
    
    print(f"训练前损失: {total_loss.item():.4f}")
    
    # 反向传播
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    print("训练步骤完成！")
    
    # 再次计算损失
    with torch.no_grad():
        outputs = model(
            input_ids=batch_data["input_ids"],
            token_type_ids=batch_data["token_type_ids"],
            attention_mask=batch_data["attention_mask"],
            labels=batch_data["labels"],
            next_sentence_label=batch_data["next_sentence_label"],
        )
        
        mlm_loss = nn.CrossEntropyLoss(ignore_index=-100)(
            outputs["prediction_scores"].view(-1, config.vocab_size),
            batch_data["labels"].view(-1)
        )
        nsp_loss = nn.CrossEntropyLoss()(
            outputs["seq_relationship_scores"],
            batch_data["next_sentence_label"]
        )
        total_loss = mlm_loss + nsp_loss
        
        print(f"训练后损失: {total_loss.item():.4f}")


def main():
    """主函数"""
    print("BERT模型演示")
    print("="*50)
    
    try:
        # 演示模型前向传播
        model, batch_data, outputs = demo_model_forward()
        
        # 演示注意力权重
        demo_attention_weights()
        
        # 演示训练步骤
        demo_training_step()
        
        print("\n" + "="*50)
        print("演示完成！")
        print("="*50)
        print("\n主要功能:")
        print("✓ BERT模型前向传播")
        print("✓ MLM和NSP任务预测")
        print("✓ 注意力掩码处理")
        print("✓ 梯度计算和反向传播")
        print("✓ 训练步骤执行")
        
        print("\n下一步:")
        print("- 使用BertTrainer进行完整训练")
        print("- 实现数据加载器")
        print("- 添加模型保存和加载")
        print("- 实现下游任务微调")
        
    except Exception as e:
        print(f"演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
