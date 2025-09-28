"""
快速测试BERT模型是否正常工作
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import torch
from bert.model import BertConfig, BertForPreTraining
from bert.utils import BertTokenizer, mask_tokens_for_mlm, set_seed


def quick_test():
    """快速测试BERT模型"""
    print("🚀 开始BERT模型快速测试...")
    
    # 设置随机种子
    set_seed(42)
    
    # 创建小配置用于测试
    config = BertConfig(
        vocab_size=1005,  # 1000个普通词 + 5个特殊token
        d_model=64,       # 小模型便于测试
        num_layers=2,
        num_heads=4,
        d_ff=256,
    )
    
    print(f"✓ 创建配置: d_model={config.d_model}, layers={config.num_layers}")
    
    # 创建模型
    model = BertForPreTraining(config)
    print(f"✓ 创建模型: 参数量={sum(p.numel() for p in model.parameters()):,}")
    
    # 创建简单的词汇表
    vocab = [f"word_{i}" for i in range(1000)]
    vocab.extend(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    tokenizer = BertTokenizer(vocab)
    print("✓ 创建分词器")
    
    # 创建测试数据
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, 2, (batch_size, seq_len))
    next_sentence_label = torch.randint(0, 2, (batch_size,))
    
    # 为MLM掩码
    masked_input_ids, mask_indices = mask_tokens_for_mlm(input_ids, tokenizer)
    labels = torch.full_like(input_ids, -100)
    labels[mask_indices] = input_ids[mask_indices]
    
    print(f"✓ 创建测试数据: batch_size={batch_size}, seq_len={seq_len}")
    
    # 前向传播
    try:
        with torch.no_grad():
            outputs = model(
                input_ids=masked_input_ids,
                token_type_ids=token_type_ids,
                labels=labels,
                next_sentence_label=next_sentence_label,
            )
        print("✓ 前向传播成功")
        
        # 检查输出形状
        assert outputs["prediction_scores"].shape == (batch_size, seq_len, config.vocab_size)
        assert outputs["seq_relationship_scores"].shape == (batch_size, 2)
        print("✓ 输出形状正确")
        
        # 计算损失
        mlm_loss = torch.nn.CrossEntropyLoss(ignore_index=-100)(
            outputs["prediction_scores"].view(-1, config.vocab_size),
            labels.view(-1)
        )
        nsp_loss = torch.nn.CrossEntropyLoss()(
            outputs["seq_relationship_scores"],
            next_sentence_label
        )
        print(f"✓ 损失计算成功: MLM={mlm_loss.item():.4f}, NSP={nsp_loss.item():.4f}")
        
        # 测试反向传播
        total_loss = mlm_loss + nsp_loss
        total_loss.backward()
        
        # 检查梯度
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad, "没有检测到梯度"
        print("✓ 反向传播成功")
        
        print("\n🎉 所有测试通过！BERT模型工作正常。")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = quick_test()
    if success:
        print("\n✅ BERT模型已准备就绪，可以开始学习和实验！")
    else:
        print("\n❌ 请检查代码中的问题。")
