"""
BERT架构完整解析

展示BERT的完整结构层次和组件关系
"""

import torch
import torch.nn as nn
from bert.model import BertConfig, BertModel, BertForPreTraining


def visualize_bert_architecture():
    """可视化BERT的完整架构"""
    
    print("🏗️ BERT完整架构解析")
    print("="*60)
    
    # 创建配置
    config = BertConfig(
        vocab_size=1000,
        d_model=128,
        num_layers=2,
        num_heads=8,
        d_ff=512
    )
    
    print(f"📊 模型配置:")
    print(f"  词汇表大小: {config.vocab_size}")
    print(f"  模型维度: {config.d_model}")
    print(f"  编码器层数: {config.num_layers}")
    print(f"  注意力头数: {config.num_heads}")
    print(f"  前馈网络维度: {config.d_ff}")
    
    # 创建基础BERT模型
    bert_model = BertModel(config)
    
    print(f"\n🔍 基础BERT模型结构:")
    print("BertModel")
    print("├── embeddings (BertEmbedding)")
    print("│   ├── token_embedding")
    print("│   ├── position_embedding") 
    print("│   ├── segment_embedding")
    print("│   └── layer_norm + dropout")
    print("├── encoder (BertEncoder)")
    print("│   └── layers (ModuleList)")
    print("│       ├── layer[0] (BertEncoderLayer)")
    print("│       │   ├── self_attention (MultiHeadSelfAttention)")
    print("│       │   │   ├── q_linear, k_linear, v_linear")
    print("│       │   │   ├── attention (ScaledDotProductAttention)")
    print("│       │   │   └── out_linear")
    print("│       │   ├── feed_forward (PositionwiseFeedForward)")
    print("│       │   │   ├── linear1 (d_model -> d_ff)")
    print("│       │   │   ├── activation (GELU)")
    print("│       │   │   └── linear2 (d_ff -> d_model)")
    print("│       │   ├── norm1 (LayerNorm)")
    print("│       │   └── norm2 (LayerNorm)")
    print("│       └── layer[1] (BertEncoderLayer)")
    print("│           └── [同样的结构]")
    print("└── pooler")
    print("    ├── linear (d_model -> d_model)")
    print("    └── activation (Tanh)")
    
    # 创建预训练BERT模型
    pretraining_model = BertForPreTraining(config)
    
    print(f"\n🎯 预训练BERT模型结构:")
    print("BertForPreTraining")
    print("├── bert (BertModel)")
    print("│   └── [上面的完整结构]")
    print("├── cls (BertOnlyMLMHead)")
    print("│   ├── dense (d_model -> d_model)")
    print("│   ├── activation (GELU)")
    print("│   ├── layer_norm")
    print("│   └── decoder (d_model -> vocab_size)")
    print("└── nsp (BertOnlyNSPHead)")
    print("    └── seq_relationship (d_model -> 2)")


def demo_data_flow():
    """演示BERT的数据流"""
    
    print("\n\n📊 BERT数据流演示")
    print("="*60)
    
    # 创建小模型用于演示
    config = BertConfig(vocab_size=100, d_model=64, num_layers=2, num_heads=4, d_ff=256)
    model = BertModel(config)
    
    # 创建输入
    batch_size, seq_len = 2, 8
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.zeros_like(input_ids)
    
    print(f"📥 输入数据:")
    print(f"  input_ids: {input_ids.shape} = {input_ids.tolist()}")
    print(f"  token_type_ids: {token_type_ids.shape}")
    
    # 逐步跟踪数据流
    print(f"\n🔄 数据流跟踪:")
    
    # 1. 嵌入层
    with torch.no_grad():
        embedding_output = model.embeddings(input_ids, token_type_ids)
        print(f"  1. 嵌入层输出: {embedding_output.shape}")
        
        # 2. 编码器第一层
        layer_output = embedding_output
        for i, layer in enumerate(model.encoder.layers):
            layer_output = layer(layer_output, None)
            print(f"  2.{i+1} 编码器层{i+1}输出: {layer_output.shape}")
        
        # 3. 池化层
        pooler_output = model.pooler_activation(model.pooler(layer_output[:, 0]))
        print(f"  3. 池化输出: {pooler_output.shape}")
        
        print(f"\n📤 最终输出:")
        print(f"  last_hidden_state: {layer_output.shape}")
        print(f"  pooler_output: {pooler_output.shape}")


def demo_model_components():
    """演示各个模型组件的关系"""
    
    print("\n\n🧩 模型组件关系解析")
    print("="*60)
    
    config = BertConfig(vocab_size=100, d_model=64, num_layers=2, num_heads=4, d_ff=256)
    
    # 1. 基础BERT模型
    print("1️⃣ 基础BERT模型 (BertModel):")
    print("   用途: 文本编码，输出隐藏状态")
    print("   输入: token_ids, token_type_ids, attention_mask")
    print("   输出: last_hidden_state, pooler_output")
    
    # 2. 预训练BERT模型
    print("\n2️⃣ 预训练BERT模型 (BertForPreTraining):")
    print("   用途: MLM和NSP预训练任务")
    print("   组成: BertModel + MLM头 + NSP头")
    print("   输入: 基础输入 + labels + next_sentence_label")
    print("   输出: prediction_scores, seq_relationship_scores")
    
    # 3. 各个任务头
    print("\n3️⃣ 任务头:")
    print("   BertOnlyMLMHead: 掩码语言模型任务")
    print("     - 输入: 编码器隐藏状态")
    print("     - 输出: 词汇表大小的预测分数")
    print("   BertOnlyNSPHead: 下一句预测任务")
    print("     - 输入: CLS token的池化输出")
    print("     - 输出: 2分类分数")
    
    # 4. 实际使用场景
    print("\n4️⃣ 实际使用场景:")
    print("   预训练阶段: 使用BertForPreTraining")
    print("   微调阶段: 使用BertModel + 自定义任务头")
    print("   推理阶段: 使用BertModel获取文本表示")


def demo_layer_breakdown():
    """演示编码器层的详细结构"""
    
    print("\n\n🔬 编码器层详细结构")
    print("="*60)
    
    config = BertConfig(vocab_size=100, d_model=64, num_layers=1, num_heads=4, d_ff=256)
    model = BertModel(config)
    
    # 获取第一个编码器层
    encoder_layer = model.encoder.layers[0]
    
    print("📋 BertEncoderLayer组件:")
    print(f"  self_attention: {type(encoder_layer.self_attention).__name__}")
    print(f"  feed_forward: {type(encoder_layer.feed_forward).__name__}")
    print(f"  norm1: {type(encoder_layer.norm1).__name__}")
    print(f"  norm2: {type(encoder_layer.norm2).__name__}")
    
    print(f"\n🔍 自注意力组件:")
    attention = encoder_layer.self_attention
    print(f"  q_linear: {attention.q_linear}")
    print(f"  k_linear: {attention.k_linear}")
    print(f"  v_linear: {attention.v_linear}")
    print(f"  out_linear: {attention.out_linear}")
    
    print(f"\n⚡ 前馈网络组件:")
    ffn = encoder_layer.feed_forward
    print(f"  linear1: {ffn.linear1}")
    print(f"  activation: {ffn.activation}")
    print(f"  linear2: {ffn.linear2}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    attention_params = sum(p.numel() for p in attention.parameters())
    ffn_params = sum(p.numel() for p in ffn.parameters())
    
    print(f"\n📊 参数量分布:")
    print(f"  总参数量: {total_params:,}")
    print(f"  注意力参数: {attention_params:,} ({attention_params/total_params*100:.1f}%)")
    print(f"  前馈网络参数: {ffn_params:,} ({ffn_params/total_params*100:.1f}%)")


def demo_bert_vs_other_models():
    """对比BERT与其他模型结构"""
    
    print("\n\n🆚 BERT vs 其他模型结构")
    print("="*60)
    
    print("📊 模型结构对比:")
    
    models = [
        ("BERT", "编码器", "双向注意力", "理解任务", "MLM + NSP"),
        ("GPT", "解码器", "单向注意力", "生成任务", "语言建模"),
        ("T5", "编码器+解码器", "双向+单向", "序列到序列", "文本到文本"),
        ("Transformer", "编码器+解码器", "双向+单向", "机器翻译", "翻译任务"),
    ]
    
    print(f"{'模型':<12} {'架构':<12} {'注意力':<12} {'任务类型':<12} {'预训练任务'}")
    print("-" * 70)
    for model, arch, attention, task, pretrain in models:
        print(f"{model:<12} {arch:<12} {attention:<12} {task:<12} {pretrain}")
    
    print(f"\n🎯 BERT的独特之处:")
    print("  1. 只使用编码器，不使用解码器")
    print("  2. 双向注意力，可以看到前后文")
    print("  3. 专门为理解任务设计")
    print("  4. 两个预训练任务：MLM + NSP")
    print("  5. 可以用于各种下游任务")


def main():
    """主函数"""
    print("🎓 BERT架构完整解析")
    
    visualize_bert_architecture()
    demo_data_flow()
    demo_model_components()
    demo_layer_breakdown()
    demo_bert_vs_other_models()
    
    print("\n\n🎉 总结:")
    print("BERT结构层次:")
    print("✅ 顶层: BertForPreTraining (预训练) / BertModel (基础)")
    print("✅ 中层: BertEncoder (编码器堆叠)")
    print("✅ 底层: BertEncoderLayer (编码器层)")
    print("✅ 组件: 注意力机制 + 前馈网络")
    print("✅ 基础: 嵌入层 + 位置编码")
    
    print("\n💡 关键理解:")
    print("- BERT结构是分层的，每层都有特定作用")
    print("- 从简单组件到复杂模型，层层组装")
    print("- 预训练模型 = 基础模型 + 任务头")
    print("- 微调时只需要基础模型 + 新任务头")


if __name__ == "__main__":
    main()
