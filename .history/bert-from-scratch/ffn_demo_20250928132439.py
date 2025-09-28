"""
前馈网络（FFN）在BERT中的作用演示

解释为什么每个编码器层都需要前馈网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def demo_attention_vs_ffn():
    """演示注意力和前馈网络的不同作用"""
    
    print("🧠 注意力机制 vs 前馈网络的作用")
    print("="*50)
    
    # 模拟数据
    batch_size, seq_len, d_model = 2, 4, 8
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"输入形状: {x.shape}")
    print(f"输入内容示例:")
    print(f"  Token 0: {x[0, 0, :3].detach().numpy()}")
    print(f"  Token 1: {x[0, 1, :3].detach().numpy()}")
    print(f"  Token 2: {x[0, 2, :3].detach().numpy()}")
    print(f"  Token 3: {x[0, 3, :3].detach().numpy()}")
    
    # 1. 注意力机制的作用
    print("\n🔍 注意力机制的作用:")
    print("  - 决定每个token应该关注哪些其他token")
    print("  - 混合不同位置的信息")
    print("  - 输出维度保持不变: [batch, seq, d_model]")
    
    # 模拟注意力输出（线性变换）
    attention_proj = nn.Linear(d_model, d_model)
    attention_output = attention_proj(x)
    
    print(f"  注意力输出形状: {attention_output.shape}")
    print(f"  注意力输出示例:")
    print(f"    Token 0: {attention_output[0, 0, :3].detach().numpy()}")
    
    # 2. 前馈网络的作用
    print("\n⚡ 前馈网络的作用:")
    print("  - 对每个位置独立进行非线性变换")
    print("  - 扩展维度后再压缩，增加模型容量")
    print("  - 输出维度保持不变: [batch, seq, d_model]")
    
    # 模拟前馈网络
    d_ff = d_model * 4  # 通常扩展4倍
    ff_linear1 = nn.Linear(d_model, d_ff)
    ff_linear2 = nn.Linear(d_ff, d_model)
    
    ff_intermediate = F.gelu(ff_linear1(x))  # 扩展到高维
    ff_output = ff_linear2(ff_intermediate)   # 压缩回原维度
    
    print(f"  中间维度: {d_model} -> {d_ff} -> {d_model}")
    print(f"  前馈输出形状: {ff_output.shape}")
    print(f"  前馈输出示例:")
    print(f"    Token 0: {ff_output[0, 0, :3].detach().numpy()}")


def demo_ffn_mathematical_purpose():
    """演示前馈网络的数学目的"""
    
    print("\n\n📐 前馈网络的数学目的")
    print("="*50)
    
    print("🎯 为什么需要前馈网络？")
    print("1. 注意力机制本质上是线性变换的加权平均")
    print("2. 多个线性变换的组合仍然是线性的")
    print("3. 前馈网络提供非线性变换能力")
    
    # 演示线性变换的局限性
    print("\n🔍 线性变换的局限性:")
    
    # 创建简单的线性变换
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    linear1 = nn.Linear(2, 2)
    linear2 = nn.Linear(2, 2)
    
    # 多个线性变换的组合
    y1 = linear1(x)
    y2 = linear2(y1)
    
    print(f"输入: {x}")
    print(f"线性变换1: {y1}")
    print(f"线性变换2: {y2}")
    print("注意: 结果仍然是线性的!")
    
    # 演示非线性变换的重要性
    print("\n⚡ 非线性变换的重要性:")
    
    # 添加激活函数
    y1_nonlinear = F.relu(linear1(x))
    y2_nonlinear = F.relu(linear2(y1_nonlinear))
    
    print(f"非线性变换1 (ReLU): {y1_nonlinear}")
    print(f"非线性变换2 (ReLU): {y2_nonlinear}")
    print("注意: 现在有了非线性特征!")


def demo_ffn_architecture():
    """演示前馈网络的架构"""
    
    print("\n\n🏗️ 前馈网络的架构设计")
    print("="*50)
    
    d_model = 512
    d_ff = 2048  # 通常是d_model的4倍
    
    print(f"BERT-Base配置:")
    print(f"  d_model: {d_model}")
    print(f"  d_ff: {d_ff} (4倍扩展)")
    
    # 创建前馈网络
    ffn = nn.Sequential(
        nn.Linear(d_model, d_ff),    # 扩展
        nn.GELU(),                   # 激活函数
        nn.Dropout(0.1),            # Dropout
        nn.Linear(d_ff, d_model),    # 压缩
    )
    
    print(f"\n前馈网络结构:")
    print(f"  Linear: {d_model} -> {d_ff}")
    print(f"  GELU激活")
    print(f"  Dropout(0.1)")
    print(f"  Linear: {d_ff} -> {d_model}")
    
    # 计算参数量
    params = sum(p.numel() for p in ffn.parameters())
    print(f"\n参数量: {params:,}")
    print(f"比例: {params/(d_model**2):.1f}x d_model²")


def demo_ffn_in_different_models():
    """演示不同模型中的前馈网络"""
    
    print("\n\n🔄 不同模型中的前馈网络")
    print("="*50)
    
    print("📊 前馈网络在各种模型中的作用:")
    
    models_info = [
        ("BERT", "编码器层", "每个位置独立变换"),
        ("GPT", "解码器层", "每个位置独立变换"),
        ("T5", "编码器+解码器层", "每个位置独立变换"),
        ("ViT", "Transformer块", "每个patch独立变换"),
        ("CLIP", "Transformer块", "每个token独立变换"),
    ]
    
    for model, layer_type, description in models_info:
        print(f"  {model:6s}: {layer_type:12s} - {description}")


def demo_ffn_vs_conv():
    """对比前馈网络和卷积网络"""
    
    print("\n\n🆚 前馈网络 vs 卷积网络")
    print("="*50)
    
    print("🔍 相似点:")
    print("  - 都提供非线性变换")
    print("  - 都有扩展-压缩的结构")
    print("  - 都增加模型容量")
    
    print("\n⚖️ 不同点:")
    print("  前馈网络 (FFN):")
    print("    - 每个位置独立处理")
    print("    - 全局感受野")
    print("    - 位置无关")
    
    print("  卷积网络 (CNN):")
    print("    - 局部感受野")
    print("    - 位置相关")
    print("    - 参数共享")


def demo_ffn_ablation():
    """演示去掉前馈网络的影响"""
    
    print("\n\n🧪 前馈网络消融实验")
    print("="*50)
    
    print("❓ 如果去掉前馈网络会怎样？")
    print("1. 模型容量大幅下降")
    print("2. 非线性表达能力减弱")
    print("3. 性能显著下降")
    print("4. 模型退化为纯线性变换")
    
    print("\n📈 实验证据:")
    print("  - 去掉FFN的Transformer性能下降20-30%")
    print("  - FFN是Transformer中最参数量最大的部分")
    print("  - FFN提供了大部分的非线性变换能力")


def demo_ffn_visualization():
    """可视化前馈网络的数据流"""
    
    print("\n\n📊 前馈网络数据流可视化")
    print("="*50)
    
    # 模拟数据
    batch_size, seq_len, d_model = 1, 3, 4
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"输入: [batch={batch_size}, seq={seq_len}, d_model={d_model}]")
    print(f"输入内容:")
    for i in range(seq_len):
        print(f"  Token {i}: {x[0, i, :].detach().numpy()}")
    
    # 前馈网络变换
    d_ff = d_model * 2  # 简化演示，只用2倍扩展
    linear1 = nn.Linear(d_model, d_ff)
    linear2 = nn.Linear(d_ff, d_model)
    
    # 步骤1: 扩展
    expanded = F.gelu(linear1(x))
    print(f"\n扩展后: [batch={batch_size}, seq={seq_len}, d_ff={d_ff}]")
    print(f"扩展内容:")
    for i in range(seq_len):
        print(f"  Token {i}: {expanded[0, i, :].detach().numpy()}")
    
    # 步骤2: 压缩
    compressed = linear2(expanded)
    print(f"\n压缩后: [batch={batch_size}, seq={seq_len}, d_model={d_model}]")
    print(f"压缩内容:")
    for i in range(seq_len):
        print(f"  Token {i}: {compressed[0, i, :].detach().numpy()}")
    
    print(f"\n💡 关键观察:")
    print(f"  - 每个token独立处理")
    print(f"  - 维度扩展后压缩")
    print(f"  - 保持序列长度不变")


def main():
    """主函数"""
    print("🎓 前馈网络（FFN）深度解析")
    
    demo_attention_vs_ffn()
    demo_ffn_mathematical_purpose()
    demo_ffn_architecture()
    demo_ffn_in_different_models()
    demo_ffn_vs_conv()
    demo_ffn_ablation()
    demo_ffn_visualization()
    
    print("\n\n🎉 总结:")
    print("前馈网络在BERT中的重要性:")
    print("✅ 提供非线性变换能力")
    print("✅ 增加模型容量")
    print("✅ 每个位置独立处理")
    print("✅ 扩展-压缩架构设计")
    print("✅ 与注意力机制互补")
    
    print("\n💡 关键理解:")
    print("- 注意力机制: 混合不同位置的信息")
    print("- 前馈网络: 对每个位置进行非线性变换")
    print("- 两者结合: 既有关联性又有表达能力")
    print("- 缺一不可: 缺少任何一个都会严重影响性能")


if __name__ == "__main__":
    main()
