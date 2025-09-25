"""
逐步调试脚本 - 让你可以逐步测试每个组件
"""

import torch
import torch.nn as nn
from transformer.utils import CopyTaskConfig, CopyTaskDataset, pad_batch, PAD, SOS, EOS
from torch.utils.data import DataLoader

def test_position_encoding():
    print("=" * 50)
    print("测试位置编码")
    print("=" * 50)
    
    from transformer.position_encoding import SinusoidalPositionalEncoding
    
    # 创建位置编码
    pe = SinusoidalPositionalEncoding(d_model=8, max_len=10)
    
    # 测试输入
    x = torch.zeros(2, 5, 8)  # (batch, seq_len, d_model)
    print(f"输入形状: {x.shape}")
    
    # 前向传播
    try:
        output = pe(x)
        print(f"输出形状: {output.shape}")
        print("位置编码测试成功！")
        return True
    except Exception as e:
        print(f"位置编码测试失败: {e}")
        return False

def test_attention():
    print("\n" + "=" * 50)
    print("测试注意力机制")
    print("=" * 50)
    
    from transformer.attention import ScaledDotProductAttention, MultiHeadAttention
    
    # 测试缩放点积注意力
    print("测试缩放点积注意力...")
    try:
        attn = ScaledDotProductAttention(dropout=0.1)
        q = torch.randn(2, 2, 4, 8)  # (batch, heads, seq, head_dim)
        k = torch.randn(2, 2, 4, 8)
        v = torch.randn(2, 2, 4, 8)
        
        output, attn_weights = attn(q, k, v)
        print(f"输出形状: {output.shape}")
        print(f"注意力权重形状: {attn_weights.shape}")
        print("缩放点积注意力测试成功！")
    except Exception as e:
        print(f"缩放点积注意力测试失败: {e}")
        return False
    
    # 测试多头注意力
    print("\n测试多头注意力...")
    try:
        mha = MultiHeadAttention(d_model=32, num_heads=4, dropout=0.1)
        x = torch.randn(2, 5, 32)  # (batch, seq, d_model)
        
        output, attn_weights = mha(x, x)
        print(f"输出形状: {output.shape}")
        print(f"注意力权重形状: {attn_weights.shape}")
        print("多头注意力测试成功！")
        return True
    except Exception as e:
        print(f"多头注意力测试失败: {e}")
        return False

def test_feed_forward():
    print("\n" + "=" * 50)
    print("测试前馈网络")
    print("=" * 50)
    
    from transformer.feed_forward import PositionwiseFeedForward
    
    try:
        ffn = PositionwiseFeedForward(d_model=32, d_ff=64, dropout=0.1)
        x = torch.randn(2, 5, 32)  # (batch, seq, d_model)
        
        output = ffn(x)
        print(f"输出形状: {output.shape}")
        print("前馈网络测试成功！")
        return True
    except Exception as e:
        print(f"前馈网络测试失败: {e}")
        return False

def test_encoder():
    print("\n" + "=" * 50)
    print("测试编码器")
    print("=" * 50)
    
    from transformer.encoder import Encoder
    
    try:
        encoder = Encoder(vocab_size=16, d_model=32, num_layers=1, num_heads=2, d_ff=64)
        src = torch.randint(3, 16, (2, 5))  # (batch, seq)
        
        output = encoder(src)
        print(f"输出形状: {output.shape}")
        print("编码器测试成功！")
        return True
    except Exception as e:
        print(f"编码器测试失败: {e}")
        return False

def test_decoder():
    print("\n" + "=" * 50)
    print("测试解码器")
    print("=" * 50)
    
    from transformer.decoder import Decoder
    
    try:
        decoder = Decoder(vocab_size=16, d_model=32, num_layers=1, num_heads=2, d_ff=64)
        tgt = torch.randint(3, 16, (2, 4))  # (batch, seq)
        memory = torch.randn(2, 5, 32)  # (batch, src_seq, d_model)
        
        output = decoder(tgt, memory)
        print(f"输出形状: {output.shape}")
        print("解码器测试成功！")
        return True
    except Exception as e:
        print(f"解码器测试失败: {e}")
        return False

def test_data_pipeline():
    print("\n" + "=" * 50)
    print("测试数据管道")
    print("=" * 50)
    
    try:
        # 创建数据集
        cfg = CopyTaskConfig(vocab_size=16, dataset_size=20)
        dataset = CopyTaskDataset(cfg, split='train')
        
        # 创建数据加载器
        dataloader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=pad_batch)
        
        # 测试一个批次
        batch = next(iter(dataloader))
        src, tgt_in, tgt_out = batch
        
        print(f"批次形状 - src: {src.shape}, tgt_in: {tgt_in.shape}, tgt_out: {tgt_out.shape}")
        print(f"第一个样本 - src: {src[0].tolist()}")
        print("数据管道测试成功！")
        return True
    except Exception as e:
        print(f"数据管道测试失败: {e}")
        return False

def main():
    print("Transformer 组件逐步调试")
    print("=" * 60)
    
    tests = [
        ("位置编码", test_position_encoding),
        ("注意力机制", test_attention),
        ("前馈网络", test_feed_forward),
        ("编码器", test_encoder),
        ("解码器", test_decoder),
        ("数据管道", test_data_pipeline),
    ]
    
    results = {}
    for name, test_func in tests:
        print(f"\n正在测试: {name}")
        try:
            results[name] = test_func()
        except Exception as e:
            print(f"{name} 测试出错: {e}")
            results[name] = False
    
    print("\n" + "=" * 60)
    print("测试结果总结:")
    print("=" * 60)
    for name, success in results.items():
        status = "✅ 成功" if success else "❌ 失败"
        print(f"{name}: {status}")
    
    success_count = sum(results.values())
    total_count = len(results)
    print(f"\n总体结果: {success_count}/{total_count} 个组件测试通过")

if __name__ == '__main__':
    main()
