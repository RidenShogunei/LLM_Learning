"""
测试数据生成脚本 - 验证 CopyTask 数据集
"""

import torch
from transformer.utils import CopyTaskConfig, CopyTaskDataset, pad_batch
from torch.utils.data import DataLoader

def test_data_generation():
    print("=" * 50)
    print("测试数据生成")
    print("=" * 50)
    
    # 创建配置
    cfg = CopyTaskConfig(vocab_size=16, dataset_size=20, min_len=3, max_len=8)
    print(f"配置: {cfg}")
    print()
    
    # 创建数据集
    dataset = CopyTaskDataset(cfg, split='train')
    print(f"数据集大小: {len(dataset)}")
    print()
    
    # 查看几个样本
    print("前5个样本:")
    for i in range(min(5, len(dataset))):
        src, tgt_in, tgt_out = dataset[i]
        print(f"样本 {i}:")
        print(f"  src: {src.tolist()}")
        print(f"  tgt_in: {tgt_in.tolist()}")
        print(f"  tgt_out: {tgt_out.tolist()}")
        print()
    
    # 测试批处理
    print("测试批处理:")
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=pad_batch)
    
    for i, batch in enumerate(dataloader):
        if i >= 2:  # 只显示前2个批次
            break
        src, tgt_in, tgt_out = batch
        print(f"批次 {i}:")
        print(f"  src形状: {src.shape}")
        print(f"  tgt_in形状: {tgt_in.shape}")
        print(f"  tgt_out形状: {tgt_out.shape}")
        print(f"  第一个样本 src: {src[0].tolist()}")
        print()

if __name__ == '__main__':
    test_data_generation()
