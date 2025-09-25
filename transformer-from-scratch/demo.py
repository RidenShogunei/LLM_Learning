"""Demo 入口（学习用骨架）

目标：拼装数据、模型与训练器，跑通最小训练。

请按步骤完成各模块后，再回到此文件实现：
- 构建数据集与 DataLoader
- 初始化 Transformer 与 Trainer
- 训练 N 个 epoch 并评估
- 从验证集中取样，调用 greedy_decode 做定性检查
"""

import argparse
import torch
from torch.utils.data import DataLoader, random_split
from transformer.model import Transformer
from transformer.trainer import Trainer
from transformer.utils import PAD, SOS, EOS
from transformer.utils import CopyTaskDataset, CopyTaskConfig, pad_batch

def main():
    print("=" * 60)
    print("Transformer 调试演示")
    print("=" * 60)
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--layers', type=int, default=1)
    parser.add_argument('--heads', type=int, default=2)
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.1)
    args = parser.parse_args()

    print(f"[配置] 设备: {args.device}")
    print(f"[配置] 模型参数: d_model={args.d_model}, layers={args.layers}, heads={args.heads}")
    print(f"[配置] 训练参数: epochs={args.epochs}, batch_size={args.batch_size}")
    print()

    device = torch.device(args.device)

    # 创建数据集
    print("[步骤1] 创建数据集")
    cfg = CopyTaskConfig(vocab_size=16, dataset_size=100)  # 小数据集用于调试
    dataset = CopyTaskDataset(cfg, split='train')
    
    # 分割训练/验证集
    train_size = int(len(dataset) * 0.8)
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    print(f"[数据集] 训练集: {len(train_ds)}, 验证集: {len(val_ds)}")
    print()

    # 创建数据加载器
    print("[步骤2] 创建数据加载器")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=pad_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=pad_batch)
    print()

    # 创建模型
    print("[步骤3] 创建模型")
    model = Transformer(
        vocab_size=cfg.vocab_size,
        d_model=args.d_model,
        num_layers=args.layers,
        num_heads=args.heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    print(f"[模型] 参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # 创建训练器
    print("[步骤4] 创建训练器")
    trainer = Trainer(model, pad_idx=PAD, lr=1e-3, device=device)
    print()

    # 测试一个批次
    print("[步骤5] 测试前向传播")
    batch = next(iter(train_loader))
    src, tgt_in, tgt_out = [x.to(device) for x in batch]
    print(f"[测试] 批次形状 - src: {src.shape}, tgt_in: {tgt_in.shape}, tgt_out: {tgt_out.shape}")
    print(f"[测试] 第一个样本 - src: {src[0].tolist()}, tgt_in: {tgt_in[0].tolist()}")
    
    try:
        logits, info = model(src, tgt_in, PAD)
        print(f"[测试] 模型输出形状: {logits.shape}")
        print(f"[测试] 前向传播成功！")
    except Exception as e:
        print(f"[错误] 前向传播失败: {e}")
        return
    print()

    # 训练循环
    print("[步骤6] 开始训练")
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        try:
            train_loss = trainer.train_epoch(train_loader)
            val_loss = trainer.evaluate(val_loader)
            print(f"训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}")
        except Exception as e:
            print(f"[错误] 训练失败: {e}")
            break
        print()

    print("调试演示完成！")

if __name__ == '__main__':
    main()