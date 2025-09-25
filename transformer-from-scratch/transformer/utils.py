"""训练/数据工具（学习用骨架）

目标：实现 CopyTask 数据集与 pad_batch。
"""

from dataclasses import dataclass
from typing import Tuple
import torch
from torch.utils.data import Dataset


PAD = 0
SOS = 1
EOS = 2


@dataclass
class CopyTaskConfig:
    vocab_size: int = 32
    min_len: int = 5
    max_len: int = 20
    dataset_size: int = 2000


class CopyTaskDataset(Dataset):
    # TODO: 按配置生成随机序列；返回 (src, tgt_in, tgt_out)
    def __init__(self, cfg: CopyTaskConfig, split: str = 'train', seed: int = 42):
        self.cfg = cfg
        self.split = split
        self.seed = seed
        self.data = self._generate_data()
        print(f"[CopyTask数据集] 生成 {len(self.data)} 个样本")
        print(f"[CopyTask数据集] 配置: vocab_size={cfg.vocab_size}, min_len={cfg.min_len}, max_len={cfg.max_len}")

    def _generate_data(self):
        import numpy as np
        rng = np.random.default_rng(self.seed if self.split == 'train' else self.seed + 1)
        data = []
        for _ in range(self.cfg.dataset_size):
            L = int(rng.integers(self.cfg.min_len, self.cfg.max_len + 1))
            seq = rng.integers(3, self.cfg.vocab_size, size=L, dtype=np.int64).tolist()
            src = [SOS] + seq + [EOS]
            tgt_in = [SOS] + seq
            tgt_out = seq + [EOS]
            data.append((
                torch.tensor(src, dtype=torch.long),
                torch.tensor(tgt_in, dtype=torch.long),
                torch.tensor(tgt_out, dtype=torch.long)
            ))
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.data[idx]


def pad_batch(batch):
    # TODO: 将变长样本 pad 到批内最大长度；使用 PAD
    print(f"[批处理] 批次大小: {len(batch)}")
    src, tgt_in, tgt_out = zip(*batch)
    print(f"[批处理] 原始长度 - src: {[x.size(0) for x in src[:3]]}, tgt_in: {[x.size(0) for x in tgt_in[:3]]}")
    
    src = torch.nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=PAD)
    tgt_in = torch.nn.utils.rnn.pad_sequence(tgt_in, batch_first=True, padding_value=PAD)
    tgt_out = torch.nn.utils.rnn.pad_sequence(tgt_out, batch_first=True, padding_value=PAD)
    
    print(f"[批处理] 填充后形状 - src: {src.shape}, tgt_in: {tgt_in.shape}, tgt_out: {tgt_out.shape}")
    print(f"[批处理] 第一个样本 src: {src[0].tolist()}")
    return src, tgt_in, tgt_out


