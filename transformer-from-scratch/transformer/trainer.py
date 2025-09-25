"""训练器（学习用骨架）

目标：实现基本训练循环、验证与贪心解码。
"""

from typing import Optional
import torch
from torch import nn, optim
from torch.utils.data import DataLoader


class Trainer:
    def __init__(self, model: nn.Module, pad_idx: int, lr: float = 3e-4, device: Optional[torch.device] = None):
        # TODO: 初始化损失（ignore_index=pad）、优化器（AdamW）、设备
        self.model = model
        self.pad_idx = pad_idx
        self.loss = nn.CrossEntropyLoss(ignore_index=pad_idx)
        self.optimizer = optim.AdamW(model.parameters(), lr=lr)
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train_epoch(self, dataloader: DataLoader):
        # TODO: 训练一个 epoch，返回平均 loss
        self.model.train()
        total_loss = 0
        for batch in dataloader:
            src, tgt_in, tgt_out = batch
            src, tgt_in, tgt_out = src.to(self.device), tgt_in.to(self.device), tgt_out.to(self.device)
            logits, _ = self.model(src, tgt_in, self.pad_idx)
            loss = self.loss(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader):
        # TODO: 验证集评估，返回平均 loss
        self.model.eval()
        total_loss = 0
        for batch in dataloader:
            src, tgt_in, tgt_out = batch
            src, tgt_in, tgt_out = src.to(self.device), tgt_in.to(self.device), tgt_out.to(self.device)
            logits, _ = self.model(src, tgt_in, self.pad_idx)
            loss = self.loss(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
            total_loss += loss.item()
        return total_loss / len(dataloader)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, max_len: int, sos_idx: int, eos_idx: int):
        # TODO: 自回归生成，直到 EOS 或达到 max_len
        self.model.eval()
        src = src.to(self.device)
        batch_size = src.size(0)
        tgt = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=self.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        for _ in range(max_len):
            logits, _ = self.model(src, tgt, self.pad_idx)  # (b, L, V)
            next_token_logits = logits[:, -1, :]  # (b, V)
            next_tokens = torch.argmax(next_token_logits, dim=-1)  # (b)
            tgt = torch.cat([tgt, next_tokens.unsqueeze(1)], dim=1)
            finished |= (next_tokens == eos_idx)
            if torch.all(finished):
                break
        return tgt


