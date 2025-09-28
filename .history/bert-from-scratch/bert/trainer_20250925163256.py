"""
BERT训练器（学习用骨架）

目标：
- 实现BERT预训练训练器
- 实现MLM和NSP任务的损失计算
- 提供训练循环和评估功能
- 支持梯度累积和学习率调度

预训练任务：
1. MLM (Masked Language Modeling): 掩码语言模型
2. NSP (Next Sentence Prediction): 下一句预测
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torch.nn.functional as F
from .model import BertForPreTraining, BertConfig
import math


class BertTrainer:
    """BERT训练器
    
    负责BERT模型的预训练和微调
    """
    
    def __init__(
        self,
        model: BertForPreTraining,
        learning_rate: float = 5e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 10000,
        max_grad_norm: float = 1.0,
        device: str = "cpu",
    ):
        self.model = model
        self.device = device
        self.model.to(device)
        
        # TODO: 初始化训练器组件
        # 1. 优化器
        # 2. 学习率调度器
        # 3. 损失函数
        
        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-6,
        )
        
        # 学习率调度器（线性warmup + 线性衰减）
        self.scheduler = None  # 将在训练时设置
        
        # 梯度裁剪
        self.max_grad_norm = max_grad_norm
        
        # 损失函数
        self.mlm_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.nsp_loss_fn = nn.CrossEntropyLoss()
        
        # 训练状态
        self.global_step = 0
        self.train_losses = []
        
    def setup_scheduler(self, num_training_steps: int):
        """设置学习率调度器
        
        Args:
            num_training_steps: 总训练步数
        """
        # TODO: 实现学习率调度器设置
        # 使用线性warmup + 线性衰减
        
        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                return float(current_step) / float(max(1, self.warmup_steps))
            return max(
                0.0, 
                float(num_training_steps - current_step) / 
                float(max(1, num_training_steps - self.warmup_steps))
            )
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Optional[torch.Tensor] = None,
        next_sentence_label: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """计算损失
        
        Args:
            outputs: 模型输出
            labels: MLM标签
            next_sentence_label: NSP标签
            
        Returns:
            损失字典
        """
        # TODO: 实现损失计算
        # 1. 计算MLM损失
        # 2. 计算NSP损失
        # 3. 返回总损失和各项损失
        
        losses = {}
        
        # MLM损失
        if labels is not None:
            prediction_scores = outputs["prediction_scores"]
            mlm_loss = self.mlm_loss_fn(
                prediction_scores.view(-1, prediction_scores.size(-1)),
                labels.view(-1)
            )
            losses["mlm_loss"] = mlm_loss
        
        # NSP损失
        if next_sentence_label is not None:
            seq_relationship_scores = outputs["seq_relationship_scores"]
            nsp_loss = self.nsp_loss_fn(seq_relationship_scores, next_sentence_label)
            losses["nsp_loss"] = nsp_loss
            
        # 总损失
        total_loss = sum(losses.values())
        losses["total_loss"] = total_loss
        
        return losses
        
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        accumulation_steps: int = 1,
    ) -> Dict[str, float]:
        """执行一步训练
        
        Args:
            batch: 批次数据
            accumulation_steps: 梯度累积步数
            
        Returns:
            损失字典
        """
        # TODO: 实现训练步骤
        # 1. 前向传播
        # 2. 计算损失
        # 3. 反向传播
        # 4. 梯度裁剪
        # 5. 优化器步进
        # 6. 学习率调度
        
        self.model.train()
        
        # 将数据移到设备
        for key in batch:
            batch[key] = batch[key].to(self.device)
            
        # 前向传播
        outputs = self.model(
            input_ids=batch["input_ids"],
            token_type_ids=batch.get("token_type_ids"),
            attention_mask=batch.get("attention_mask"),
            labels=batch.get("labels"),
            next_sentence_label=batch.get("next_sentence_label"),
        )
        
        # 计算损失
        losses = self.compute_loss(
            outputs,
            labels=batch.get("labels"),
            next_sentence_label=batch.get("next_sentence_label"),
        )
        
        # 归一化损失（用于梯度累积）
        total_loss = losses["total_loss"] / accumulation_steps
        
        # 反向传播
        total_loss.backward()
        
        # 梯度累积
        if (self.global_step + 1) % accumulation_steps == 0:
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # 优化器步进
            self.optimizer.step()
            
            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()
                
            # 清零梯度
            self.optimizer.zero_grad()
            
        self.global_step += 1
        
        # 记录损失
        loss_dict = {k: v.item() for k, v in losses.items()}
        self.train_losses.append(loss_dict)
        
        return loss_dict
        
    def train(
        self,
        train_dataloader: DataLoader,
        num_epochs: int = 3,
        accumulation_steps: int = 1,
        eval_dataloader: Optional[DataLoader] = None,
        eval_steps: int = 1000,
        save_steps: int = 5000,
        save_dir: str = "./checkpoints",
    ):
        """训练循环
        
        Args:
            train_dataloader: 训练数据加载器
            num_epochs: 训练轮数
            accumulation_steps: 梯度累积步数
            eval_dataloader: 评估数据加载器
            eval_steps: 评估间隔步数
            save_steps: 保存间隔步数
            save_dir: 保存目录
        """
        # TODO: 实现训练循环
        # 1. 设置学习率调度器
        # 2. 训练循环
        # 3. 定期评估
        # 4. 定期保存
        
        total_steps = len(train_dataloader) * num_epochs
        self.setup_scheduler(total_steps // accumulation_steps)
        
        print(f"开始训练，总步数: {total_steps}")
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            
            for step, batch in enumerate(train_dataloader):
                loss_dict = self.train_step(batch, accumulation_steps)
                
                # 打印训练信息
                if self.global_step % 100 == 0:
                    print(f"Step {self.global_step}, Loss: {loss_dict['total_loss']:.4f}")
                    
                # 评估
                if eval_dataloader is not None and self.global_step % eval_steps == 0:
                    eval_results = self.evaluate(eval_dataloader)
                    print(f"Evaluation at step {self.global_step}: {eval_results}")
                    
                # 保存模型
                if self.global_step % save_steps == 0:
                    self.save_model(f"{save_dir}/checkpoint-{self.global_step}")
                    
    def evaluate(self, eval_dataloader: DataLoader) -> Dict[str, float]:
        """评估模型
        
        Args:
            eval_dataloader: 评估数据加载器
            
        Returns:
            评估结果
        """
        # TODO: 实现模型评估
        # 1. 设置为评估模式
        # 2. 计算评估损失
        # 3. 计算评估指标
        
        self.model.eval()
        total_loss = 0.0
        total_mlm_loss = 0.0
        total_nsp_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in eval_dataloader:
                # 将数据移到设备
                for key in batch:
                    batch[key] = batch[key].to(self.device)
                    
                # 前向传播
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    token_type_ids=batch.get("token_type_ids"),
                    attention_mask=batch.get("attention_mask"),
                    labels=batch.get("labels"),
                    next_sentence_label=batch.get("next_sentence_label"),
                )
                
                # 计算损失
                losses = self.compute_loss(
                    outputs,
                    labels=batch.get("labels"),
                    next_sentence_label=batch.get("next_sentence_label"),
                )
                
                total_loss += losses["total_loss"].item()
                total_mlm_loss += losses.get("mlm_loss", torch.tensor(0.0)).item()
                total_nsp_loss += losses.get("nsp_loss", torch.tensor(0.0)).item()
                num_batches += 1
                
        return {
            "eval_loss": total_loss / num_batches,
            "eval_mlm_loss": total_mlm_loss / num_batches,
            "eval_nsp_loss": total_nsp_loss / num_batches,
        }
        
    def save_model(self, save_path: str):
        """保存模型
        
        Args:
            save_path: 保存路径
        """
        # TODO: 实现模型保存
        # 1. 创建保存目录
        # 2. 保存模型状态
        # 3. 保存优化器状态
        # 4. 保存训练状态
        
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 保存模型
        torch.save(self.model.state_dict(), f"{save_path}/pytorch_model.bin")
        
        # 保存优化器状态
        torch.save(self.optimizer.state_dict(), f"{save_path}/optimizer.bin")
        
        # 保存训练状态
        training_state = {
            "global_step": self.global_step,
            "train_losses": self.train_losses,
        }
        torch.save(training_state, f"{save_path}/training_state.bin")
        
        print(f"模型已保存到: {save_path}")
        
    def load_model(self, load_path: str):
        """加载模型
        
        Args:
            load_path: 加载路径
        """
        # TODO: 实现模型加载
        
        # 加载模型
        self.model.load_state_dict(torch.load(f"{load_path}/pytorch_model.bin", map_location=self.device))
        
        # 加载优化器状态
        self.optimizer.load_state_dict(torch.load(f"{load_path}/optimizer.bin", map_location=self.device))
        
        # 加载训练状态
        training_state = torch.load(f"{load_path}/training_state.bin", map_location=self.device)
        self.global_step = training_state["global_step"]
        self.train_losses = training_state["train_losses"]
        
        print(f"模型已从 {load_path} 加载")
