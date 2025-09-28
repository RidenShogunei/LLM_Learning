"""
BERT工具函数（学习用骨架）

目标：
- 提供数据处理工具函数
- 提供模型相关工具函数
- 提供训练相关工具函数

主要功能：
- 文本预处理和tokenization
- 数据增强和掩码生成
- 模型评估指标计算
- 可视化工具
"""

from typing import List, Dict, Tuple, Optional, Any
import torch
import numpy as np
import random
import math
from collections import Counter


class BertTokenizer:
    """简化的BERT分词器
    
    用于演示目的，实际使用时建议使用transformers库的tokenizer
    """
    
    def __init__(
        self,
        vocab: List[str],
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        cls_token: str = "[CLS]",
        mask_token: str = "[MASK]",
    ):
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.token_to_id = {token: idx for idx, token in enumerate(vocab)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        
        # 特殊token
        self.unk_token = unk_token
        self.sep_token = sep_token
        self.pad_token = pad_token
        self.cls_token = cls_token
        self.mask_token = mask_token
        
        # 特殊token ID
        self.unk_token_id = self.token_to_id.get(unk_token, 0)
        self.sep_token_id = self.token_to_id.get(sep_token, 1)
        self.pad_token_id = self.token_to_id.get(pad_token, 2)
        self.cls_token_id = self.token_to_id.get(cls_token, 3)
        self.mask_token_id = self.token_to_id.get(mask_token, 4)
        
    def tokenize(self, text: str) -> List[str]:
        """简单的分词（按空格分割）
        
        Args:
            text: 输入文本
            
        Returns:
            分词结果
        """
        # TODO: 实现简单分词
        # 实际BERT使用WordPiece分词，这里简化处理
        
        return text.lower().split()
        
    def encode(
        self,
        text: str,
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
    ) -> Dict[str, List[int]]:
        """编码文本
        
        Args:
            text: 输入文本
            max_length: 最大长度
            padding: 是否填充
            truncation: 是否截断
            
        Returns:
            编码结果字典
        """
        # TODO: 实现文本编码
        # 1. 分词
        # 2. 转换为ID
        # 3. 添加特殊token
        # 4. 截断和填充
        
        # 分词
        tokens = self.tokenize(text)
        
        # 转换为ID
        token_ids = []
        for token in tokens:
            token_id = self.token_to_id.get(token, self.unk_token_id)
            token_ids.append(token_id)
            
        # 添加特殊token [CLS] ... [SEP]
        token_ids = [self.cls_token_id] + token_ids + [self.sep_token_id]
        
        # 截断
        if truncation and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            
        # 填充
        if padding and len(token_ids) < max_length:
            token_ids.extend([self.pad_token_id] * (max_length - len(token_ids)))
            
        return {
            "input_ids": token_ids,
            "attention_mask": [1 if token_id != self.pad_token_id else 0 for token_id in token_ids],
            "token_type_ids": [0] * len(token_ids),  # 单句，全为0
        }
        
    def encode_pair(
        self,
        text_a: str,
        text_b: str,
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
    ) -> Dict[str, List[int]]:
        """编码句子对（用于NSP任务）
        
        Args:
            text_a: 第一个句子
            text_b: 第二个句子
            max_length: 最大长度
            padding: 是否填充
            truncation: 是否截断
            
        Returns:
            编码结果字典
        """
        # TODO: 实现句子对编码
        # 1. 分别分词
        # 2. 添加特殊token
        # 3. 生成token_type_ids
        
        # 分词
        tokens_a = self.tokenize(text_a)
        tokens_b = self.tokenize(text_b)
        
        # 转换为ID
        token_ids_a = [self.token_to_id.get(token, self.unk_token_id) for token in tokens_a]
        token_ids_b = [self.token_to_id.get(token, self.unk_token_id) for token in tokens_b]
        
        # 组合：[CLS] A [SEP] B [SEP]
        token_ids = [self.cls_token_id] + token_ids_a + [self.sep_token_id] + token_ids_b + [self.sep_token_id]
        
        # 生成token_type_ids：A部分为0，B部分为1
        token_type_ids = [0] * (len(token_ids_a) + 2) + [1] * (len(token_ids_b) + 1)
        
        # 截断
        if truncation and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
            token_type_ids = token_type_ids[:max_length]
            
        # 填充
        if padding and len(token_ids) < max_length:
            pad_length = max_length - len(token_ids)
            token_ids.extend([self.pad_token_id] * pad_length)
            token_type_ids.extend([0] * pad_length)
            
        return {
            "input_ids": token_ids,
            "attention_mask": [1 if token_id != self.pad_token_id else 0 for token_id in token_ids],
            "token_type_ids": token_type_ids,
        }


def create_mlm_labels(
    input_ids: torch.Tensor,
    mask_indices: torch.Tensor,
    tokenizer: BertTokenizer,
    vocab_size: int,
) -> torch.Tensor:
    """创建MLM标签
    
    Args:
        input_ids: 输入token ID [batch_size, seq_len]
        mask_indices: 掩码位置 [batch_size, seq_len]
        tokenizer: 分词器
        vocab_size: 词汇表大小
        
    Returns:
        MLM标签 [batch_size, seq_len]
    """
    # TODO: 实现MLM标签创建
    # 1. 创建标签张量（初始化为-100）
    # 2. 在掩码位置设置真实标签
    
    labels = torch.full_like(input_ids, -100)  # -100表示不计算损失
    
    # 在掩码位置设置真实标签
    labels[mask_indices] = input_ids[mask_indices]
    
    return labels


def create_attention_mask_from_input_ids(
    input_ids: torch.Tensor,
    pad_token_id: int = 0,
) -> torch.Tensor:
    """从input_ids创建注意力掩码
    
    Args:
        input_ids: 输入token ID [batch_size, seq_len]
        pad_token_id: 填充token ID
        
    Returns:
        注意力掩码 [batch_size, 1, 1, seq_len]
    """
    # TODO: 实现注意力掩码创建
    
    mask = (input_ids != pad_token_id).unsqueeze(1).unsqueeze(2)
    return mask.to(input_ids.dtype)


def compute_mlm_accuracy(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """计算MLM准确率
    
    Args:
        predictions: 预测结果 [batch_size, seq_len, vocab_size]
        labels: 真实标签 [batch_size, seq_len]
        mask: 掩码位置 [batch_size, seq_len]
        
    Returns:
        准确率
    """
    # TODO: 实现MLM准确率计算
    
    # 获取预测的token ID
    predicted_ids = torch.argmax(predictions, dim=-1)
    
    # 只在掩码位置计算准确率
    correct = (predicted_ids == labels) & mask
    total = mask.sum().item()
    
    if total == 0:
        return 0.0
        
    accuracy = correct.sum().item() / total
    return accuracy


def compute_nsp_accuracy(
    predictions: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """计算NSP准确率
    
    Args:
        predictions: 预测结果 [batch_size, 2]
        labels: 真实标签 [batch_size]
        
    Returns:
        准确率
    """
    # TODO: 实现NSP准确率计算
    
    predicted_labels = torch.argmax(predictions, dim=-1)
    correct = (predicted_labels == labels).sum().item()
    total = labels.size(0)
    
    return correct / total


def mask_tokens_for_mlm(
    input_ids: torch.Tensor,
    tokenizer: BertTokenizer,
    mlm_probability: float = 0.15,
    mask_token_id: int = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """为MLM任务掩码tokens
    
    Args:
        input_ids: 输入token ID [batch_size, seq_len]
        tokenizer: 分词器
        mlm_probability: 掩码概率
        mask_token_id: 掩码token ID
        
    Returns:
        masked_input_ids: 掩码后的输入 [batch_size, seq_len]
        mask_indices: 掩码位置 [batch_size, seq_len]
    """
    # TODO: 实现MLM掩码
    # 1. 随机选择15%的tokens
    # 2. 其中80%替换为[MASK]，10%替换为随机token，10%保持不变
    # 3. 返回掩码后的输入和掩码位置
    
    if mask_token_id is None:
        mask_token_id = tokenizer.mask_token_id
        
    masked_input_ids = input_ids.clone()
    mask_indices = torch.zeros_like(input_ids, dtype=torch.bool)
    
    # 避免掩码特殊tokens
    special_tokens = [
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.pad_token_id,
    ]
    
    # 找到可以掩码的位置
    candidate_indices = torch.ones_like(input_ids, dtype=torch.bool)
    for special_token_id in special_tokens:
        candidate_indices &= (input_ids != special_token_id)
    
    # 随机选择15%的tokens进行掩码
    probabilities = torch.full_like(input_ids, dtype=torch.float, fill_value=mlm_probability)
    probabilities = probabilities * candidate_indices.float()
    
    # 生成掩码位置
    mask_indices = torch.bernoulli(probabilities).bool()
    
    # 应用掩码策略
    masked_input_ids[mask_indices] = mask_token_id
    
    return masked_input_ids, mask_indices


def set_seed(seed: int = 42):
    """设置随机种子
    
    Args:
        seed: 随机种子
    """
    # TODO: 实现随机种子设置
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def format_time(seconds: float) -> str:
    """格式化时间
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串
    """
    # TODO: 实现时间格式化
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes:02d}:{seconds:02d}"
