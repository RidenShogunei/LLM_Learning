"""
基于BERT的翻译模型

使用Encoder-Decoder架构，支持中英文翻译
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class TranslationBertEncoder(nn.Module):
    """翻译模型的编码器（基于BERT）"""
    
    def __init__(self, vocab_size: int, d_model: int = 512, num_layers: int = 6, 
                 num_heads: int = 8, d_ff: int = 2048, max_len: int = 256):
        super().__init__()
        
        self.d_model = d_model
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, input_ids, attention_mask=None):
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        # 嵌入
        embeddings = self.embedding(input_ids) + self.position_embedding(position_ids)
        embeddings = self.dropout(self.layer_norm(embeddings))
        
        # 创建padding mask
        if attention_mask is None:
            src_key_padding_mask = (input_ids == 0)  # 0是PAD token
        else:
            src_key_padding_mask = ~attention_mask.bool()
        
        # Transformer编码
        encoder_output = self.transformer(
            embeddings,
            src_key_padding_mask=src_key_padding_mask
        )
        
        return encoder_output


class TranslationBertDecoder(nn.Module):
    """翻译模型的解码器"""
    
    def __init__(self, vocab_size: int, d_model: int = 512, num_layers: int = 6,
                 num_heads: int = 8, d_ff: int = 2048, max_len: int = 256):
        super().__init__()
        
        self.d_model = d_model
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
        
        # Transformer解码器
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
    def forward(self, input_ids, encoder_output, encoder_mask=None, tgt_mask=None):
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        
        # 嵌入
        embeddings = self.embedding(input_ids) + self.position_embedding(position_ids)
        embeddings = self.dropout(self.layer_norm(embeddings))
        
        # 创建padding mask
        tgt_key_padding_mask = (input_ids == 0)  # 0是PAD token
        
        # 创建因果掩码（防止看到未来信息）
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(seq_len).to(input_ids.device)
        
        # Transformer解码
        decoder_output = self.transformer(
            embeddings,
            encoder_output,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=encoder_mask
        )
        
        return decoder_output
    
    def generate_square_subsequent_mask(self, sz):
        """生成因果掩码"""
        mask = torch.triu(torch.ones(sz, sz)) == 1
        mask = mask.transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask


class TranslationBert(nn.Module):
    """完整的翻译BERT模型"""
    
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 512,
                 num_encoder_layers: int = 6, num_decoder_layers: int = 6,
                 num_heads: int = 8, d_ff: int = 2048, max_len: int = 256):
        super().__init__()
        
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        
        # 编码器和解码器
        self.encoder = TranslationBertEncoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_layers=num_encoder_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len
        )
        
        self.decoder = TranslationBertDecoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_layers=num_decoder_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            max_len=max_len
        )
        
        # 输出投影层
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(self, src_input_ids, tgt_input_ids, src_attention_mask=None, 
                tgt_attention_mask=None, labels=None):
        """
        前向传播
        
        Args:
            src_input_ids: 源语言输入 [batch_size, src_seq_len]
            tgt_input_ids: 目标语言输入 [batch_size, tgt_seq_len]
            src_attention_mask: 源语言注意力掩码
            tgt_attention_mask: 目标语言注意力掩码
            labels: 训练标签
        """
        
        # 编码器前向传播
        encoder_output = self.encoder(src_input_ids, src_attention_mask)
        
        # 解码器前向传播
        decoder_output = self.decoder(
            tgt_input_ids, 
            encoder_output, 
            encoder_mask=src_attention_mask
        )
        
        # 输出投影
        logits = self.output_projection(decoder_output)
        
        # 计算损失（如果提供了标签）
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.tgt_vocab_size),
                labels.view(-1),
                ignore_index=0  # 忽略PAD token
            )
        
        return {
            'logits': logits,
            'loss': loss,
            'encoder_output': encoder_output,
            'decoder_output': decoder_output
        }
    
    def generate(self, src_input_ids, max_length=100, sos_token_id=2, eos_token_id=3):
        """生成翻译结果"""
        self.eval()
        
        with torch.no_grad():
            batch_size = src_input_ids.size(0)
            device = src_input_ids.device
            
            # 编码源序列
            encoder_output = self.encoder(src_input_ids)
            
            # 初始化目标序列（以SOS token开始）
            tgt_input_ids = torch.full((batch_size, 1), sos_token_id, device=device)
            
            for _ in range(max_length - 1):
                # 解码
                decoder_output = self.decoder(tgt_input_ids, encoder_output)
                logits = self.output_projection(decoder_output)
                
                # 选择下一个token
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                tgt_input_ids = torch.cat([tgt_input_ids, next_token], dim=1)
                
                # 如果所有序列都以EOS结束，则停止
                if (next_token == eos_token_id).all():
                    break
            
            return tgt_input_ids


class TranslationTrainer:
    """翻译模型训练器"""
    
    def __init__(self, model, learning_rate=1e-4, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        
    def train_step(self, batch):
        """训练一步"""
        self.model.train()
        
        # 移动数据到设备
        src_input_ids = batch['chinese_input_ids'].to(self.device)
        tgt_input_ids = batch['english_input_ids'].to(self.device)
        
        # 创建标签（目标序列向右偏移一位）
        labels = tgt_input_ids[:, 1:].clone()
        tgt_input_ids = tgt_input_ids[:, :-1]
        
        # 前向传播
        outputs = self.model(src_input_ids, tgt_input_ids, labels=labels)
        loss = outputs['loss']
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, dataloader, tokenizers, max_samples=10):
        """评估模型"""
        self.model.eval()
        
        correct = 0
        total = 0
        examples = []
        
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= max_samples:
                    break
                    
                src_input_ids = batch['chinese_input_ids'].to(self.device)
                
                # 生成翻译
                generated = self.model.generate(src_input_ids)
                
                # 解码结果
                for j in range(src_input_ids.size(0)):
                    chinese_text = batch['chinese_text'][j]
                    english_text = batch['english_text'][j]
                    
                    # 解码生成的序列
                    generated_ids = generated[j].cpu().tolist()
                    try:
                        # 找到EOS token的位置
                        eos_pos = generated_ids.index(3) if 3 in generated_ids else len(generated_ids)
                        generated_ids = generated_ids[1:eos_pos]  # 去掉SOS和EOS
                        
                        # 解码
                        english_tokenizer = tokenizers['english']
                        generated_tokens = [english_tokenizer['id_to_token'][token_id] 
                                          for token_id in generated_ids if token_id not in [0, 2, 3]]
                        generated_text = ' '.join(generated_tokens)
                        
                        examples.append({
                            'chinese': chinese_text,
                            'reference': english_text,
                            'generated': generated_text
                        })
                        
                        # 简单的准确率计算（完全匹配）
                        if generated_text.lower().strip() == english_text.lower().strip():
                            correct += 1
                        total += 1
                        
                    except (KeyError, IndexError):
                        pass
        
        accuracy = correct / total if total > 0 else 0
        return accuracy, examples


def demo_translation_bert():
    """演示翻译BERT模型"""
    print("🌍 翻译BERT模型演示")
    print("="*50)
    
    # 导入数据
    from data.translation_data import create_translation_data, create_vocabularies, create_tokenizers, create_dataloader
    
    # 创建数据
    translation_pairs = create_translation_data()[:50]  # 使用前50个样本
    chinese_vocab, english_vocab, _ = create_vocabularies(translation_pairs)
    tokenizers = create_tokenizers(chinese_vocab, english_vocab)
    
    print(f"数据规模: {len(translation_pairs)} 对翻译")
    print(f"中文词汇表大小: {tokenizers['chinese']['vocab_size']}")
    print(f"英文词汇表大小: {tokenizers['english']['vocab_size']}")
    
    # 创建模型
    model = TranslationBert(
        src_vocab_size=tokenizers['chinese']['vocab_size'],
        tgt_vocab_size=tokenizers['english']['vocab_size'],
        d_model=256,  # 小模型用于演示
        num_encoder_layers=3,
        num_decoder_layers=3,
        num_heads=4,
        d_ff=1024,
        max_len=64
    )
    
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建数据加载器
    train_dataloader = create_dataloader(translation_pairs[:40], tokenizers, batch_size=4, max_length=32)
    test_dataloader = create_dataloader(translation_pairs[40:], tokenizers, batch_size=4, max_length=32)
    
    # 创建训练器
    trainer = TranslationTrainer(model, learning_rate=1e-3, device='cpu')
    
    # 训练几步
    print("\n🚀 开始训练...")
    for epoch in range(3):
        total_loss = 0
        for i, batch in enumerate(train_dataloader):
            loss = trainer.train_step(batch)
            total_loss += loss
            
            if i % 5 == 0:
                print(f"  Epoch {epoch+1}, Batch {i+1}, Loss: {loss:.4f}")
        
        avg_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch+1} 平均损失: {avg_loss:.4f}")
        
        # 评估
        accuracy, examples = trainer.evaluate(test_dataloader, tokenizers, max_samples=5)
        print(f"测试准确率: {accuracy:.2%}")
        
        # 显示一些翻译示例
        print("\n📝 翻译示例:")
        for example in examples[:3]:
            print(f"  中文: {example['chinese']}")
            print(f"  参考: {example['reference']}")
            print(f"  生成: {example['generated']}")
            print()
    
    print("🎉 翻译演示完成！")


if __name__ == "__main__":
    demo_translation_bert()
