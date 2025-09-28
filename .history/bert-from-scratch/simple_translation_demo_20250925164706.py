"""
简单的翻译演示

展示如何使用BERT风格的模型进行中英文翻译
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from data.translation_data import create_translation_data, create_vocabularies, create_tokenizers


class SimpleTranslationModel(nn.Module):
    """简化的翻译模型"""
    
    def __init__(self, chinese_vocab_size, english_vocab_size, d_model=128):
        super().__init__()
        
        # 编码器（处理中文）
        self.chinese_encoder = nn.Sequential(
            nn.Embedding(chinese_vocab_size, d_model),
            nn.LSTM(d_model, d_model, batch_first=True, bidirectional=True),
            nn.Linear(d_model * 2, d_model)  # 双向LSTM输出拼接
        )
        
        # 解码器（生成英文）
        self.english_decoder = nn.Sequential(
            nn.Embedding(english_vocab_size, d_model),
            nn.LSTM(d_model, d_model, batch_first=True),
            nn.Linear(d_model, english_vocab_size)
        )
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        
    def forward(self, chinese_ids, english_ids):
        # 编码中文
        chinese_encoded = self.chinese_encoder[0](chinese_ids)  # embedding
        chinese_encoded, _ = self.chinese_encoder[1](chinese_encoded)  # LSTM
        chinese_encoded = self.chinese_encoder[2](chinese_encoded)  # linear
        
        # 解码英文
        english_embedded = self.english_decoder[0](english_ids)
        english_encoded, _ = self.english_decoder[1](english_embedded)
        
        # 注意力机制
        attended_output, _ = self.attention(english_encoded, chinese_encoded, chinese_encoded)
        
        # 输出投影
        logits = self.english_decoder[2](attended_output)
        
        return logits


def demo_simple_translation():
    """简单翻译演示"""
    print("🌍 简单翻译演示")
    print("="*50)
    
    # 创建数据
    translation_pairs = create_translation_data()[:20]  # 只用前20个简单样本
    chinese_vocab, english_vocab, _ = create_vocabularies(translation_pairs)
    tokenizers = create_tokenizers(chinese_vocab, english_vocab)
    
    print(f"使用 {len(translation_pairs)} 对翻译数据")
    print(f"中文词汇表: {len(chinese_vocab)} 个字符")
    print(f"英文词汇表: {len(english_vocab)} 个单词")
    
    # 创建模型
    model = SimpleTranslationModel(len(chinese_vocab), len(english_vocab), d_model=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略PAD token
    
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 准备训练数据
    train_data = []
    for chinese, english in translation_pairs:
        chinese_ids = torch.tensor(tokenizers['chinese']['encode'](chinese, 20))
        english_ids = torch.tensor(tokenizers['english']['encode'](english, 20))
        train_data.append((chinese_ids, english_ids, chinese, english))
    
    # 训练
    print("\n🚀 开始训练...")
    for epoch in range(10):
        total_loss = 0
        for chinese_ids, english_ids, chinese_text, english_text in train_data:
            # 创建输入和目标
            input_ids = english_ids[:-1].unsqueeze(0)  # 去掉最后一个token作为输入
            target_ids = english_ids[1:].unsqueeze(0)  # 去掉第一个token作为目标
            
            # 前向传播
            logits = model(chinese_ids.unsqueeze(0), input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_data)
        print(f"Epoch {epoch+1:2d}, Loss: {avg_loss:.4f}")
        
        # 每2个epoch测试一次
        if (epoch + 1) % 2 == 0:
            print("\n📝 翻译测试:")
            model.eval()
            with torch.no_grad():
                for i, (chinese_ids, _, chinese_text, english_text) in enumerate(train_data[:5]):
                    # 生成翻译
                    generated_ids = generate_translation(model, chinese_ids, tokenizers['english'])
                    generated_text = decode_ids(generated_ids, tokenizers['english'])
                    
                    print(f"  {i+1}. 中文: {chinese_text}")
                    print(f"     参考: {english_text}")
                    print(f"     生成: {generated_text}")
                    print()
            model.train()
    
    print("🎉 训练完成！")


def generate_translation(model, chinese_ids, english_tokenizer, max_length=20):
    """生成翻译"""
    model.eval()
    
    # 初始化输入（SOS token）
    current_input = torch.tensor([[2]])  # SOS token
    
    generated_ids = [2]  # 从SOS开始
    
    for _ in range(max_length - 1):
        with torch.no_grad():
            logits = model(chinese_ids.unsqueeze(0), current_input)
            next_token = torch.argmax(logits[0, -1, :]).item()
            
            if next_token == 3:  # EOS token
                break
                
            generated_ids.append(next_token)
            current_input = torch.cat([current_input, torch.tensor([[next_token]])], dim=1)
    
    return generated_ids


def decode_ids(token_ids, tokenizer):
    """解码token ID为文本"""
    tokens = []
    for token_id in token_ids[1:]:  # 跳过SOS token
        if token_id in [0, 2, 3]:  # 跳过PAD, SOS, EOS
            continue
        if token_id in tokenizer['id_to_token']:
            token = tokenizer['id_to_token'][token_id]
            if token not in ['<PAD>', '<UNK>', '<SOS>', '<EOS>']:
                tokens.append(token)
    
    return ' '.join(tokens)


def interactive_translation_demo():
    """交互式翻译演示"""
    print("\n🎮 交互式翻译演示")
    print("输入中文，查看翻译结果（输入'quit'退出）")
    print("-" * 30)
    
    # 创建模型和数据
    translation_pairs = create_translation_data()[:10]
    chinese_vocab, english_vocab, _ = create_vocabularies(translation_pairs)
    tokenizers = create_tokenizers(chinese_vocab, english_vocab)
    
    model = SimpleTranslationModel(len(chinese_vocab), len(english_vocab), d_model=64)
    
    # 简单训练
    print("正在快速训练模型...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    for _ in range(5):  # 快速训练5轮
        for chinese, english in translation_pairs:
            chinese_ids = torch.tensor(tokenizers['chinese']['encode'](chinese, 20))
            english_ids = torch.tensor(tokenizers['english']['encode'](english, 20))
            
            input_ids = english_ids[:-1].unsqueeze(0)
            target_ids = english_ids[1:].unsqueeze(0)
            
            logits = model(chinese_ids.unsqueeze(0), input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    print("训练完成！开始交互式翻译：\n")
    
    while True:
        try:
            chinese_input = input("请输入中文: ").strip()
            if chinese_input.lower() == 'quit':
                break
                
            if chinese_input:
                # 编码输入
                chinese_ids = torch.tensor(tokenizers['chinese']['encode'](chinese_input, 20))
                
                # 生成翻译
                generated_ids = generate_translation(model, chinese_ids, tokenizers['english'])
                translation = decode_ids(generated_ids, tokenizers['english'])
                
                print(f"翻译结果: {translation}")
                print()
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"翻译出错: {e}")
    
    print("再见！")


if __name__ == "__main__":
    demo_simple_translation()
    
    # 可选：运行交互式演示
    # interactive_translation_demo()
