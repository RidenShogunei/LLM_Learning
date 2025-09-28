"""
中英文翻译数据集

创建用于演示的中英文对照翻译数据
"""

import torch
from torch.utils.data import Dataset, DataLoader
import random


class TranslationDataset(Dataset):
    """翻译数据集"""
    
    def __init__(self, data, max_length=128):
        self.data = data
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


def create_translation_data():
    """创建中英文翻译数据"""
    
    # 中英文对照数据
    translation_pairs = [
        # 日常对话
        ("你好", "Hello"),
        ("再见", "Goodbye"),
        ("谢谢", "Thank you"),
        ("不客气", "You're welcome"),
        ("对不起", "Sorry"),
        ("没关系", "It's okay"),
        ("早上好", "Good morning"),
        ("晚上好", "Good evening"),
        ("晚安", "Good night"),
        
        # 数字和时间
        ("一", "One"),
        ("二", "Two"),
        ("三", "Three"),
        ("四", "Four"),
        ("五", "Five"),
        ("今天", "Today"),
        ("明天", "Tomorrow"),
        ("昨天", "Yesterday"),
        ("现在", "Now"),
        ("时间", "Time"),
        
        # 家庭和人物
        ("爸爸", "Father"),
        ("妈妈", "Mother"),
        ("儿子", "Son"),
        ("女儿", "Daughter"),
        ("朋友", "Friend"),
        ("老师", "Teacher"),
        ("学生", "Student"),
        ("医生", "Doctor"),
        ("警察", "Police"),
        
        # 食物和饮料
        ("苹果", "Apple"),
        ("香蕉", "Banana"),
        ("米饭", "Rice"),
        ("面条", "Noodles"),
        ("水", "Water"),
        ("茶", "Tea"),
        ("咖啡", "Coffee"),
        ("牛奶", "Milk"),
        ("面包", "Bread"),
        ("鸡蛋", "Egg"),
        
        # 颜色
        ("红色", "Red"),
        ("蓝色", "Blue"),
        ("绿色", "Green"),
        ("黄色", "Yellow"),
        ("黑色", "Black"),
        ("白色", "White"),
        ("紫色", "Purple"),
        ("橙色", "Orange"),
        
        # 动物
        ("猫", "Cat"),
        ("狗", "Dog"),
        ("鸟", "Bird"),
        ("鱼", "Fish"),
        ("马", "Horse"),
        ("牛", "Cow"),
        ("猪", "Pig"),
        ("兔子", "Rabbit"),
        
        # 交通工具
        ("汽车", "Car"),
        ("公交车", "Bus"),
        ("火车", "Train"),
        ("飞机", "Airplane"),
        ("船", "Ship"),
        ("自行车", "Bicycle"),
        ("摩托车", "Motorcycle"),
        
        # 地点
        ("学校", "School"),
        ("医院", "Hospital"),
        ("商店", "Store"),
        ("银行", "Bank"),
        ("公园", "Park"),
        ("图书馆", "Library"),
        ("电影院", "Cinema"),
        ("餐厅", "Restaurant"),
        
        # 情感和描述
        ("快乐", "Happy"),
        ("悲伤", "Sad"),
        ("生气", "Angry"),
        ("害怕", "Afraid"),
        ("大", "Big"),
        ("小", "Small"),
        ("高", "Tall"),
        ("矮", "Short"),
        ("快", "Fast"),
        ("慢", "Slow"),
        
        # 简单句子
        ("我爱你", "I love you"),
        ("我饿了", "I'm hungry"),
        ("我渴了", "I'm thirsty"),
        ("我很累", "I'm tired"),
        ("我很忙", "I'm busy"),
        ("天气很好", "The weather is nice"),
        ("今天很热", "It's hot today"),
        ("今天很冷", "It's cold today"),
        ("我喜欢你", "I like you"),
        ("我不明白", "I don't understand"),
        ("请帮助我", "Please help me"),
        ("我迷路了", "I'm lost"),
        ("多少钱", "How much"),
        ("在哪里", "Where is"),
        ("什么时候", "When"),
        ("为什么", "Why"),
        ("什么", "What"),
        ("谁", "Who"),
        ("怎么样", "How"),
        ("多少", "How many"),
        
        # 更复杂的句子
        ("我正在学习中文", "I am learning Chinese"),
        ("你来自哪里", "Where are you from"),
        ("我会说英语", "I can speak English"),
        ("我不会说中文", "I can't speak Chinese"),
        ("请说慢一点", "Please speak slowly"),
        ("请重复一遍", "Please repeat"),
        ("我听不懂", "I don't understand"),
        ("这是什么东西", "What is this"),
        ("那是什么", "What is that"),
        ("我很高兴见到你", "Nice to meet you"),
        ("祝你生日快乐", "Happy birthday"),
        ("新年快乐", "Happy new year"),
        ("圣诞快乐", "Merry Christmas"),
        ("恭喜你", "Congratulations"),
        ("祝你好运", "Good luck"),
    ]
    
    return translation_pairs


def create_vocabularies(translation_pairs):
    """创建中英文词汇表"""
    
    # 收集所有中文字符
    chinese_chars = set()
    for chinese, english in translation_pairs:
        chinese_chars.update(list(chinese))
    
    # 收集所有英文单词和字符
    english_words = set()
    english_chars = set()
    for chinese, english in translation_pairs:
        words = english.lower().split()
        english_words.update(words)
        english_chars.update(list(english.lower()))
    
    # 创建词汇表
    chinese_vocab = ['<PAD>', '<UNK>', '<SOS>', '<EOS>'] + sorted(list(chinese_chars))
    english_vocab = ['<PAD>', '<UNK>', '<SOS>', '<EOS>'] + sorted(list(english_words))
    
    # 创建字符级英文词汇表（用于处理未知单词）
    english_char_vocab = ['<PAD>', '<UNK>', '<SOS>', '<EOS>'] + sorted(list(english_chars))
    
    return chinese_vocab, english_vocab, english_char_vocab


def create_tokenizers(chinese_vocab, english_vocab):
    """创建分词器"""
    
    chinese_token_to_id = {char: idx for idx, char in enumerate(chinese_vocab)}
    chinese_id_to_token = {idx: char for char, idx in chinese_token_to_id.items()}
    
    english_token_to_id = {word: idx for idx, word in enumerate(english_vocab)}
    english_id_to_token = {idx: word for word, idx in english_token_to_id.items()}
    
    def chinese_tokenize(text):
        return list(text)
    
    def english_tokenize(text):
        return text.lower().split()
    
    def chinese_encode(text, max_length=128):
        tokens = chinese_tokenize(text)
        token_ids = [chinese_token_to_id.get(token, 1) for token in tokens]  # 1是UNK
        token_ids = [2] + token_ids + [3]  # 添加SOS和EOS
        
        # 截断或填充
        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
        else:
            token_ids.extend([0] * (max_length - len(token_ids)))  # 0是PAD
        
        return token_ids
    
    def english_encode(text, max_length=128):
        tokens = english_tokenize(text)
        token_ids = [english_token_to_id.get(token, 1) for token in tokens]  # 1是UNK
        token_ids = [2] + token_ids + [3]  # 添加SOS和EOS
        
        # 截断或填充
        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
        else:
            token_ids.extend([0] * (max_length - len(token_ids)))  # 0是PAD
        
        return token_ids
    
    return {
        'chinese': {
            'tokenize': chinese_tokenize,
            'encode': chinese_encode,
            'vocab': chinese_vocab,
            'token_to_id': chinese_token_to_id,
            'id_to_token': chinese_id_to_token,
            'vocab_size': len(chinese_vocab)
        },
        'english': {
            'tokenize': english_tokenize,
            'encode': english_encode,
            'vocab': english_vocab,
            'token_to_id': english_token_to_id,
            'id_to_token': english_id_to_token,
            'vocab_size': len(english_vocab)
        }
    }


def create_dataloader(translation_pairs, tokenizers, batch_size=32, max_length=128):
    """创建数据加载器"""
    
    # 准备数据
    data = []
    for chinese, english in translation_pairs:
        chinese_ids = tokenizers['chinese']['encode'](chinese, max_length)
        english_ids = tokenizers['english']['encode'](english, max_length)
        
        data.append({
            'chinese_input_ids': torch.tensor(chinese_ids),
            'english_input_ids': torch.tensor(english_ids),
            'chinese_text': chinese,
            'english_text': english
        })
    
    # 创建数据集和数据加载器
    dataset = TranslationDataset(data, max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return dataloader


def demo_translation_data():
    """演示翻译数据"""
    print("🌍 中英文翻译数据演示")
    print("="*50)
    
    # 创建数据
    translation_pairs = create_translation_data()
    print(f"总共创建了 {len(translation_pairs)} 对翻译数据")
    
    # 显示一些示例
    print("\n📝 示例数据:")
    for i, (chinese, english) in enumerate(translation_pairs[:10]):
        print(f"  {i+1:2d}. {chinese:10s} -> {english}")
    
    # 创建词汇表
    chinese_vocab, english_vocab, english_char_vocab = create_vocabularies(translation_pairs)
    print(f"\n📚 词汇表大小:")
    print(f"  中文词汇表: {len(chinese_vocab)} 个字符")
    print(f"  英文词汇表: {len(english_vocab)} 个单词")
    
    # 显示词汇表示例
    print(f"\n🔤 中文词汇表示例: {chinese_vocab[:20]}")
    print(f"🔤 英文词汇表示例: {english_vocab[:20]}")
    
    # 创建分词器
    tokenizers = create_tokenizers(chinese_vocab, english_vocab)
    
    # 测试编码
    test_chinese = "你好"
    test_english = "Hello"
    
    chinese_ids = tokenizers['chinese']['encode'](test_chinese, 20)
    english_ids = tokenizers['english']['encode'](test_english, 20)
    
    print(f"\n🧪 编码测试:")
    print(f"  '{test_chinese}' -> {chinese_ids}")
    print(f"  '{test_english}' -> {english_ids}")
    
    # 创建数据加载器
    dataloader = create_dataloader(translation_pairs[:20], tokenizers, batch_size=4, max_length=20)
    
    print(f"\n📦 数据加载器:")
    print(f"  批次大小: 4")
    print(f"  批次数量: {len(dataloader)}")
    
    # 显示一个批次
    for batch in dataloader:
        print(f"\n📋 示例批次:")
        for i in range(batch['chinese_input_ids'].size(0)):
            chinese_text = batch['chinese_text'][i]
            english_text = batch['english_text'][i]
            print(f"  {i+1}. {chinese_text} -> {english_text}")
        break
    
    return translation_pairs, tokenizers, dataloader


if __name__ == "__main__":
    demo_translation_data()
