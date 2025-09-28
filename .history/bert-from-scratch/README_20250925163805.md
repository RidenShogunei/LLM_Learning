# BERT从零开始实现

这是一个从零开始实现的BERT（Bidirectional Encoder Representations from Transformers）模型，用于学习和理解BERT的内部工作原理。

## 🚀 特性

- **完整的BERT架构**: 包含多头自注意力、位置编码、编码器层等核心组件
- **预训练任务**: 实现MLM（掩码语言模型）和NSP（下一句预测）任务
- **模块化设计**: 每个组件都可以独立使用和测试
- **详细注释**: 每个函数和类都有详细的中文注释和TODO提示
- **配置灵活**: 支持不同规模的模型配置（tiny、small、base、large）
- **训练支持**: 包含完整的训练器和工具函数

## 📁 项目结构

```text
bert-from-scratch/
├── bert/                          # BERT模型核心代码
│   ├── __init__.py               # 包初始化文件
│   ├── attention.py              # 多头自注意力机制
│   ├── embedding.py              # 嵌入层（词嵌入、位置嵌入、段嵌入）
│   ├── encoder.py                # BERT编码器层和堆叠
│   ├── model.py                  # 完整的BERT模型
│   ├── trainer.py                # 训练器
│   └── utils.py                  # 工具函数
├── tests/                        # 测试文件
│   └── test_bert_model.py       # 模型测试
├── data/                         # 数据目录
├── config.py                     # 配置文件
├── demo.py                       # 演示脚本
├── requirements.txt              # 依赖包
└── README.md                     # 说明文档
```

## 🛠️ 安装依赖

```bash
pip install -r requirements.txt
```

## 🎯 快速开始

### 1. 运行演示

```bash
python demo.py
```

这将运行BERT模型的演示，包括：
- 模型前向传播
- MLM和NSP任务预测
- 注意力掩码处理
- 训练步骤演示

### 2. 运行测试

```bash
python -m pytest tests/ -v
```

或者直接运行测试文件：

```bash
python tests/test_bert_model.py
```

### 3. 使用不同配置的模型

```python
from bert.model import BertForPreTraining
from config import get_config

# 使用tiny配置（适合快速实验）
config = get_config("bert-tiny")
model = BertForPreTraining(config)

# 使用base配置（接近原始BERT）
config = get_config("bert-base")
model = BertForPreTraining(config)
```

## 🏗️ 核心组件

### 1. 多头自注意力机制 (`attention.py`)

```python
from bert.attention import MultiHeadSelfAttention

# 创建多头注意力层
attention = MultiHeadSelfAttention(d_model=768, num_heads=12)

# 前向传播
output, attention_weights = attention(x, mask)
```

### 2. BERT嵌入层 (`embedding.py`)

```python
from bert.embedding import BertEmbedding

# 创建嵌入层
embedding = BertEmbedding(vocab_size=30522, d_model=768)

# 前向传播
output = embedding(input_ids, token_type_ids, position_ids)
```

### 3. BERT编码器 (`encoder.py`)

```python
from bert.encoder import BertEncoder

# 创建编码器
encoder = BertEncoder(d_model=768, num_layers=12, num_heads=12, d_ff=3072)

# 前向传播
output = encoder(hidden_states, attention_mask)
```

### 4. 完整BERT模型 (`model.py`)

```python
from bert.model import BertForPreTraining, BertConfig

# 创建配置
config = BertConfig(
    vocab_size=30522,
    d_model=768,
    num_layers=12,
    num_heads=12,
)

# 创建模型
model = BertForPreTraining(config)

# 前向传播
outputs = model(input_ids, token_type_ids, labels=labels, next_sentence_label=nsp_labels)
```

## 🎓 学习要点

### BERT vs Transformer的区别

1. **架构差异**:
   - BERT只使用编码器，不使用解码器
   - BERT使用双向注意力，Transformer解码器使用单向注意力

2. **训练任务**:
   - BERT: MLM + NSP
   - Transformer: 语言建模（生成任务）

3. **位置编码**:
   - BERT: 可学习的位置嵌入
   - Transformer: 正弦位置编码

### 关键概念

1. **掩码语言模型（MLM）**: 随机掩码15%的tokens，让模型预测被掩码的词
2. **下一句预测（NSP）**: 判断两个句子是否是连续的
3. **双向注意力**: 每个token可以看到序列中的所有其他token
4. **段嵌入**: 用于区分不同句子的嵌入

## 📊 模型配置

| 模型 | d_model | num_layers | num_heads | d_ff | 参数量 |
|------|---------|------------|-----------|------|--------|
| BERT-Tiny | 128 | 2 | 8 | 512 | ~1M |
| BERT-Small | 256 | 6 | 8 | 1024 | ~14M |
| BERT-Base | 768 | 12 | 12 | 3072 | ~110M |
| BERT-Large | 1024 | 24 | 16 | 4096 | ~340M |

## 🔧 自定义使用

### 创建自定义配置

```python
from bert.model import BertConfig

# 创建自定义配置
custom_config = BertConfig(
    vocab_size=50000,
    d_model=512,
    num_layers=8,
    num_heads=8,
    d_ff=2048,
    max_position_embeddings=1024,
)

model = BertForPreTraining(custom_config)
```

### 使用训练器

```python
from bert.trainer import BertTrainer

# 创建训练器
trainer = BertTrainer(
    model=model,
    learning_rate=5e-5,
    warmup_steps=10000,
)

# 开始训练
trainer.train(
    train_dataloader=train_loader,
    num_epochs=3,
    eval_dataloader=eval_loader,
)
```

## 🧪 测试和验证

项目包含完整的测试套件，验证各个组件的正确性：

- ✅ 多头自注意力机制
- ✅ BERT嵌入层
- ✅ BERT编码器层
- ✅ 完整BERT模型
- ✅ 预训练任务头
- ✅ 注意力掩码
- ✅ 梯度流

## 📚 学习资源

1. **原始论文**: [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
2. **Transformer论文**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
3. **官方实现**: [Google Research BERT](https://github.com/google-research/bert)

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

## 📄 许可证

MIT License

## 🙏 致谢

感谢Google Research团队的开创性工作，以及所有为Transformer和BERT发展做出贡献的研究者们。

---

**注意**: 这是一个教育项目，用于学习和理解BERT的工作原理。在生产环境中，建议使用经过充分测试的库如Transformers。
