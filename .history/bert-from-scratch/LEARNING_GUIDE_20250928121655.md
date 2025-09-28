# BERT代码学习指南

## 🎯 学习目标
通过循序渐进的方式，深入理解BERT的每个组件和整体架构。

## 📚 第一阶段：基础概念（30分钟）

### 1. 配置文件 `config.py`
**学习重点**：
- 理解BERT的不同规模配置
- 了解超参数的含义
- 学会估算模型参数量

**关键概念**：
```python
d_model=768          # 模型维度
num_heads=12         # 注意力头数
num_layers=12        # 编码器层数
d_ff=3072           # 前馈网络维度（通常是d_model的4倍）
```

**实践**：尝试修改配置，观察参数量变化

### 2. 工具函数 `bert/utils.py`
**学习重点**：
- 分词器的实现原理
- 掩码机制的作用
- 数据预处理流程

**关键函数**：
```python
BertTokenizer          # 分词器类
mask_tokens_for_mlm    # MLM掩码策略
create_attention_mask  # 注意力掩码
```

## 📚 第二阶段：核心组件（60分钟）

### 3. 注意力机制 `bert/attention.py` ⭐⭐⭐
**学习重点**：
- 缩放点积注意力的数学原理
- 多头注意力的实现细节
- 注意力掩码的作用

**关键代码**：
```python
# 注意力分数计算
scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)

# 多头分割和合并
def _split_heads(self, x):
    # (batch, seq, d_model) -> (batch, heads, seq, head_dim)
    
def _combine_heads(self, x):
    # (batch, heads, seq, head_dim) -> (batch, seq, d_model)
```

**实践**：画出注意力矩阵的形状变化图

### 4. 嵌入层 `bert/embedding.py`
**学习重点**：
- 三种嵌入的作用和区别
- 位置嵌入 vs 正弦位置编码
- LayerNorm的作用

**关键概念**：
```python
Token Embedding     # 词嵌入
Position Embedding  # 位置嵌入（可学习）
Segment Embedding   # 段嵌入（用于NSP任务）
```

**实践**：可视化不同位置的嵌入向量

### 5. 编码器层 `bert/encoder.py`
**学习重点**：
- 残差连接的作用
- 前馈网络的结构
- 子层之间的数据流

**关键代码**：
```python
# 残差连接 + LayerNorm
x = self.norm1(x + self.dropout(attention_output))
x = self.norm2(x + self.dropout(ff_output))
```

## 📚 第三阶段：完整模型（45分钟）

### 6. BERT模型 `bert/model.py` ⭐⭐⭐
**学习重点**：
- 模型组件的组装方式
- MLM和NSP任务的实现
- 注意力掩码的创建

**关键类**：
```python
BertModel              # 基础BERT模型
BertForPreTraining     # 预训练BERT
BertOnlyMLMHead        # MLM任务头
BertOnlyNSPHead        # NSP任务头
```

**实践**：跟踪一次前向传播的完整流程

### 7. 包接口 `bert/__init__.py`
**学习重点**：
- 模块化设计
- API接口设计
- 包的导入结构

## 📚 第四阶段：训练和应用（30分钟）

### 8. 训练器 `bert/trainer.py`
**学习重点**：
- 训练循环的实现
- 损失函数的计算
- 学习率调度策略

**关键方法**：
```python
compute_loss()         # 损失计算
train_step()           # 训练步骤
evaluate()             # 模型评估
```

### 9. 演示脚本
- `demo.py`: 完整功能演示
- `quick_test.py`: 快速验证

## 📚 第五阶段：对比学习（30分钟）

### 10. 简化版本 `bert_simple.py` ⭐⭐
**学习重点**：
- PyTorch内置组件的使用
- 代码简化的技巧
- 性能优化的方法

**对比学习**：
```python
# 手写版本 vs 内置版本
MultiHeadSelfAttention vs nn.TransformerEncoderLayer
```

## 📚 第六阶段：翻译任务（45分钟）

### 11. 数据处理 `data/translation_data.py`
**学习重点**：
- 多语言数据处理
- 词汇表构建
- 编码解码流程

### 12. 翻译模型
- `simple_translation_demo.py`: 简化版本
- `translation_bert.py`: 完整版本

**学习重点**：
- 编码器-解码器架构
- 序列到序列学习
- 注意力机制在翻译中的应用

## 📚 第七阶段：测试验证（15分钟）

### 13. 测试代码 `tests/test_bert_model.py`
**学习重点**：
- 单元测试的重要性
- 模型验证的方法
- 边界情况处理

## 🎯 学习技巧

### 1. 代码阅读策略
```bash
# 使用这个命令查看关键函数
grep -n "def " bert/attention.py
grep -n "TODO" bert/attention.py  # 找到需要实现的部分
```

### 2. 调试技巧
```python
# 在关键位置添加打印语句
print(f"输入形状: {x.shape}")
print(f"注意力权重形状: {attention_weights.shape}")
```

### 3. 可视化建议
- 画图理解数据流
- 使用`torchviz`可视化计算图
- 打印中间结果的形状

### 4. 实践建议
```python
# 创建小例子验证理解
x = torch.randn(2, 10, 128)  # batch=2, seq=10, d_model=128
attention = MultiHeadSelfAttention(128, 8)
output, weights = attention(x)
print(f"输出形状: {output.shape}")  # 应该是 [2, 10, 128]
```

## 🔍 重点难点解析

### 难点1：注意力机制的维度变换
```python
# 理解这个变换过程
(batch, seq, d_model) 
    -> (batch, seq, heads, head_dim)
    -> (batch, heads, seq, head_dim)  # transpose
    -> (batch, heads, seq, seq)       # attention scores
```

### 难点2：掩码机制
```python
# 理解不同掩码的作用
padding_mask      # 忽略填充位置
causal_mask       # 防止看到未来信息（BERT不需要）
attention_mask    # 自定义注意力掩码
```

### 难点3：残差连接
```python
# 理解为什么需要残差连接
x = self.norm(x + self.dropout(sublayer_output))
# 相当于：x = LayerNorm(x + Dropout(Sublayer(x)))
```

## 📈 学习进度检查

### 基础阶段检查点
- [ ] 能解释注意力机制的原理
- [ ] 理解三种嵌入的作用
- [ ] 知道残差连接的重要性

### 进阶阶段检查点
- [ ] 能画出BERT的完整架构图
- [ ] 理解MLM和NSP任务
- [ ] 能实现简单的注意力机制

### 高级阶段检查点
- [ ] 能修改模型架构
- [ ] 理解训练过程
- [ ] 能实现翻译任务

## 🚀 下一步学习建议

1. **深入原理**：阅读原始BERT论文
2. **实践项目**：尝试不同的下游任务
3. **性能优化**：学习模型压缩和加速
4. **扩展学习**：了解GPT、T5等其他架构

记住：**理解比记忆更重要**，多动手实践，多画图理解！
