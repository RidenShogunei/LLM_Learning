# Transformer From Scratch

最小可运行的“学习用骨架”。核心文件只保留接口与 TODO，请按下述顺序逐步填充与自测。

## 安装

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 推荐实现顺序与理论要点

每一步包含：目标、核心理论、实现要点、建议测试（最小断言）。强烈建议按顺序完成，避免在未实现前置依赖时调试困难。

### 步骤1：位置编码（Positional Encoding）
- 目标：在 `transformer/position_encoding.py` 实现 `SinusoidalPositionalEncoding`。
- 理论：自注意力对序列元素无先验顺序，需要位置注入。正弦/余弦编码用不同频率为各维提供位置感知，且可外推到更长序列。
- 要点：
  - 偶数维 `sin`，奇数维 `cos`；`div_term = exp(arange(0, d_model, 2) * -log(10000)/d_model)`。
  - `pe` 形状 `(1, max_len, d_model)`，用 `register_buffer` 注册，不参与梯度。
  - forward: `x + pe[:, :seq_len, :]`，输入 `x` 形状 `(batch, seq, d_model)`。
- 测试：
  - 输出 shape 与输入一致；不同 batch 相同位置编码应相同；`pe` 不需要梯度。

### 步骤2：缩放点积注意力（Scaled Dot-Product Attention）
- 目标：在 `transformer/attention.py` 实现 `ScaledDotProductAttention`。
- 理论：`softmax(QK^T / sqrt(d_k))V`；缩放项稳定梯度；mask 控制可见性（padding/因果）。
- 要点：
  - 输入 `q,k,v` 形状 `(b, h, s, d_h)`；打分后按最后一维 softmax。
  - `mask==0` 的位置设为 `-inf` 再 softmax。
- 测试：
  - 无 mask 且 `q==k` 时注意力接近对角；加 mask 后被遮蔽位置概率≈0。

### 步骤3：多头注意力（Multi-Head Attention）
- 目标：在 `transformer/attention.py` 实现 `MultiHeadAttention`（含残差+LayerNorm）。
- 理论：多头将表示空间分片，提升表达；残差与归一化稳定训练。
- 要点：
  - `d_model % num_heads == 0`；`head_dim = d_model // num_heads`。
  - 线性映射到 `q,k,v`，分头 `(b,s,d) -> (b,h,s,d_h)`；合头反向；输出线性。
  - 残差连接 + `LayerNorm`，适当 `Dropout`。
- 测试：
  - head=1 与单头等价；前后 shape 正确；残差生效（输入全零时输出应接近零）。

### 步骤4：前馈网络（Position-wise FFN）
- 目标：在 `transformer/feed_forward.py` 实现 `PositionwiseFeedForward`。
- 理论：逐位置两层 MLP，扩大维度到 `d_ff` 再缩回 `d_model`。
- 要点：两层线性+ReLU（或 GELU）+Dropout；残差+LayerNorm；保持 `(b,s,d_model)`。
- 测试：输入/输出 shape 相同；随机输入下能前向无错。

### 步骤5：编码器层与编码器（EncoderLayer/Encoder）
- 目标：在 `transformer/encoder.py` 实现编码器层与堆叠。
- 理论：对源序列进行上下文建模；padding mask 遮蔽无效 token。
- 要点：`Embedding -> PosEnc -> Dropout -> N 层 (SelfAttn -> FFN)`；支持 `src_mask` 形状 `(b,1,1,s)`。
- 测试：随机 `src` 前向；传入 mask 后被遮蔽位置不影响可见性（不崩溃）。

### 步骤6：解码器层与解码器（DecoderLayer/Decoder）
- 目标：在 `transformer/decoder.py` 实现自注意力、交叉注意力与 FFN。
- 理论：自回归生成需要因果约束（下三角 mask）；交叉注意力将编码器信息注入目标端。
- 要点：
  - `tgt_mask = padding_mask & subsequent_mask`，形状统一为 `(b,1,t,t)`。
  - 交叉注意力使用 `memory` 与 `src_mask`。
- 测试：前向输出 logits 形状 `(b,t,vocab)`；开启/关闭因果 mask 时行为符合预期（不崩溃）。

### 步骤7：Transformer 组合与 mask 构造
- 目标：在 `transformer/model.py` 组装 `Encoder`/`Decoder` 与掩码函数。
- 理论：
  - `create_padding_mask(seq, pad_idx)` -> `(b,1,1,s)`；
  - `generate_subsequent_mask(L)` -> `(1,1,L,L)`；
  - 目标侧 `tgt_mask = pad_mask & subsequent_mask`。
- 要点：`forward(src,tgt,pad_idx)` 返回 `(logits, {'src_mask','tgt_mask'})` 便于调试。
- 测试：对齐维度；不同长度输入掩码形状正确。

### 步骤8：数据与批处理（CopyTask + pad_batch）
- 目标：在 `transformer/utils.py` 实现 `CopyTaskDataset` 与 `pad_batch`。
- 理论：复制任务是检验序列建模/自回归管线的最小闭环。
- 要点：
  - 令 `PAD=0, SOS=1, EOS=2`；样本：`src=[SOS]+seq+[EOS]`，`tgt_in=[SOS]+seq`，`tgt_out=seq+[EOS]`。
  - `pad_batch` 将变长张量 pad 到批内最大长度。
- 测试：DataLoader 输出张量尺寸一致；PAD 位置正确。

### 步骤9：训练器与解码（Trainer + greedy_decode）
- 目标：在 `transformer/trainer.py` 实现训练/验证与贪心解码。
- 理论：交叉熵忽略 PAD；梯度裁剪稳定训练；贪心解码逐步生成。
- 要点：
  - `nn.CrossEntropyLoss(ignore_index=PAD)`；`AdamW` 学习率 3e-4 左右；可加 `clip_grad_norm_`。
  - `greedy_decode`: 迭代 `max_len`，取最后一步 `argmax` 拼接，遇到 EOS 早停。
- 测试：训练损失下降；解码出的序列能基本复制输入。

### 步骤10：Demo 入口
- 目标：在 `demo.py` 拼装参数解析、数据集/DataLoader、模型/训练器与训练循环。
- 测试：能运行若干 epoch，观察损失下降与示例输出。

## 目录结构

- `transformer/`: 模块骨架（均含 TODO）
- `data/`: 预留数据目录
- `experiments/`: 预留实验输出
- `scripts/`: 运行脚本（可选）
- `demo.py`: 训练入口骨架

## 常见坑位与检查清单
- 掩码形状不一致：统一到 `(b,1,L,L)` 或广播兼容的形状。
- 忘记缩放项 `sqrt(d_k)`；softmax 维度不对；`-inf` 使用浮点负无穷而非大负数。
- 分头/合头 reshape 与 transpose 次序错位导致维度对不上。
- 位置编码未用 `register_buffer`，导致持久化/设备迁移异常。
- 忘记残差或 LayerNorm，训练不稳定。

## 进阶建议
- 用 `nn.GELU` 替换 ReLU；加入 `bias=False` 的线性层试验。
- 加入学习型位置编码（learnable embedding）对比效果。
- 仅编码器任务（分类），或仅解码器任务（语言建模）。

## 测试与速查表
- 运行测试：

```bash
pytest -q
```

- 公式与形状速查：`docs/CHEATSHEET.md`
