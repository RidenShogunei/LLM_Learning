# Transformer 速查表（公式与形状）

- 缩放点积注意力：
  - 公式：Attn(Q,K,V) = softmax(QK^T / sqrt(d_k))V
  - 形状：Q,K,V -> (b, h, s, d_h)
  - 掩码：mask==0 的位置在 softmax 前置为 -inf

- 多头注意力：
  - 分头：(b, s, d_model) -> (b, h, s, d_h)
  - 合头：(b, h, s, d_h) -> (b, s, d_model)
  - d_h = d_model / h

- 掩码构造：
  - padding mask: (b, s) -> (b, 1, 1, s)
  - subsequent mask: (L, L) 下三角 -> (1, 1, L, L)
  - tgt_mask = tgt_pad_mask & subsequent_mask

- 编码器/解码器：
  - Encoder: [SelfAttn -> FFN] x N
  - Decoder: [SelfAttn(causal) -> CrossAttn -> FFN] x N

- 训练要点：
  - 损失：CrossEntropy(ignore_index=PAD)
  - 优化器：AdamW(lr≈3e-4)，可加梯度裁剪
