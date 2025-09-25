import torch
import pytest


def test_scaled_dot_product_attention_not_implemented():
    from transformer.attention import ScaledDotProductAttention
    attn = ScaledDotProductAttention()
    q = torch.randn(2, 2, 4, 8)
    k = torch.randn(2, 2, 4, 8)
    v = torch.randn(2, 2, 4, 8)
    with pytest.raises(NotImplementedError):
        attn(q, k, v)


def test_multi_head_attention_not_implemented():
    from transformer.attention import MultiHeadAttention
    mha = MultiHeadAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 5, 16)
    with pytest.raises(NotImplementedError):
        mha(x, x)


