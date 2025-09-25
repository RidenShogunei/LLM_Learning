import torch
import pytest


def test_ffn_not_implemented():
    from transformer.feed_forward import PositionwiseFeedForward
    ffn = PositionwiseFeedForward(d_model=16, d_ff=64)
    x = torch.randn(2, 5, 16)
    with pytest.raises(NotImplementedError):
        ffn(x)


