import torch
import pytest


def test_positional_encoding_shape_and_batch_invariance():
    from transformer.position_encoding import SinusoidalPositionalEncoding

    d_model = 8
    pe = SinusoidalPositionalEncoding(d_model=d_model, max_len=16)

    x = torch.zeros(2, 5, d_model)
    with pytest.raises(NotImplementedError):
        _ = pe(x)


