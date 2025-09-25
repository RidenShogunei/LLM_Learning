import torch
import pytest


def test_encoder_not_implemented():
    from transformer.encoder import Encoder
    enc = Encoder(vocab_size=32, d_model=16, num_layers=1, num_heads=2, d_ff=64)
    x = torch.randint(0, 32, (2, 5))
    with pytest.raises(NotImplementedError):
        enc(x)


def test_decoder_not_implemented():
    from transformer.decoder import Decoder
    dec = Decoder(vocab_size=32, d_model=16, num_layers=1, num_heads=2, d_ff=64)
    tgt = torch.randint(0, 32, (2, 5))
    mem = torch.randn(2, 5, 16)
    with pytest.raises(NotImplementedError):
        dec(tgt, mem)


