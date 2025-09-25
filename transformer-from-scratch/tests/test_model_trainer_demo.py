import torch
import pytest


def test_model_not_implemented():
    from transformer.model import Transformer
    model = Transformer(vocab_size=32)
    src = torch.randint(0, 32, (2, 5))
    tgt = torch.randint(0, 32, (2, 4))
    with pytest.raises(NotImplementedError):
        model(src, tgt, pad_idx=0)


def test_trainer_not_implemented():
    from transformer.trainer import Trainer
    class Dummy(torch.nn.Module):
        def forward(self, x, y, pad):
            return torch.randn(x.size(0), y.size(1), 10), {}
    model = Dummy()
    with pytest.raises(NotImplementedError):
        Trainer(model, pad_idx=0)


def test_demo_not_implemented():
    import importlib
    with pytest.raises(NotImplementedError):
        importlib.reload(importlib.import_module('demo'))


