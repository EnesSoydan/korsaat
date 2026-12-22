"""Ekran kartı ortamı. PyTorch kurulu değilse (örneğin GitHub Actions'ta) atlanır."""

import pytest

torch = pytest.importorskip("torch")


def test_gpu_can_compute():
    assert torch.cuda.is_available()
    ones = torch.ones(8, 8, device="cuda")
    assert (ones @ ones).sum().item() == 8 * 8 * 8
