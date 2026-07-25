"""Synthetic-data unit tests for the DeepIS-Direct model.

These tests use only random tensors; they do not require the rebuilt HDF5 and
verify the architecture is wired correctly (shapes, finite gradients, and the
ability to fit a trivial target).
"""
from __future__ import annotations

import pytest
import torch

from src.deepis_direct.model import DilatedISRegressor, ModelConfig


def test_forward_shape() -> None:
    model = DilatedISRegressor(ModelConfig(n_tracks=6))
    x = torch.randn(8, 6, 500)
    y = model(x)
    assert y.shape == (8,)
    assert torch.isfinite(y).all()


def test_rejects_wrong_track_count() -> None:
    model = DilatedISRegressor(ModelConfig(n_tracks=6))
    with pytest.raises(ValueError):
        model(torch.randn(4, 5, 500))


def test_rejects_wrong_rank() -> None:
    model = DilatedISRegressor(ModelConfig(n_tracks=6))
    with pytest.raises(ValueError):
        model(torch.randn(4, 6))


def test_backward_is_finite() -> None:
    model = DilatedISRegressor(ModelConfig(n_tracks=6))
    x = torch.randn(8, 6, 500)
    target = torch.randn(8)
    loss = torch.nn.functional.smooth_l1_loss(model(x), target)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients were produced"
    assert all(torch.isfinite(g).all() for g in grads)


def test_length_invariance() -> None:
    # Fully convolutional trunk + global pooling must accept variable windows.
    model = DilatedISRegressor(ModelConfig(n_tracks=6)).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 6, 500)).shape == (2,)
        assert model(torch.randn(2, 6, 256)).shape == (2,)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ModelConfig(n_tracks=0)
    with pytest.raises(ValueError):
        ModelConfig(stem_kernel=4)
    with pytest.raises(ValueError):
        ModelConfig(dropout=1.0)
    with pytest.raises(ValueError):
        ModelConfig(dilations=())


def test_can_overfit_tiny_batch() -> None:
    torch.manual_seed(0)
    model = DilatedISRegressor(ModelConfig(n_tracks=6, width=64, dilations=(1, 2, 4, 8)))
    x = torch.randn(16, 6, 500)
    target = torch.randn(16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    last = None
    model.train()
    for _ in range(60):
        optimizer.zero_grad()
        loss = torch.nn.functional.smooth_l1_loss(model(x), target)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
        if first is None:
            first = last
    assert last is not None and first is not None
    assert last < 0.5 * first, f"failed to fit tiny batch: {first} -> {last}"


def test_parameter_count_reported() -> None:
    model = DilatedISRegressor()
    assert model.count_parameters() > 0
