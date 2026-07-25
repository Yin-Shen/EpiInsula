"""CPU synthetic-tensor tests for the classic deep baselines (LSTM/GRU/TCN/MLP).

These use only random tensors -- no HDF5, no GPU -- and verify:
  * each backbone matches the shared interface (B, 6, L) -> (B,) with finite output,
  * gradients flow (finite),
  * each is registered in backbones.BACKBONES so "train_backbone.py --backbone
    {lstm|gru|tcn|mlp}" resolves it,
  * PARAM_COUNTS is honestly reported and in the target neighbourhood of the
    reference CNN (583,681 params).
"""
from __future__ import annotations

import pytest
import torch

from src.deepis_direct.backbones import BACKBONES
from src.deepis_direct.deep_baselines import (
    DEEP_BASELINES, PARAM_COUNTS,
    LSTMBaseline, LSTMConfig,
    GRUBaseline, GRUConfig,
    TCNBaseline, TCNConfig,
    MLPBaseline, MLPConfig,
)

REFERENCE_CNN_PARAMS = 583_681
_MODELS = [
    ("lstm", LSTMBaseline, LSTMConfig),
    ("gru", GRUBaseline, GRUConfig),
    ("tcn", TCNBaseline, TCNConfig),
    ("mlp", MLPBaseline, MLPConfig),
]


@pytest.mark.parametrize("name,cls,cfg_cls", _MODELS)
def test_forward_shape(name, cls, cfg_cls) -> None:
    model = cls(cfg_cls()).eval()
    x = torch.randn(4, 6, 1400)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (4,), f"{name}: expected (4,), got {tuple(y.shape)}"
    assert torch.isfinite(y).all(), f"{name}: non-finite output"


@pytest.mark.parametrize("name,cls,cfg_cls", _MODELS)
def test_backward_is_finite(name, cls, cfg_cls) -> None:
    model = cls(cfg_cls())
    x = torch.randn(4, 6, 1400)
    target = torch.randn(4)
    loss = torch.nn.functional.smooth_l1_loss(model(x), target)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, f"{name}: no gradients produced"
    assert all(torch.isfinite(g).all() for g in grads), f"{name}: non-finite grads"


@pytest.mark.parametrize("name,cls,cfg_cls", _MODELS)
def test_rejects_wrong_track_count(name, cls, cfg_cls) -> None:
    model = cls(cfg_cls())
    with pytest.raises(ValueError):
        model(torch.randn(4, 5, 1400))


@pytest.mark.parametrize("name,cls,cfg_cls", _MODELS)
def test_registered_in_backbones(name, cls, cfg_cls) -> None:
    assert name in BACKBONES, f"{name} not registered in BACKBONES"
    reg_cls, reg_cfg = BACKBONES[name]
    assert reg_cls is cls and reg_cfg is cfg_cls
    assert name in DEEP_BASELINES


def test_param_counts_reported_and_near_reference() -> None:
    # honest count == freshly instantiated count
    for name, cls, cfg_cls in _MODELS:
        fresh = cls(cfg_cls()).count_parameters()
        assert PARAM_COUNTS[name] == fresh, f"{name}: PARAM_COUNTS stale"
    print("\nDeep-baseline parameter counts (reference CNN = 583,681):")
    for name, count in PARAM_COUNTS.items():
        rel = 100.0 * (count - REFERENCE_CNN_PARAMS) / REFERENCE_CNN_PARAMS
        print(f"  {name:5s}: {count:>8,d}  ({rel:+.1f}% vs reference)")
        # Every recurrent/convolutional/MLP control is tuned to within +/-10% of
        # the reference budget.  SimpleCNN is exempt: it is an architecture control
        # (a plain 3-layer CNN), deliberately not capacity matched -- see the header
        # of src/deepis_direct/deep_baselines.py.  Its parameter count is reported in
        # the printout above and must be stated wherever SimpleCNN's score is shown.
        if name == "simplecnn":
            continue
        assert abs(rel) < 10.0, f"{name}: {count} params too far from reference budget"


def test_length_flexibility_center_pool() -> None:
    # center||mean pooling should accept the production window length (1400).
    model = MLPBaseline(MLPConfig()).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 6, 1400)).shape == (2,)
