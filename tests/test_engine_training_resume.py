"""Resuming must retain Adam values when the engine changes parameter strides; the old fused-MSA switch is a logged no-op."""

import logging

import pytest
import torch

from miniworld.training.engine_backend import (
    align_engine_optimizer_state,
    configure_fused_msa_train,
)


def test_adam_resume_layout_preserves_values():
    pytest.importorskip("foldjet_engine.utils.optimizer")
    p = torch.nn.Parameter(torch.randn(8, 4))
    old = torch.optim.Adam([p])
    p.square().sum().backward()
    old.step()
    saved = old.state_dict()
    q = torch.nn.Parameter(p.detach().t().contiguous().t())
    new = torch.optim.Adam([q])
    new.load_state_dict(saved)
    before = {k: v.clone() for k, v in new.state[q].items()}
    align_engine_optimizer_state(new)
    for k, v in new.state[q].items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        if v.shape == q.shape:
            assert v.stride() == q.stride()
    assert align_engine_optimizer_state(new) == 0
    q.square().sum().backward()
    new.step()
    assert torch.isfinite(q).all()


def test_fused_msa_switch_is_a_logged_noop(caplog):
    """foldjet-engine has no global fused-MSA switch: the OPM / PWA backend is the module's own; the option only warns."""
    for enabled in (False, True):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="miniworld.training.engine_backend"):
            configure_fused_msa_train(enabled)
        assert any("no global fused-MSA switch" in r.getMessage() for r in caplog.records)
