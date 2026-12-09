"""``train.engine_backend``: ``auto`` (each module's own ``backend=``) is the only policy; ``triton`` is parsed but refused.

foldjet-engine has no process-wide backend switch, so a Triton-only policy cannot be applied any more: asking for it raises instead of
silently running the configured backends.
"""

from pathlib import Path

import pytest

from miniworld.training.engine_backend import configure_engine_backend


@pytest.mark.parametrize(
    "phase", ["phase1a_distogram_v110", "phase2a_diffusion_v102", "phase3a_confidence"]
)
def test_training_config_override(phase):
    from hydra import compose, initialize_config_dir

    from miniworld.models.confidence.client import Client as Confidence
    from miniworld.models.diffusion.client import Client as Diffusion
    from miniworld.models.distogram_only.client import Client as Distogram

    client = {"1": Distogram, "2": Diffusion, "3": Confidence}[phase[5]]
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(str(root / "configs/miniworld"), version_base=None):
        c = compose(config_name=phase, overrides=["train.engine_backend=triton"])
        assert (
            client.TrainConfig.model_validate(dict(c.train)).engine_backend == "triton"
        )
        assert compose(config_name=phase).train.engine_backend == "auto"
    with pytest.raises(ValueError):
        client.TrainConfig(engine_backend="typo")


def test_triton_policy_is_refused_and_auto_is_accepted():
    configure_engine_backend("auto")
    with pytest.raises(NotImplementedError, match="no process-wide Triton switch"):
        configure_engine_backend("triton")
    with pytest.raises(ValueError, match="Unknown engine backend"):
        configure_engine_backend("portable")
