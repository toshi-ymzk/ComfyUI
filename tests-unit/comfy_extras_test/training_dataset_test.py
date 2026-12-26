from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args
args.cpu = True

from comfy_extras.nodes_dataset import MakeTrainingDataset
from comfy_extras.nodes_train import TrainSampler


@pytest.mark.parametrize("mode", ["standard", "multires", "bucket"])
def test_training_uses_model_latents_once(mode):
    raw = torch.arange(24).reshape(1, 4, 2, 3).float()
    expected = (raw - 1) * 0.25
    model = Mock()
    model.inner_model.process_latent_in.side_effect = lambda x: (x - 1) * 0.25
    model.inner_model.model_sampling.percent_to_sigma.return_value = 1.0
    noise = Mock()
    noise.generate_noise.side_effect = lambda latent: torch.zeros_like(latent["samples"])
    sampler = TrainSampler(None, None, real_dataset=[raw] if mode == "multires" else None,
                           bucket_latents=[raw] if mode == "bucket" else None)
    sampler.fwd_bwd = Mock(return_value=torch.tensor(0.0, requires_grad=True))
    inputs = (model, [None], {}, noise)
    if mode == "standard":
        # The guider already converted this tensor.
        sampler._train_step_standard_mode(*inputs, expected, 1, Mock())
    elif mode == "multires":
        sampler._train_step_multires_mode(*inputs, torch.zeros_like(raw), 1, Mock())
    else:
        sampler._train_step_bucket_mode(*inputs, torch.zeros_like(raw), Mock())

    assert model.inner_model.process_latent_in.call_count == (mode != "standard")
    torch.testing.assert_close(noise.generate_noise.call_args.args[0]["samples"], expected)
    torch.testing.assert_close(sampler.fwd_bwd.call_args.args[3], expected)
