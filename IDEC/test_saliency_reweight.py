import copy

import torch

from idec_final.model import Autoencoder
from saliency_reweight_study import refine, weights_from_map
from varied_study import finetune


def test_weighted_refinement_with_unit_weights_reduces_to_original_idec():
    torch.manual_seed(188)
    images = torch.rand(37, 16)
    model = Autoencoder([16, 8, 3])
    initial = torch.randn(3, 3)
    cfg = dict(lr=.001, batch_size=10, target_interval=2, updates=5, gamma=.1)
    reference = copy.deepcopy(model)
    centers, _ = finetune(reference, initial, images, images, cfg)
    actual = refine(model, initial, images, torch.ones_like(images), cfg)
    torch.testing.assert_close(actual, centers, atol=0, rtol=0)
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_uninformative_map_has_no_spatial_preference():
    maps = torch.tensor([[0, 0, 0, 0], [64, 64, 64, 64], [255, 255, 255, 255]], dtype=torch.uint8)
    torch.testing.assert_close(weights_from_map(maps), torch.ones(3, 4), atol=0, rtol=0)

