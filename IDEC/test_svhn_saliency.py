import numpy as np
import torch
from threadpoolctl import threadpool_limits

from saliency_reweight_study import initialize
from saliency_screen_study import visual_map, weights_from_map
from svhn_saliency_study import initialize_logged


def test_logged_initialization_matches_existing_training_path():
    torch.manual_seed(191)
    images = torch.rand(37, 16)
    weights = torch.rand_like(images)+.25
    cfg = dict(dims=[16, 8, 3], lr=.001, pretrain_epochs=2, batch_size=10, clusters=3, kmeans_restarts=2)
    with threadpool_limits(4):
        reference, reference_centers = initialize(images, weights, cfg, 0)
        actual, actual_centers = initialize_logged(images, weights, cfg, 0, "test")
    torch.testing.assert_close(actual_centers, reference_centers, atol=0, rtol=0)
    for a, b in zip(actual.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_rgb_weights_repeat_at_matching_spatial_pixels():
    x = torch.zeros(1, 3, 32, 32)
    x[:, 0, 9:17, 5:13] = 5.1
    s = visual_map(x.flatten(1), "frequency", (3, 32, 32))
    w = weights_from_map(s).repeat(1, 3).reshape(1, 3, 32, 32)
    assert w[0, 0, 12, 8] > w[0, 0, 25, 25]
    np.testing.assert_array_equal(w[:, 0].numpy(), w[:, 2].numpy())
    torch.testing.assert_close(w.mean(), torch.tensor(1.))
