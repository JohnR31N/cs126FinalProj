import numpy as np
import torch

from neighborhood_structure_study import affinity, occlusion_grid, spectral_target
from cluster_feature_selection import nearest


def test_graph_coordinates_match_an_independent_dense_eigensolver():
    x = np.random.default_rng(417).normal(size=(37, 16)).astype(np.float32)
    distance = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(distance, np.inf)
    expected_ids = np.argsort(distance, axis=1)[:, :15]
    ids, squared = nearest(x, x, torch.device("cpu"), same=True)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(squared, np.take_along_axis(distance, ids, axis=1), atol=1e-5)
    graph = affinity(ids, squared)
    codes, info = spectral_target(graph, 3)
    dense = graph.toarray()
    dense = np.maximum(dense, dense.T)
    degree = dense.sum(axis=1)
    normalized = dense / np.sqrt(degree[:, None] * degree[None, :])
    eig, vectors = np.linalg.eigh(normalized)
    assert info["components"] == 1
    oracle = vectors[:, -2:-5:-1] * eig[-2:-5:-1]
    oracle /= np.linalg.norm(oracle, axis=1, keepdims=True)
    # Pairwise products ignore arbitrary eigenvector signs.
    np.testing.assert_allclose(codes @ codes.T, oracle @ oracle.T, atol=5e-7)


def test_occlusion_measures_used_region_and_excludes_self_after_masking():
    class RegionEncoder(torch.nn.Module):
        def forward(self, image):
            return image.reshape(-1, 8, 8)[:, :4, :4].reshape(-1, 16)

    x = np.random.default_rng(512).normal(size=(37, 64)).astype(np.float32)
    images = torch.from_numpy(x)
    encoder = RegionEncoder()
    bank = encoder(images).numpy()
    ids, _ = nearest(bank, bank, torch.device("cpu"), same=True)
    fill = images.mean(0)
    grid = occlusion_grid(images, fill, [encoder, encoder], [bank, bank], torch.device("cpu"), [ids, ids])
    query = np.broadcast_to(encoder(fill[None]).numpy(), bank.shape)
    squared = ((query[:, None] - bank[None]) ** 2).sum(axis=2)
    np.fill_diagonal(squared, np.inf)
    masked = np.argsort(squared, axis=1)[:, :15]
    expected = np.array([1 - len(set(a) & set(b))/15 for a, b in zip(ids, masked, strict=True)])
    np.testing.assert_allclose(grid[:, 0, 0], expected, atol=1e-7)
    assert grid[:, 0, 0].mean() > .1
    np.testing.assert_array_equal(grid[:, 0, 1], 0)
    np.testing.assert_array_equal(grid[:, 1, :], 0)
