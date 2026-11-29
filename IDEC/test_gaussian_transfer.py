import numpy as np

from gaussian_transfer_analysis import class_vector, training_mapping
from gaussian_transfer_data import bird_test, protected_rectangle, symbol_test


def test_frozen_training_mapping_works_for_all_200_clusters():
    clusters = np.arange(200, dtype=np.uint8)
    truth = clusters[::-1].copy()
    mapping = training_mapping(clusters, truth, 200)
    test = np.array([199, 128, 0, 128], dtype=np.uint8)
    np.testing.assert_array_equal(mapping[class_vector(test, 4, 200)], [0, 71, 199, 71])
    np.testing.assert_array_equal(class_vector(test[:0], 0, 200), test[:0])


def test_cub_background_edits_handle_edges_and_full_frame_pairs():
    first = protected_rectangle((50, 25, 100, 50), width=200, height=100)
    full = protected_rectangle((0, 0, 200, 100), width=200, height=100)
    assert first == (6, 6, 22, 22) and full == (0, 0, 28, 28)
    clean = np.arange(2 * 784, dtype=np.float32).reshape(2, 784) / (2 * 784)
    changed = bird_test(clean, np.array([first, full], dtype=np.uint8))
    expected = clean.copy().reshape(2, 28, 28)
    expected[0] *= 0.5
    expected[0, 6:22, 6:22] = clean[0].reshape(28, 28)[6:22, 6:22]
    np.testing.assert_array_equal(changed, expected.reshape(2, 784))


def test_detached_symbols_preserve_ink_and_exclude_a_full_image():
    images = np.zeros((2, 28, 28), dtype=np.float32)
    images[0, 11:17, 11:17] = 1
    images[1] = 1
    marked, meta = symbol_test(images.reshape(2, 784))
    np.testing.assert_array_equal(meta["eligible_ids"], [0])
    assert np.any(marked[0] != images[0].ravel())
    np.testing.assert_array_equal(marked.reshape(28, 28)[10:18, 10:18], images[0, 10:18, 10:18])
