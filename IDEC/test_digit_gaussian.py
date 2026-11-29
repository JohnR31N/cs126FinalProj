import numpy as np

from digit_gaussian_analysis import holm, paired


def test_holm_preserves_input_order_and_monotonicity_with_ties():
    np.testing.assert_allclose(holm([.04, .009, .01, .4]), [.08, .036, .036, .4])
    np.testing.assert_allclose(holm([.003, .003, 1]), [.009, .009, 1])


def test_paired_test_uses_five_differences_and_reverses_with_the_contrast():
    left = np.array([1., 2., 3., 4., 5.])
    right = np.zeros(5)
    forward = paired(left, right)
    backward = paired(right, left)
    assert forward["n"] == 5 and forward["df"] == 4
    np.testing.assert_allclose(forward["t"], 3*np.sqrt(2))
    np.testing.assert_allclose(forward["ci95_low"], 3-2.7764451051977987/np.sqrt(2))
    np.testing.assert_allclose([backward["t"], backward["ci95_high"], backward["p_raw"]],
                               [-forward["t"], -forward["ci95_low"], forward["p_raw"]])
