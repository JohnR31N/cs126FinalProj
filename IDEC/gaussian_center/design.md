# Matched center ablation for the final MNIST/SVHN project

Recorded before fitting the fixed-center controls on November 29, 2026.
The adaptive Gaussian method was already selected after inspecting the earlier
three-seed comparison. This addition tests its center adaptation and does not
retroactively make the earlier method selection confirmatory.

## Hypothesis and contrast

An image-dependent center may help reconstruction weighting follow the likely
target region better than a fixed midpoint. The primary contrast is adaptive
Gaussian minus fixed Gaussian, separately on MNIST and SVHN. A nonpositive or
variable contrast will be reported as a limitation of the adaptive component.

## Frozen experiment

- Fit only the missing fixed-Gaussian arm, seeds 0, 1 and 2, on both datasets.
- Reuse the existing IDEC, adaptive Gaussian and Gaussian-times-saliency
  predictions without replacing or selecting runs. Record their source hashes.
- Fixed center: ((W-1)/2, (H-1)/2). Sigma=W/4, weight floor=.25 and mean weight
  one, with identical spatial weights across color channels.
- Apply weights in both AE pretraining and IDEC refinement. Match each dataset's
  existing architecture, scale, sample order, 100 AE epochs, Adam .001,
  batch 256, K-means 20 restarts, 5,600 refinement steps, target interval 140 and
  gamma=.1. Use all official MNIST 60,000/10,000 and SVHN 73,257/26,032 splits.
- Keep digit labels out of model and weight fitting. Use labels only to score
  saved predictions after fitting.
- Report test-Hungarian ACC, NMI and ARI, means and sample SD, all three paired
  differences and cluster occupancy. No seed selection, tuning, early stopping,
  pooled dataset score or significance claim.
- Save initial/final predictions, final test embeddings, cluster centers,
  timings and manifests. Keep large checkpoints local.

The unified runner also exposes uniform, adaptive and adaptive_product arms for
fresh reproduction in a separate directory. Only the fixed arm is newly fitted
for this archived comparison. GPU reruns may vary numerically.
