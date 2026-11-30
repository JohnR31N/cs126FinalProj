# Fixed versus adaptive Gaussian: matched final ablation

The final comparison contains **24 fits**: MNIST and SVHN, four methods, three
student seeds each. Eighteen existing predictions are retained unchanged. Six
new fixed-center fits complete the missing ablation. The [design](design.md)
and fitting code were committed in `e1860ea` before those six fits.

| Method | MNIST ACC (%) | SVHN ACC (%) |
|---|---:|---:|
| Ordinary IDEC | 85.65 +/- 0.68 | 18.21 +/- 2.01 |
| Fixed Gaussian | 87.70 +/- 2.31 | **22.84 +/- 0.77** |
| Adaptive Gaussian | **88.49 +/- 2.96** | 21.77 +/- 1.26 |
| Gaussian times saliency | 84.78 +/- 4.04 | 21.16 +/- 0.64 |

Values use test-Hungarian ACC and sample SD across seeds 0, 1 and 2. The complete
[summary](summary.csv) includes NMI and ARI. The [individual results](per_seed.csv)
and [paired differences](paired.csv) preserve every outcome.

Adaptive minus fixed ACC is +0.72, -0.64 and +2.28 pp on MNIST (mean +0.79).
On SVHN it is -0.27, -2.80 and -0.16 pp (mean -1.08). Fixed wins all three SVHN
seeds and has higher mean NMI and ARI there. Thus, adaptive Gaussian remains the
selected project method, but is not the best observed SVHN variant. The spatial
weighting has stronger support than a consistent benefit from recentering.

## Matched controls

The fixed Gaussian has center ((W-1)/2, (H-1)/2), sigma=W/4 and weights
`w=.25+.75*G/mean(G)`. Adaptive uses the contrast centroid with identical width
and normalization. Both apply their weights during AE pretraining and IDEC
refinement. The product control normalizes G*S in the same way. Ordinary IDEC
uses uniform weights. [Method equations](../mnist_idec/README.md#selected-method).

The datasets, input scales, data order, architecture and training schedule match
the archived comparison. We use no new augmentation or parameter search. The
final adaptive method had already been selected using earlier test results.
This additional ablation does not make the full study confirmatory.

## Reproduction

From `IDEC/`, verify the old 18 predictions and the six new fits on CPU:

```sh
python gaussian_center_analysis.py --output scratch/center_check
```

The analysis checks source hashes, predictions, evaluation indices, initial
states and nearest-center assignments reconstructed from saved test embeddings.
It independently recomputes ACC/NMI/ARI and summarizes three paired seeds.
[Verification](verification.json), [diagnostics](diagnostics.json),
[initial scores](initial_scores.csv), [new-fit timings](timing.csv),
[contrast means and variability](paired_summary.csv).

Fresh fitting, into a separate directory:

```sh
python gaussian_center_study.py --output scratch/center_refit
python gaussian_center_analysis.py --results scratch/center_refit --output scratch/center_refit_scores
```

The runner also supports `--arms uniform fixed adaptive adaptive_product` and
`--datasets mnist svhn --seeds 0 1 2` for fresh training of all methods. This
archived-table analyzer specifically expects six fixed fits and retains the
historical comparison. Fresh full-grid runs should be scored from their own
predictions rather than silently replacing archived rows. Use
`python gaussian_center_analysis.py --fresh-grid --results scratch/full_refit --output scratch/full_refit_scores`
for a complete fresh 24-model grid. Checkpoints stay local.

See the [final submission guide](../submission/README.md) for setup and PDF builds.
