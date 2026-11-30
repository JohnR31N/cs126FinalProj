# SVHN: three paired DEC and IDEC starts

**IDEC has higher ACC in all three paired seeds.** These runs do not support
claiming that removing reconstruction improves SVHN digit clustering.

| Seed | DEC ACC (%) | IDEC ACC (%) | IDEC minus DEC (pp) |
|---|---:|---:|---:|
| 0 | 19.61 | 19.81 | +0.20 |
| 1 | 17.74 | 18.25 | +0.51 |
| 2 | 14.89 | 15.84 | +0.95 |
| Mean +/- sample SD | 17.41 +/- 2.38 | 17.97 +/- 2.00 | +0.55 +/- 0.38 |

| Method | NMI mean +/- SD | ARI mean +/- SD |
|---|---:|---:|
| DEC | 0.05802 +/- 0.03084 | 0.02811 +/- 0.01757 |
| IDEC | 0.06087 +/- 0.03640 | 0.03042 +/- 0.01722 |

IDEC improves NMI in two seeds and ARI in one. We report no significance claim.
All methods occupy ten test clusters. The [full-precision rows](per_seed.csv),
[summaries](summary.csv), [paired differences](paired.csv) and
[contrast variability](paired_summary.csv) retain all outcomes.

## What this comparison isolates

For each seed, one ordinary uniform autoencoder and one K-means fit supply the
**exact same pretrained weights and cluster centers** to both forks. Their
starting fingerprints are identical. DEC uses .1 KL alone during refinement.
IDEC adds uniform pixel MSE. The KL coefficient, Adam optimizer, batches,
update count and target refresh are identical. DEC still has reconstruction
during AE pretraining. Its decoder remains unchanged during refinement.

Full official SVHN RGB training/test splits, no extra data, no labels in fitting,
100 AE epochs, 20 K-means restarts, 5,600 refinement steps, batch 256, Adam .001,
target interval 140 and student seeds 0/1/2 match the existing schedule. The
[design](design.md) and runner were committed in `aa1431a` before fitting.

This is a fresh paired study. Its 17.97% IDEC mean is separate from the 18.21%
archived baseline used in the Gaussian table. Neither outcome replaces the
other. The older seed-0 consensus pilot (DEC 19.05%, IDEC 19.94%) is also retained.
Fresh fitting is not established as bitwise reproducible.

Reconstruction can help overall even if some preserved information is irrelevant.
The result motivates improving what reconstruction emphasizes. The separate
Gaussian comparison supports spatial weighting, but neither accuracy gain
alone proves that the embeddings discard SVHN background information.

## Verify and reproduce

From `IDEC/`, score all saved predictions on CPU without data downloads:

```sh
python svhn_dec_analysis.py --output scratch/dec_check
```

The analyzer checks source hashes, paired starting fingerprints, decoder hashes,
the data indices, all six prediction records and three initial states. It
independently recomputes ACC/NMI/ARI and verifies test assignments using saved
embeddings and centers. [Verification](verification.json),
[diagnostics](diagnostics.json), [initial scores](initial_scores.csv),
[timings](timing.csv).

Fresh fitting and scoring, with a separate output:

```sh
python svhn_dec_study.py --output scratch/dec_refit --device cuda
python svhn_dec_analysis.py --results scratch/dec_refit --output scratch/dec_refit_scores
```

Checkpoints remain local. The public NPZ/JSON files contain the evidence needed
for rescoring. See the [submission guide](../submission/README.md) for dependencies.
