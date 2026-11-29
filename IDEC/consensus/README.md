# Consensus saliency: MNIST and SVHN seed-0 pilot

The first test did **not** validate consensus saliency as an improvement over
IDEC. With a common pretrained encoder and clustering initialization, consensus
weighting reduced primary ACC by 0.49 percentage points on MNIST and 0.60 points
on SVHN. This tests weighting during IDEC refinement; it does not test weighted
pretraining or the full proposal with consistency, Gaussian priors or FMix.

The [design](design.md), implementation and initial tests were committed in
`69d8716` before fitting. No parameters were changed after seeing these results.
All eighteen fits use student seed 0. These are screening results, with no
multi-seed significance claim. The archived report and paper reproduction remain
separate from this exploratory study.

## Main datasets

All ACC values below are **test-set Hungarian clustering accuracy**, in percent.
MNIST uses all 60,000 training images and 10,000 held-out test images. SVHN uses
73,257 training and 26,032 test RGB crops, without the extra split. Each dataset's
six methods share one uniform 100-epoch autoencoder and one K-means fit; only the
clustering-stage reconstruction objective changes.

| Method | MNIST ACC | MNIST NMI | MNIST ARI | SVHN ACC | SVHN NMI | SVHN ARI |
|---|---:|---:|---:|---:|---:|---:|
| DEC | 85.47 | 0.8093 | 0.7717 | 19.05 | 0.0909 | 0.0470 |
| IDEC | 86.05 | 0.8353 | 0.7963 | 19.94 | 0.0846 | 0.0430 |
| Single-view SR | 86.29 | 0.7992 | 0.7502 | 19.58 | 0.0862 | 0.0446 |
| Multi-view mean SR | 86.03 | 0.7979 | 0.7481 | 19.98 | 0.0982 | 0.0534 |
| Consensus SR | 85.56 | 0.7953 | 0.7422 | 19.35 | 0.0866 | 0.0447 |
| Spatially shuffled consensus | 86.15 | 0.8368 | 0.7963 | 19.45 | 0.0815 | 0.0405 |

Mean SR is the beta=0 ablation. Consensus SR uses mean times exp(-20 variance).
The variance penalty did not improve either main dataset's ACC over the mean
ablation. Single-view SR's small MNIST ACC increase coincides with substantially
lower NMI and ARI; it is not a consistent metric improvement.

The 86.05% fresh MNIST baseline is **not** a replacement for the archived 88.10%
paper reproduction: that run uses the authors' pretrained weights and fits and
scores all 70,000 images transductively. This run trains a fresh autoencoder and
holds out 10,000 images. The earlier 73.23% mean also belongs to a different,
12,000-image, five-seed training protocol.

SVHN's current baseline is a fresh fit. Its test Hungarian ACC differs from the
earlier pilot's 20.2904% (current 19.9447%), despite matching saved data indices,
configuration and library versions. The source of this numerical refit variation
has not been isolated. New comparisons use the common initialization recorded
within this study; we do not mix old and new baselines. Full training bitwise
reproducibility across runs is not established.
Replaying the current SVHN IDEC fork from its saved initialization in a fresh
process reproduced its centers, all embeddings and all predictions exactly;
see the optional replay audit in `verification.json`. This verifies the
saved-start refinement path; the older refit discrepancy remains unexplained.

[Primary scores](analysis/primary.csv) · [Every split and frozen train-mapping ACC](analysis/all_scores.csv)
· [Within-study contrasts](analysis/contrasts.csv)

## Controlled background diagnosis

This supplemental MNIST experiment trains on the existing 12,000-image marked
training set and tests on 10,000 marked digits. The two random symbols never
touch the digit or its one-pixel guard. Foreground information is used only by
the synthetic renderer and post-training audit, not saliency or model fitting.
The six methods are matched within this protocol. Comparing its scores directly
with the 60,000-image clean protocol would confound background and sample size.

| Method | Marked ACC | Background-redraw prediction flips | Normalized embedding change |
|---|---:|---:|---:|
| DEC | 72.54 | 3.36% | 0.00917 |
| IDEC | 66.79 | 3.22% | 0.00307 |
| Single-view SR | 62.72 | 4.25% | 0.00427 |
| Multi-view mean SR | 62.15 | 4.44% | 0.00430 |
| Consensus SR | 65.26 | 4.28% | 0.00419 |
| Spatially shuffled consensus | 66.20 | 3.87% | 0.00323 |

Here the variance penalty helps relative to mean SR (+3.11 points), but consensus
still trails IDEC (-1.53) and the shuffled control (-0.94). DEC's higher ACC than
IDEC is consistent with a harmful reconstruction constraint in this controlled
setting, but this comparison alone does not identify every part of the mechanism.

The most direct failure of the relevance prior is visible in the actual weights:
consensus gives digit-ink pixels mean weight **1.56855** and changed background
symbol pixels **1.72732**. Mean SR gives 1.57565 and 1.77371 respectively. The
variance penalty reduces background weighting slightly, but still weights those
irrelevant pixels more heavily than the handwriting. Both are above unit weight.
The shuffled control averages approximately one on both regions.

![Fixed first three marked test images and saliency maps](analysis/mnist_marked/map_summary.png)

The saliency estimator can identify stable, distinctive symbols rather than the
desired digit. Brightness/contrast, blur and mild noise need not remove such
background features. This is evidence against this specific SR-plus-augmentation
relevance proxy; it is not proof that all saliency or invariance methods fail.

The linear probes are **inconclusive**, not successful evidence of nuisance
removal. Averaging two symbol slots and two test redraws, shape accuracy is
24.84% for IDEC versus 24.79% for consensus (nominal chance 25%); intensity is
33.32% versus 33.61% (chance 33.33%). Cluster/attribute NMI is also near zero.
Low linear-probe scores do not establish absence of nonlinear nuisance
information. All fits occupy ten clusters and retain nonzero embedding variance;
there is no complete representation collapse, although cluster imbalance varies.

[Background diagnostics](analysis/diagnostics.csv) · [Probe results](analysis/mnist_marked/probes.csv)
· [Per-region weight audit](results/mnist_marked/maps.json) · [Cluster sizes and probe summaries](analysis/details.json)

## Implementation and cost

`consensus_saliency.py` creates the original spectral-residual map and six views:
two brightness/contrast, two Gaussian blur and two Gaussian noise. Every view
keeps the original coordinate system. Scores are normalized consistently and
family-balanced statistics ignore invalid observations. Unsupported locations
receive neutral weights. No augmented image is fed to the clustering optimizer.

The effective reconstruction weight is
`(.25 + .75*C) / mean(.25 + .75*C)`, repeated across channels. It has per-image
mean one; uniform maps recover the original MSE. All weights are frozen. Spatial
shuffling preserves each image's exact weight histogram. This is different from
the older saliency pilot's `.25 + .75*C/mean(C)` formula.

On the local RTX 5080, the shared bank containing single-view and six-view maps
took 1.88 seconds for clean MNIST, 6.58 seconds for SVHN, and 0.36 seconds for
marked MNIST. These are whole-bank measurements, not separate timings for each
map method. Shared AE/K-means initialization took approximately 46, 63 and 10
seconds respectively. Individual refinement forks took 10-16 seconds. Map cache
I/O, dataset loading, prediction export and analysis are outside those timings.
[Recorded timing](analysis/timing.csv)

## Reproduce and inspect

Use the repository's Python environment and `IDEC/requirements.txt`, with PyTorch
installed for the intended CPU or GPU. Run these commands from `IDEC`:

```powershell
python -m pytest -q
python consensus_analysis.py --output scratch/consensus-analysis
python consensus_verify.py --analysis scratch/consensus-analysis --output scratch/consensus-verification.json
python consensus_study.py --datasets mnist svhn mnist_marked --output scratch/consensus-results --svhn-cache .cache/svhn
python consensus_analysis.py --results scratch/consensus-results --output scratch/consensus-rerun
```

Analysis needs only the committed prediction/embedding and metadata files. Fresh
fitting downloads checksum-verified raw data if needed. Full deterministic map
arrays are cached locally in `.cache/consensus`; manifests and their digests are
committed. The map cache is keyed by input, source, settings, device and PyTorch
version. Local initialization checkpoints are created for interrupted-run replay
but are not committed. The training entry point rejects an incompatible existing
output folder.

The analyzer checks source digests, the exact result collection, shared starting
fingerprints, labels/IDs, prediction hashes, and assignments reconstructed from
saved embeddings and centers. `consensus_verify.py` independently computes all
42 ACC/NMI/ARI rows from contingency formulas and checks 48 saved probe rows.
The test suite includes an independent NumPy FFT saliency oracle, exact uniform
IDEC recovery, RGB loss scaling, invalid observation masking, equal family mass,
constant-map fallback and weight-histogram preservation. Geometric augmentation
and inverse coordinate warping are not implemented in this phase.

[Verification record](verification.json) · [Training log](training_log.txt)
· [All SVHN maps](analysis/svhn/maps.png) · [SVHN image views](analysis/svhn/views.png)

The practical next question is whether a better task prior identifies the
central target before using stability to refine its weights. Central weighting
and improved saliency are candidates for a separately matched experiment. This
pilot provides no basis to claim a final successful method or novelty.
