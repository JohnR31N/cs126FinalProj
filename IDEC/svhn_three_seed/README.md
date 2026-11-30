# SVHN: three matched seeds for the fixed Gaussian-saliency recipe

This completes seeds **0, 1 and 2** for ordinary IDEC, adaptive Gaussian (G), and
adaptive Gaussian times saliency (G*S). The three seed-0 predictions, including
the historical 21.8961% product result, are copied byte-for-byte from the earlier
studies. Six new fits supply seeds 1 and 2. No old result is overwritten.

The [design](design.md) and training code were committed in `a3bac5c` before the
new outcomes were observed. Hyperparameters and method definitions are frozen
to the original SVHN recipe; the subsequent MNIST diagnosis does not change
the objective or training stages used here.

**Both weighting methods exceeded ordinary IDEC ACC in all three seeds.** G had
the higher mean ACC (21.77% versus 21.16% for G*S), while G*S had slightly higher
mean NMI and ARI. The extra pixel-wise saliency multiplier did not provide a
consistent ACC gain across seeds.

The [combined MNIST + SVHN comparison with IDEC](../mnist_idec/README.md) now
also contains a complete three-seed MNIST baseline. It reuses all SVHN outcomes
below unchanged.

## Scores and uncertainty

The primary metric is **test-set Hungarian ACC**, consistently applied to all
nine completed fits. NMI and ARI are unitless. Means and sample standard
deviations use exactly three matched student seeds, not images as replicates.
[Per-seed results](per_seed.csv), [means and sample SD](summary.csv),
[within-seed contrasts](paired.csv) and [contrast summaries](paired_summary.csv)
retain all outcomes. Positive paired differences mean the first named method
has the higher metric. No significance test or p-value is reported for this
exploratory extension.

| Method | Seed 0 ACC (%) | Seed 1 ACC (%) | Seed 2 ACC (%) | Mean +/- sample SD (%) |
|---|---:|---:|---:|---:|
| Ordinary IDEC | 20.29 | 18.04 | 16.29 | 18.21 +/- 2.01 |
| Adaptive Gaussian (G) | 21.69 | 20.55 | **23.06** | **21.77 +/- 1.26** |
| Adaptive Gaussian x saliency (G*S) | **21.90** | **20.75** | 20.84 | 21.16 +/- 0.64 |

| Method | NMI mean +/- sample SD | ARI mean +/- sample SD |
|---|---:|---:|
| Ordinary IDEC | 0.06038 +/- 0.03950 | 0.03171 +/- 0.01984 |
| G | 0.10900 +/- 0.00985 | 0.05539 +/- 0.00494 |
| G*S | **0.11078 +/- 0.01293** | **0.05997 +/- 0.01491** |

Within each matched seed, G minus ordinary IDEC ACC is +1.40, +2.50 and +6.78
percentage points (mean +3.56, sample SD 2.84). G*S minus ordinary IDEC is +1.61,
+2.70 and +4.55 points (mean +2.95, sample SD 1.49). Both methods also exceed
ordinary IDEC NMI and ARI in each seed.

G*S minus G ACC is **+0.21, +0.20 and -2.22** points (mean -0.61, sample SD 1.40).
The small seed-0 advantage therefore did not translate into a higher mean ACC.
NMI and ARI favor the product on average, so the metrics do not identify a
uniform winner between the two weighted methods. All nine fits occupy all ten
clusters. Absolute digit clustering accuracy remains low; these results do not
by themselves establish that the models discarded irrelevant background features.

The earlier SVHN page also reports accuracy using a training-derived frozen
label mapping. That is a different evaluation convention. It remains available
as the explicitly named `train_mapped_acc_pct` column in this extension; do not
combine it with test-Hungarian scores. Training labels determine that secondary
mapping only after model fitting and never enter the clustering objective.

![Per-seed scores and mean with sample standard deviation](three_seed_results.png)

## Fixed protocol

- Full official SVHN RGB split: 73,257 training and 26,032 held-out test images;
  no extra split. Raw file MD5/SHA-256 values are checked against the earlier
  study. Training-order seed is 126; student seeds are 0/1/2.
- NCHW flattening, inputs uint8/50, mirrored 3072-500-500-2000-10 MLP, 100 AE
  epochs, Adam .001, batch size 256 and K-means with 20 restarts.
- IDEC refinement uses 5,600 updates, target refresh every 140 and gamma=.1.
  Uniform reconstruction is ordinary IDEC. The other two methods apply their
  weights during **both** AE pretraining and IDEC refinement.
- Saliency S is the existing unsupervised smoothed RGB contrast with the image's
  global mean color. It is not spectral residual saliency or a learned semantic
  saliency estimator. The full training-map digest matches the seed-0 pilot.
- The center is the saliency centroid, with midpoint fallback for a zero map.
  The Gaussian width remains sigma=8. Only its center adapts.
- G uses R=G, and G*S uses R=G*S. Both set w=.25+.75*R/mean(R), repeat the
  same spatial map over the three channel planes, and preserve mean weight one.
  A zero product uses uniform weights. G still uses saliency to locate its center.

The images, targets and KL loss are unchanged. There is no added augmentation,
noise, background mask, label supervision, validation-based selection, early
stopping or new parameter search. Methods share the student seed but intentionally
have different pretrained states and K-means centers because pretraining is part
of the intervention. All ten target classes are used only for evaluation.

## Evidence and reproduction

- [Source/environment manifest](results/manifest.json), [map and weight digests](results/map_evidence.json),
  [metric verification](verification.json), [cluster sizes/mappings](diagnostics.json),
  [initial K-means scores for the six new fits](initial_scores.csv),
  [new-fit timings](timing.csv), [training log](training_log.txt).
- [Training entry point](../svhn_three_seed_study.py), [analysis](../svhn_three_seed_analysis.py),
  [RGB-layout and matched-statistic tests](../test_svhn_three_seed.py).
- `results/*_0.npz` contains the unchanged historical assignments and has a record
  explicitly marking it reused. The seed-1/2 records contain final assignments,
  cluster centers and all training/test 10D embeddings. `initial_*.npz` contains
  pre-refinement assignments, centers and test embeddings for the six new fits.
- Initial and final model checkpoints are retained locally and excluded from
  Git. Public predictions/embeddings suffice to regenerate every reported score.
  Timing is reported only for the new fits; missing historical timings are not
  imputed. Saliency is computed once and then reused across methods and seeds.

The recorded RTX 5080 runs took 48.2-71.0 seconds for AE/K-means initialization
and 13.5-19.3 seconds for refinement per new fit. One-time saliency computation
took 0.287 seconds. These are execution timings, excluding loading, hashing,
prediction and artifact writing; they are not a controlled speed benchmark.

From `IDEC/`, with the project's Python dependencies, verify and regenerate the
public results on CPU without downloading data or retraining:

```powershell
python svhn_three_seed_analysis.py --output scratch/svhn_three_seed_analysis
python -m pytest -q
```

The analyzer requires the exact nine-fit grid and six initialization records,
checks source and file hashes, verifies copied seed-0 artifacts, independently
recomputes ACC/NMI/ARI, and checks the new assignments against the stored
embeddings and centers. Its matched-summary test uses an analytic fixture to
catch incorrect seed pairing and population-versus-sample SD.

To repeat the extension into a new directory:

```powershell
python svhn_three_seed_study.py --cache .cache/svhn --output scratch/svhn_three_seed_fit
python svhn_three_seed_analysis.py --results scratch/svhn_three_seed_fit --output scratch/svhn_three_seed_analysis
```

The runner verifies/downloads the official files as needed and extends the
archived seed-0 records with fresh seeds 1/2; it does not refit seed 0. Fixed seeds
do not guarantee bitwise-identical fresh GPU training. The original
[saliency study](../svhn_saliency/README.md) and [Gaussian study](../svhn_gaussian/README.md)
retain the code and provenance for that historical seed.
