# Adaptive Gaussian IDEC: from MNIST to SVHN

The subsequent [completed fixed-center ablation](../gaussian_center/README.md)
retains all 18 outcomes below and adds six fixed-Gaussian fits. Fixed outperforms
adaptive on every SVHN seed. The [final report and reproduction guide](../submission/README.md)
also include the separate three-seed [DEC/IDEC comparison](../svhn_dec/README.md).

**Selected final method:** adaptive Gaussian reconstruction weighting (G).
Saliency estimates the center; Gaussian times pixel-wise saliency (G*S) is a
component comparison. Both datasets below use the same method definition.

**Adaptive Gaussian weighting has higher mean ACC than ordinary IDEC on both
datasets in these three seeds.** MNIST gains 2.84 percentage points and SVHN
gains 3.56 points. The MNIST metric tradeoff matters: mean NMI decreases slightly,
ARI increases slightly, and seed 1 favors ordinary IDEC. This is an exploratory
comparison, not a claim of significant or universal superiority.

This extension fills the missing MNIST ordinary-IDEC seeds 1 and 2. All seven
existing MNIST results and all nine SVHN results are preserved and independently
rescored. The [design](design.md) and runner were committed in `169d589` before
observing the two new fits. The combined table now uses three matched seeds
(0, 1, 2) for **every method on each dataset**.

## From MNIST to SVHN

MNIST provides a clean digit benchmark tied to the original IDEC paper. SVHN
extends the digit-identity task to street-number images with natural background
texture, illumination and color variation, and neighboring digits. The extension
motivates examining what reconstruction preserves when target and surrounding
structure both contribute to image appearance.

**Research statement:** We investigate whether selectively preserving the likely
target region improves deep clustering when images contain irrelevant visual
structure.

**Challenge:** Equal reconstruction pressure can encourage retention of
task-irrelevant features as well as the target digit's structure.

**Philosophy:** Focus on the likely target region and give less importance to
surrounding information.

**Solution:** Weight reconstruction with a Gaussian centered separately for each
image, retaining a nonzero weight everywhere. This introduces a compact-region
prior without requiring digit labels or a foreground mask.

The earlier [controlled MNIST target intervention](../varied/design.md) tests
the cost of reconstructing known irrelevant backgrounds more directly. SVHN
tests whether the proposed weighting is useful on natural images. Its accuracy
improvement does not by itself prove that the embedding discards backgrounds.

## Selected method

Let S_i(u) be the unsupervised contrast at location u: the channel-vector
distance between the smoothed image and its global mean color or intensity.
The existing `visual_map(..., "frequency", ...)` uses a 5-by-5 binomial smoother.
It requires no labels or pretrained semantic model.

The center, Gaussian and reconstruction weights are:

$$
\mu_i = \frac{\sum_u S_i(u)u}{\sum_u S_i(u)},\qquad
G_i(u)=\exp\left(-\frac{\lVert u-\mu_i\rVert_2^2}{2\sigma^2}\right),\qquad
w_i(u)=0.25+0.75\frac{G_i(u)}{\operatorname{mean}_u G_i(u)}.
$$

A zero contrast map uses the image midpoint. The width is fixed at one quarter
of the image width: sigma=7 for MNIST and 8 for SVHN. Only the center adapts.
Each image's spatial weights have mean one and a floor of 0.25; the same weights
repeat across RGB channels. They are computed once and held fixed during
training. S locates the center, with no pixel-wise S multiplier in this method.

For a batch of N images with H-by-W pixels and D channels, refinement minimizes:

$$
\mathcal L = \frac{1}{NHWD}\sum_{i,u,c}
w_i(u)(x_{i,u,c}-\hat x_{i,u,c})^2
+0.1\,\mathcal L_{\mathrm{KL}}.
$$

Here the KL term is averaged over the batch, as in the existing implementation.
Autoencoder pretraining uses the weighted reconstruction term alone. Mean-one
weights preserve the pixel-average normalization, though the actual loss and
gradients still depend on where reconstruction errors occur. The model and
clustering target update remain unchanged. This prior favors a compact region;
contrast can also come from background structure, so the estimated center is
not a verified object location.

Implementation: [contrast maps and weight normalization](../saliency_screen_study.py),
[MNIST Gaussian construction](../mnist_gaussian_study.py),
[SVHN Gaussian construction](../svhn_gaussian_study.py),
[pretraining](../svhn_saliency_study.py) and
[IDEC refinement](../saliency_reweight_study.py).

## Direct comparison

ACC uses test-set Hungarian matching. Values are mean +/- sample SD across
seeds; NMI and ARI are unitless. Deltas are Gaussian minus ordinary IDEC.

| Dataset | Ordinary IDEC ACC (%) | Adaptive Gaussian ACC (%) | Mean difference (pp) | Seeds with higher G ACC |
|---|---:|---:|---:|---:|
| MNIST | 85.65 +/- 0.68 | **88.49 +/- 2.96** | +2.84 | 2/3 |
| SVHN | 18.21 +/- 2.01 | **21.77 +/- 1.26** | +3.56 | 3/3 |

| Dataset | Method | NMI mean +/- SD | ARI mean +/- SD |
|---|---|---:|---:|
| MNIST | Ordinary IDEC | **0.82403 +/- 0.01646** | 0.77908 +/- 0.02200 |
| MNIST | Adaptive Gaussian | 0.81793 +/- 0.01726 | **0.78178 +/- 0.02864** |
| SVHN | Ordinary IDEC | 0.06038 +/- 0.03950 | 0.03171 +/- 0.01984 |
| SVHN | Adaptive Gaussian | **0.10900 +/- 0.00985** | **0.05539 +/- 0.00494** |

The paired ACC differences are +4.96, -0.80 and +4.36 points on MNIST (sample
SD 3.17 points), and +1.40, +2.50 and +6.78 on SVHN (SD 2.84). The variability
does not support describing the gain as present on every MNIST seed. The SD of
paired differences is distinct from the individual-method SDs in the table.
Three exploratory seeds do not establish statistical significance.

## All three methods and individual seeds

G denotes Gaussian weights, with a center estimated from saliency. G*S
additionally multiplies the Gaussian by the pixel-wise saliency score. Both
weighted methods use their weights in pretraining and IDEC refinement.

| Dataset | Seed | Ordinary IDEC ACC (%) | G ACC (%) | G*S ACC (%) |
|---|---:|---:|---:|---:|
| MNIST | 0 | 86.06 | **91.02** | 82.40 |
| MNIST | 1 | **86.03** | 85.23 | 82.50 |
| MNIST | 2 | 84.86 | 89.22 | **89.44** |
| MNIST | Mean | 85.65 | **88.49** | 84.78 |
| SVHN | 0 | 20.29 | 21.69 | **21.90** |
| SVHN | 1 | 18.04 | 20.55 | **20.75** |
| SVHN | 2 | 16.29 | **23.06** | 20.84 |
| SVHN | Mean | 18.21 | **21.77** | 21.16 |

Compared with ordinary IDEC, the product's mean ACC changes by -0.87 points on
MNIST and +2.95 on SVHN. G therefore has the more favorable mean ACC comparison
across these two datasets. This does not prove that the saliency center is the
source of the gain: the matched fixed-Gaussian control is reported in the linked
extension and favors fixed on SVHN. Neither scores nor occupancy alone demonstrate removal of
background information from embeddings.

## Protocol and provenance

The two new fits use `mnist_gaussian_diagnosis.data`,
`svhn_saliency_study.initialize_logged` with all-one weights, and
`saliency_reweight_study.refine` with weights=None. The original IDEC code is
unchanged. MNIST uses all 60,000 training and 10,000 held-out test images, split
order seed 126, scale 5.1 and the mirrored 784-500-500-2000-10 AE. Pretraining
lasts 100 epochs, with Adam .001, batch size 256 and 20 K-means restarts. IDEC
uses 5,600 updates, target refresh every 140 and gamma=.1. All training is clean;
class labels are only used after fitting for evaluation.

MNIST seed 0 is the diagnostic rerun (86.06/91.02/82.40 for IDEC/G/G*S).
The earlier 85.93/90.79/82.57 pilot is preserved in its original directory and
is not counted as an additional seed or substituted selectively. The 88.10%
author-weight paper reproduction fits and scores all 70,000 images; it is a
different protocol and is not the baseline in this held-out table.

SVHN uses the unchanged [three-seed protocol](../svhn_three_seed/README.md),
with 73,257 RGB training and 26,032 test images. Its records are rescored without
any new SVHN fitting. Results are summarized separately by dataset; no aggregate
score pools the two datasets. The training-derived frozen Hungarian accuracy
remains separately named in the CSVs.

The final choice of G was made after reviewing these experiments. Held-out test
scores have been inspected during method development, so this is an exploratory
comparison rather than a new independent confirmation of the selected method.

## Saved evidence and reproduction

- [All 18 final score rows](per_seed.csv), [six method/dataset summaries](summary.csv),
  [within-seed differences](paired.csv), [all contrast summaries](paired_summary.csv).
- [Source/data manifest and inherited hashes](results/manifest.json),
  [verification](verification.json), [mappings and cluster sizes](diagnostics.json),
  [new initial K-means scores](initial_scores.csv), [timings](timing.csv),
  [training log](training_log.txt).
- [Baseline training](../mnist_idec_study.py), [combined analysis](../mnist_idec_analysis.py).
  New NPZ files store train/test assignments, test embeddings and centers.
  Initial and final model checkpoints are kept locally outside Git. Earlier
  prediction files remain in their existing directories, linked by hashes.

From `IDEC/`, regenerate the full comparison without training or downloading
data:

```powershell
python mnist_idec_analysis.py --output scratch/idec_comparison
python -m pytest -q
```

The analysis requires complete grids, validates source and prediction hashes,
recomputes metrics using independent contingency formulas, checks new and reused
MNIST assignments against their embeddings and centers, and verifies the new
initialization records. The matched-summary routine is reused from the tested
SVHN analysis and uses sample SD with one degree-of-freedom correction.

To rerun the two missing baseline fits into a separate folder:

```powershell
python mnist_idec_study.py --output scratch/mnist_idec_fit
python mnist_idec_analysis.py --results scratch/mnist_idec_fit --output scratch/idec_comparison
```

This extends the fixed historical comparison; it does not refit the other
methods or choose a new seed-0 run. The MNIST loader checks official MD5 values.
The two recorded baseline fits took 36.2-38.6 seconds for AE/K-means
initialization and approximately 12.1-12.2 seconds for refinement on the RTX 5080,
excluding loading, scoring and artifact writing.
