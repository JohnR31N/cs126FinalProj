# MNIST transfer of the SVHN 21.90% recipe

**The adaptive Gaussian-times-saliency method reached 82.57% MNIST ACC, below
the matched ordinary IDEC control at 85.93%.** The Gaussian-only multiplier
reached 90.79%. This seed does not support transferring the product's SVHN
improvement to MNIST. All five prespecified arms are reported below.

**Diagnostic follow-up:** [stage controls and two additional seeds](diagnosis/README.md)
locate most of the seed-0 gap before IDEC refinement, while a post-hoc linear
probe confirms that the product embedding still distinguishes 4 and 9. Across
three fresh diagnostic seeds, G averaged 88.49% and G*S 84.78%; the product won
one of three seeds. The original scores below are preserved.

The [complete matched comparison with ordinary IDEC](../mnist_idec/README.md)
now includes its missing MNIST seeds 1/2. Ordinary IDEC averages 85.65 +/- 0.68%
ACC versus 88.49 +/- 2.96% for G. Gaussian's average NMI is slightly lower and
its ARI slightly higher. The original seed-0 table below is unchanged.

## Same method, two datasets

The [design](design.md) and training implementation were committed in `14964d2`
before observing the MNIST outcomes. This transfers the completed
[SVHN pilot](../svhn_gaussian/README.md), with its contrast saliency estimator,
weight formula and weighting during **both pretraining and IDEC refinement**.
It differs from the earlier gradient-saliency and later consensus-saliency studies.

All entries below are seed 0 and use **test-set Hungarian ACC**. The SVHN values
are rescored from the original saved predictions; those models were not refitted.
The older SVHN page leads with a training-derived, frozen label mapping, whose
scores differ. Both conventions are retained in [cross_dataset.csv](cross_dataset.csv).

| Reconstruction weights | MNIST ACC (%) | SVHN ACC (%) |
|---|---:|---:|
| Ordinary IDEC, uniform | 85.93 | 20.29 |
| Saliency only | 86.35 | 18.44 |
| Adaptive Gaussian, no pixel-wise saliency multiplier | **90.79** | 21.69 |
| Fixed Gaussian x saliency | 81.94 | 21.77 |
| Adaptive Gaussian x saliency: the 21.90% recipe | 82.57 | **21.90** |

On MNIST, the product is 3.36 percentage points below ordinary IDEC, 8.22 below
Gaussian alone, and 0.63 above the fixed-center product. Gaussian alone gains
4.86 points over ordinary IDEC, but its NMI is slightly lower. The gains are
descriptive; one seed does not support a t-test or establish stability.

| Method | MNIST NMI | MNIST ARI |
|---|---:|---:|
| Ordinary IDEC | **0.83565** | 0.79471 |
| Saliency only | 0.80950 | 0.76895 |
| Adaptive Gaussian | 0.83228 | **0.80523** |
| Fixed Gaussian x saliency | 0.76894 | 0.70851 |
| Adaptive Gaussian x saliency | 0.77622 | 0.73103 |

Gaussian-only weighting still uses saliency to estimate its center. This arm
does not remove saliency from the algorithm. There is no fixed-Gaussian-only arm
in this five-arm transfer, so 90.79% does not isolate the value of adapting the
center. The training-image centers moved only 0.272 pixels on average from the
image midpoint. Adaptive versus fixed products compare center adaptation within
the product formulation only.

## Protocol and weights

MNIST uses all 60,000 official training images and 10,000 held-out test images,
freshly trained with seed 0. The original **88.10% paper reproduction** instead
uses the authors' pretrained weights and fits/scores all 70,000 images. It is a
separate protocol and is not the baseline for these contrasts. The previous
consensus study's independently fitted full-MNIST IDEC scored 86.05%; this
experiment's freshly fitted 85.93% control is used for every MNIST comparison.
The small between-run difference remains unisolated; fixing the seed is not a
claim of bitwise reproducible fresh training.

The saliency score S is the distance between the image's global mean intensity
and a 5x5 binomial-smoothed pixel. The RGB version uses Euclidean color distance.
This is the existing frequency-tuned contrast estimator, not spectral residual
saliency, a supervised model, or a foreground mask.

For each image, use the saliency centroid and a circular Gaussian:

\[
\mu=\frac{\sum_u S(u)u}{\sum_u S(u)},\qquad
G(u)=\exp\left[-\frac{\|u-\mu\|^2}{2\sigma^2}\right].
\]

The width stays at one quarter of the image width: 7/28 for MNIST, transferred
from 8/32 for SVHN without tuning on the MNIST results. Only the center adapts.
The fixed control uses (13.5, 13.5). A zero saliency map falls back to the midpoint.
Use R=S, G, G_fixed*S or G*S for the four interventions and set

\[
w(u)=0.25+0.75\frac{R(u)}{\operatorname{mean}_u R(u)},\qquad
\mathcal L=\operatorname{mean}_{u,c}\left[w(u)(x_{u,c}-\hat x_{u,c})^2\right]
+0.1\mathcal L_{\mathrm{KL}}.
\]

Zero product maps use uniform weights. Every image has mean weight one, which
preserves the coefficient scale relative to ordinary MSE. Saliency maps are
computed once, frozen and reused; labels are used only after fitting for evaluation.
Each arm starts from the same random seed. Its pretrained parameters and K-means
centers can differ because weighted pretraining is part of the intervention.

The mirrored MLP is 784-500-500-2000-10, with inputs in [0,5.1], 100 AE epochs,
Adam at .001, batch size 256, 20 K-means restarts, 5,600 IDEC updates and target
refresh every 140 updates. No augmentation or background symbols are used during
training. The original IDEC implementation is reused unchanged.

![Fixed first test examples and reconstruction weights](weights.png)

These are the first three test examples, selected without outcome information.
The red cross marks the estimated center. All weight panels share the .25-to-4
display range; values above 4 are clipped for display only. The product concentrates
weight more sharply than the Gaussian alone. Across training images, maximum
weight is 12.91 for the adaptive product versus 2.35 for Gaussian alone. This
suggests a concentration hypothesis for future testing, not a demonstrated cause
of the performance difference.

## Supplementary background robustness

The same completed models were tested on two existing randomized-symbol views
of the 10,000 test digits. Symbols avoid the digit and its one-pixel guard. The
foreground mask is part of this test generator only. Training remains on clean
images, so this test does not demonstrate nuisance memorization during training.

| Method | First symbol view ACC (%) | Redrawn symbols ACC (%) | Cluster flips between views (%) |
|---|---:|---:|---:|
| Ordinary IDEC | 82.81 | 82.57 | 5.67 |
| Saliency only | 81.67 | 81.80 | 6.53 |
| Adaptive Gaussian | **86.96** | **87.08** | **3.94** |
| Fixed Gaussian x saliency | 78.61 | 78.52 | 4.78 |
| Adaptive Gaussian x saliency | 80.09 | 80.22 | 4.39 |

The product changes clusters less often than ordinary IDEC when symbols are
redrawn, while its digit ACC remains lower. Robustness and semantic clustering
quality are separate outcomes. All ten clusters are occupied for every model
and test view, and all recorded embedding variances are nonzero.

## Evidence and reproduction

- [All 15 MNIST score rows](results.csv), [cross-dataset comparison](cross_dataset.csv),
  [all candidate contrasts](contrasts.csv), [background diagnostics](diagnostics.csv).
- [Cluster sizes and embedding variance](details.json), [training times](timing.csv),
  [source/data manifest](results/manifest.json), [map evidence](results/map_evidence.json),
  [training log](training_log.txt), [independent metric verification](verification.json).
- [Training](../mnist_gaussian_study.py), [analysis](../mnist_gaussian_analysis.py),
  [numeric formula tests](../test_mnist_gaussian.py).

Each `results/*_0.npz` stores cluster centers, per-image assignments and 10D
embeddings for training, clean testing and both symbol views. Record files link
the prediction and evaluation SHA-256 hashes. Local model checkpoints are kept
outside Git; public predictions and embeddings suffice for all reported tables.
On the recorded RTX 5080, saliency computation took 0.324 seconds; each model
took about 47-49 seconds for AE/K-means initialization and 16-17 seconds for IDEC
refinement. These timings exclude dataset loading, map construction after saliency,
evaluation and output writing.

From `IDEC/`, with the project's Python dependencies installed, regenerate and
verify the saved results without retraining or downloading image data:

```powershell
python mnist_gaussian_analysis.py --output scratch/mnist_gaussian_analysis
python -m pytest -q
```

The analyzer requires all five models, checks source and artifact hashes,
recomputes every assignment from the stored embeddings/centers, and independently
checks ACC/NMI/ARI for 15 MNIST rows and five old SVHN rows. All 78 repository
tests pass, including exact recovery of the original SVHN formula on 32x32 inputs
and an independent NumPy centroid/Gaussian/weight oracle for 28x28 inputs.

For a fresh fit, use a new output directory:

```powershell
python mnist_gaussian_study.py --output scratch/mnist_gaussian_fit
python mnist_gaussian_analysis.py --results scratch/mnist_gaussian_fit --output scratch/mnist_gaussian_analysis
```

The MNIST loader verifies the official file checksums. `MNIST_CACHE` can point
to an existing cache; `--device cpu` is supported. The report, slides and release
ZIP still describe the earlier five-seed study; this pilot is recorded separately.
