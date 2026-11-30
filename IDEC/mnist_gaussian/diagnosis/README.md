# Why did Gaussian times saliency lose on MNIST?

**The strongest seed-0 evidence points to the representation and clustering
initialization created by weighted pretraining. It does not support saying that
the encoder simply forgot how to distinguish digits 4 and 9.** This is a
post-hoc diagnosis of the [82.57% product versus 90.79% Gaussian result](../README.md),
not a new selected method or proof of a universal failure mechanism.

The [diagnostic design](design.md) and stage runner were committed in `296020a`
before fitting these controls. The original results remain unchanged. New
seed-0 diagonal scores are 86.06% for ordinary IDEC, 91.02% for G and 82.40% for
G*S, versus the historical 85.93%, 90.79% and 82.57%. These small fresh-fit
differences are retained in [replay_comparison.csv](replay_comparison.csv).

## Where the errors occur

In the original fits, replacing G with G*S caused 899 additional mistakes on
digits 4 and 9, partially offset by improvements on other digits. The overall
difference was 822 mistakes on 10,000 test images. Test Hungarian mappings were
computed separately for each completed clustering.

| True digit | G recall (%) | G*S recall (%) |
|---|---:|---:|
| 4 | 95.82 | 50.61 |
| 9 | 89.30 | 44.20 |

Both product clusters contain many examples of both digits. This is a class
mixing failure, not all samples collapsing into one cluster. All ten clusters
are occupied. The comparison with **ordinary IDEC** is different: ordinary
IDEC also mixes 4 and 9; the product's additional 336 errors relative to it are
led by digits 5 (132 additional errors) and 7 (85). The full
[per-digit counts](per_digit.csv) and [two contrast decompositions](per_digit_changes.csv)
avoid attributing every comparison to the same digit pair.

![Original test confusion matrices](confusion.png)

## Digit information is still available in the representation

We froze each original encoder's saved embeddings and fitted a standardized
linear logistic classifier on training labels, then evaluated the official test
split. This is a **supervised diagnostic after clustering**, not the proposed
unsupervised method or a clustering score. C=1 was fixed without a search.

| Original encoder | All-digit linear probe (%) | 4/9-only linear probe (%) |
|---|---:|---:|
| Ordinary IDEC | 96.41 | 97.34 |
| G | 95.78 | 98.84 |
| G*S | 95.07 | 97.74 |

The product retains information that a simple classifier can use to separate
4 and 9. Its clustering is much worse at that distinction. A probe does not
prove that all useful structure is preserved, but rules out complete loss of
the distinguishing information as an explanation for the approximately 45-point
4/9 recall gap. Higher clustering ACC for G also does not imply a uniformly
better representation: its all-digit linear probe trails ordinary IDEC.

## Cross the two training stages

For each row, the same exact pretrained parameters and K-means centers were
copied into all three columns. Only the refinement weights changed. Every fork
records and checks its initial-state hash. Between rows, pretraining weights
change both the encoder and its resulting K-means initialization.

| Pretraining weights | Initial K-means ACC (%) | Uniform refinement | G refinement | G*S refinement |
|---|---:|---:|---:|---:|
| Uniform | 82.43 | 86.06 | 86.12 | 86.62 |
| G | 89.31 | 92.95 | 91.02 | 90.43 |
| G*S | 80.94 | 85.45 | 84.15 | 82.40 |

All numbers use seed 0 and the same held-out test protocol. The largest G versus
G*S difference already exists before IDEC refinement (89.31 versus 80.94).
With the G initialization held fixed, switching refinement from G to G*S costs
0.59 points, much smaller than the 8.62-point fresh diagonal gap. With the
uniform initialization, G*S refinement increases ACC by 0.56 points. It is
therefore incorrect to describe product weighting as invariably harmful during
refinement. Ordinary refinement also partly recovers the G*S initialization
(85.45 versus 82.40), so both the starting geometry and later objective matter.

The 92.95% cell is a diagnostic result found after seeing the original failure.
It is not a validated replacement: this complete 3x3 grid was run for one seed
only. This experiment does not separately isolate the encoder geometry from the
K-means center-selection step within initialization.

## Weighting mechanism and sensitivity

The estimator measures smoothed intensity contrast with the global image mean;
it is not a semantic importance map. G*S changes which image errors dominate
reconstruction. [Weight concentration](weight_concentration.csv) reports the
effective pixel count `(sum w)^2 / sum(w^2)`, mass assigned to the largest 79
weights, and intensity-group weight mass for all 60,000 training images.
Dark (x<=.05), dim (.05<x<.5) and bright (x>=.5) are diagnostic intensity bins;
they are not ground-truth relevant/irrelevant feature annotations.

| Diagnostic | G | G*S |
|---|---:|---:|
| Mean effective pixels out of 784 | 606.8 | 330.6 |
| Weight mass on top 79 pixels (%) | 21.15 | 41.55 |
| Weight mass on bright pixels (%) | 21.37 | 45.38 |
| Test bright-pixel reconstruction MSE | 0.05267 | 0.04199 |
| Test dim-pixel reconstruction MSE | 0.05005 | 0.05924 |

Bright pixels occupy 13.23% of the training image area. The product concentrates
the objective more strongly there. It reconstructs bright test pixels better,
while dim-pixel MSE increases by 18.36%. This is consistent with a tradeoff in
what gets reconstructed, not evidence that a particular boundary or semantic
feature caused the ACC loss. The reconstructions still visibly retain the digits.

The [gradient summaries](gradient_summary.csv) compare all three losses on the
same encoder, input batches and clustering target. Mean weight one preserves
the coefficient convention, but does not force equal losses or gradient norms.
The eight fixed training batches are a local diagnostic at initialization;
they do not characterize gradients over the full optimization trajectory.
At the G-pretrained initialization, median reconstruction-gradient norm across
the eight batches rises from 1.061 with G to 2.177 with G*S, and the median
cosine between those gradients is .425. At the G*S-pretrained initialization,
the ordering of these norms reverses; the finding is conditional on the model,
not a claim that product weights always produce larger gradients.

[Reconstruction errors](reconstruction_errors.csv) use the original saved
models and squared error on the [0,1] image scale. All original test predictions
were checked against the checkpoint before reconstruction analysis. The first
three examples per digit where G is right and G*S is wrong are visualized below;
these are explicitly failure-selected examples, not representative samples.

![Failure-selected examples and reconstructions](failure_examples.png)

The unchanged G/G*S recipes were additionally run at seeds 1 and 2. See
[all three paired results](seed_comparison.csv) and the [descriptive summary](repeat_summary.json).
Use the freshly fitted seed-0 diagonal once; do not count the historical run as
another independent seed. These runs check initialization sensitivity. They
do not constitute a confirmatory significance test or justify selecting a new
configuration on the repeatedly inspected test set.

| Seed | G ACC (%) | G*S ACC (%) | G*S minus G (pp) |
|---|---:|---:|---:|
| 0, fresh diagnostic fit | 91.02 | 82.40 | -8.62 |
| 1 | 85.23 | 82.50 | -2.73 |
| 2 | 89.22 | 89.44 | +0.22 |
| Mean | 88.49 | 84.78 | -3.71 |

The product is lower in two seeds and slightly higher in the third. The sample
SD of the paired differences is 4.50 points. Its 82.57% historical score is not
a fixed performance ceiling, and the seed-0 gap should not be generalized as a
stable eight-point penalty. This diagnosis originally lacked ordinary IDEC
seeds 1/2. They are now completed in the [separate matched comparison](../../mnist_idec/README.md),
where ordinary IDEC averages 85.65% MNIST ACC. This diagnostic table remains the
original two-weighting-method comparison.

The supported interpretation is that this weighting changes the geometry and
optimization path used by unsupervised clustering, with most of the seed-0 gap
established during pretraining/initialization. Strong weight concentration is a
plausible contributor, not an isolated causal finding. We have not yet crossed
spatial weighting with a matched-gradient or concentration control. This clean
MNIST diagnosis also does not prove a background-memorization mechanism on SVHN.

## Evidence and reproduction

- [Stage scores](stage_scores.csv), [stage/fork verification](stage_verification.json),
  [per-image summary verification](summary_verification.json),
  [checkpoint verification](checkpoint_verification.json), [training log](training_log.txt).
- [Raw stage predictions and records](results/), [linear probes](linear_probes.csv),
  [saved probe parameters and predictions](probe_predictions.npz), [confusion counts](confusions.json).
- Per-image `*_weight_statistics.npz` and `*_reconstruction_errors.npz` permit
  independent recovery of all weight and error summaries. `failure_examples.npz`
  stores the example inputs, weights and reconstructions.

From `IDEC/`, rescore the saved public evidence without retraining or downloading
image data:

```powershell
python mnist_gaussian_diagnosis_analysis.py --mode stages --output scratch/mnist_diagnosis
python mnist_gaussian_diagnosis_analysis.py --mode probes --output scratch/mnist_diagnosis
python mnist_gaussian_diagnosis_verify.py
python -m pytest -q
```

For fresh training, with the project's verified MNIST cache:

```powershell
python mnist_gaussian_diagnosis.py --output scratch/mnist_diagnosis_fit
python mnist_gaussian_diagnosis_analysis.py --mode stages --results scratch/mnist_diagnosis_fit --output scratch/mnist_diagnosis
```

The original checkpoint/image audit can be rerun with
`python mnist_gaussian_diagnosis_analysis.py --mode images` when the exact local
`mnist_gaussian/results/*_0.pt` files are available. These original model weights
are not in Git. The public saved evidence and verifier do not need them. New
diagnostic initial checkpoints are also local; their per-image predictions,
centers, state fingerprints and source manifest are public. No class label enters
the AE, saliency estimator, K-means or IDEC training.
