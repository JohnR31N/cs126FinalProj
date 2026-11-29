# SVHN: Gaussian-discounted saliency, seed 0

**The adaptive Gaussian product improved this seed's test ACC from 19.54% to 21.90%.** Saliency alone reached 17.33%. This supports further investigation of a location prior in the present recipe, while absolute clustering quality remains weak. One seed does not establish significance or stability.

**Three-seed follow-up:** [the fixed recipe at seeds 0/1/2](../svhn_three_seed/README.md)
is now complete, retaining the original seed-0 predictions. Mean test-Hungarian
ACC is 18.21 +/- 2.01% for ordinary IDEC, 21.77 +/- 1.26% for Gaussian and
21.16 +/- 0.64% for Gaussian times saliency. The product's ACC differences from
Gaussian are +0.21, +0.20 and -2.22 percentage points. Its NMI/ARI means are
slightly higher. The seed-0 results and original mapping convention below remain
unchanged.

**MNIST follow-up:** the [same recipe transferred to full MNIST](../mnist_gaussian/README.md)
reached 82.57% ACC versus 85.93% for ordinary IDEC; Gaussian alone reached 90.79%.
The product's improvement did not transfer in that seed. The linked cross-dataset
table consistently uses test-Hungarian ACC; this page's main table retains its
original training-derived mapping, as specified below.

The underlying Gaussian-times-saliency idea was already tested earlier in this project on MNIST and USPS; see [the earlier implementation](../adaptive_saliency_study.py). This extension tests a different saliency estimator, center estimate and weight-floor placement on full RGB SVHN. It is not a new claim for the combination itself. Its [design](design.md) was committed in `2759961` before fitting the three new students. The preceding saliency-only results were already known, so this is sequential exploratory development on the same test split.

## Multiplying a saliency score by a position ratio

Let S_i(u) be the nonnegative RGB contrast saliency score. Compute a per-image center and a Gaussian ratio:

\[
\mu_i=\frac{\sum_u S_i(u)u}{\sum_u S_i(u)},\qquad
G_i(u)=\exp\left(-\frac{\|u-\mu_i\|^2}{2\sigma^2}\right),\quad\sigma=8.
\]

The adjusted score is R_i(u)=S_i(u)G_i(u). At the continuous Gaussian center the ratio is one, and it decreases with distance. A central saliency score of .8 multiplied by 1 remains .8; a peripheral score of .9 multiplied by .2 becomes .18. A low-saliency central pixel still has a low product score. Normalization changes the common scale, not these within-image ratios.

Use reconstruction weights w_i(u)=.25+.75 R_i(u)/mean(R_i), repeated over RGB channels. This preserves mean weight one and keeps a small reconstruction floor everywhere. A zero saliency map uses the image center and uniform product weights. The width is fixed; only the center adapts. A salient distractor can pull the centroid away from the intended character, so the estimated center is not a verified object location.

Three new arms use the same weighted reconstruction during both AE pretraining and IDEC refinement:

- `adaptive`: Gaussian weights only, with the center estimated from saliency. It removes the pixel-wise saliency multiplier but still uses saliency to locate the center.
- `fixed_product`: saliency multiplied by a Gaussian centered at (15.5,15.5).
- `adaptive_product`: saliency multiplied by a Gaussian centered at each image's saliency centroid.

The input images, reconstruction targets and KL coefficient are unchanged. No test-time mask, augmentation, added noise, class label or object mask is used for training. The earlier two baselines are reused exactly, with their assignment hashes checked. The [preceding pilot](../svhn_saliency/README.md) describes the RGB contrast estimator and full training protocol.

## Results

All comparisons use student seed 0, 73,257 official training images and 26,032 test images. Main ACC freezes the training-derived Hungarian mapping before test evaluation. NMI and ARI are not percentages.

| Method | Test ACC (%) | Change vs ordinary (pp) | NMI | ARI |
|---|---:|---:|---:|---:|
| Ordinary IDEC, reused | 19.5375 | 0.0000 | 0.09701 | 0.05265 |
| Saliency only, both phases, reused | 17.3287 | -2.2088 | 0.06417 | 0.02506 |
| Adaptive Gaussian, without saliency multiplier | 21.2085 | +1.6710 | 0.11067 | 0.05761 |
| Fixed Gaussian x saliency | 21.2162 | +1.6787 | 0.11997 | 0.05338 |
| Adaptive Gaussian x saliency | 21.8961 | +2.3586 | 0.12568 | 0.07716 |

The requested product outperformed saliency alone by 4.5675 points, adaptive Gaussian alone by .6876 points, and fixed Gaussian times saliency by .6799 points. NMI and ARI also increased in all four contrasts. These are descriptive differences, not statistical significance tests. The absolute ACC remains close to the 19.5874% majority-class diagnostic, and the current fully connected representation does not cluster digit identity well enough to claim the underlying problem is solved.

Under the alternative test-Hungarian convention, the five ACCs are 20.2904%, 18.4427%, 21.6887%, 21.7694% and 21.8961%. The ordering of the three Gaussian variants is unchanged, but the adaptive-versus-fixed product gap is only .1268 points under this convention. Do not mix the two mapping conventions or treat either one-seed contrast as stable.

The training-image Gaussian centers moved an average of 1.424 pixels from the geometric image center. Mean (x,y) was (15.482,15.621); coordinate SD was (1.474,.871). This modest movement is consistent with the similar fixed and adaptive product maps, but does not explain the performance difference causally.

![Fixed test images and all weighting variants](weights.png)

The figure shows the first four official test images, not examples selected by accuracy. Every weight panel uses the same display range, .25 to 3+. The red marker is the estimated saliency centroid. Peripheral salient features receive less weight in the product maps. There is no annotated background mask or clean counterpart in this experiment, so this visualization and the ACC differences do not prove that irrelevant-background reconstruction caused the original failure.

## Evidence and reproduction

- [All scores](results.csv), [four descriptive contrasts](contrasts.csv), [cluster sizes and mappings](diagnostics.json).
- [Manifest](results/manifest.json), [map/center evidence](results/map_evidence.json), [training log](training_log.txt).
- `results/*_0.npz` contains all new training/test cluster IDs. The parent study supplies the unchanged evaluation metadata and baseline predictions. `preview.npz` stores all 16 fixed-example centers and weight maps.
- [Training](../svhn_gaussian_study.py), [analysis](../svhn_gaussian_analysis.py), [numeric tests](../test_svhn_gaussian.py).

From `IDEC/`, rescore the saved records:

```powershell
python svhn_gaussian_analysis.py
```

For a fresh training run using the verified official SVHN files:

```powershell
python svhn_gaussian_study.py --cache .cache/svhn --output scratch/svhn_gaussian
python svhn_gaussian_analysis.py --results scratch/svhn_gaussian --output scratch/svhn_gaussian_analysis
```

The runner verifies that the recomputed full saliency array matches the parent's saved digest before any student fit. The source manifest links the exact previous inputs, source version and baseline predictions. Validation passed 64 repository tests and an independent NumPy centroid/Gaussian oracle for all saved preview maps; all five ACCs were independently recomputed from the saved cluster IDs. No five-seed run or t-test was performed, and the published final project report remains unchanged.
