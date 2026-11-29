# Saliency-only reconstruction weighting

The prior is that regions highlighted by a saliency estimator deserve more reconstruction effort. Unsupervised training does not provide a ground-truth relevance mask, so this prior must be evaluated through its effects and matched controls. The principle is **focus reconstruction on the image regions most likely to contain useful content**.

This study removes the explicit Gaussian factor while holding the existing neighborhood-saliency maps fixed. It tests the requested alternative directly. It does not establish whether every possible saliency estimator would behave the same way.

## Map and objective

Two ordinary autoencoders, pretrained without labels, estimate neighbors of each clean training image. Temporarily replacing a 4-by-4 region with the training mean reveals how much that region affects the shared neighbors. Greater change gives greater saliency. The 7-by-7 grid is interpolated to 28-by-28, squashed and quantized as specified in the [map study](../neighborhood_structure/design.md). Saliency measures the teachers' sensitivity; it does not directly reveal the intended class semantics.

For each image i and pixel p, let S_i(p) be the saved score on a 0–1 scale. Use

```math
w_i(p)=\frac{\varepsilon+S_i(p)}
{\varepsilon+\frac1d\sum_q S_i(q)},\qquad \varepsilon=0.5,
```

```math
L_{\mathrm{rec}}=\frac{1}{Nd}\sum_{i,p}w_i(p)\bigl(x_i(p)-g(f(x_i))(p)\bigr)^2,
\qquad L=L_{\mathrm{rec}}+0.1\,\mathrm{KL}(P\|Q).
```

The average weight is one for every image. The floor matches the saliency factor of the earlier Gaussian product. Low-score regions are downweighted, not removed. The encoder still receives the complete original image.

Two schedules isolate the stage of the intervention:

- **Pretraining only:** weighted autoencoder pretraining followed by ordinary IDEC with uniform pixel reconstruction.
- **Both stages:** the same weighted pretraining, followed by weighted reconstruction during IDEC optimization.

Each schedule pair starts from identical pretrained parameters and K-means centers. Repeat both schedules using maps reassigned to other images through a fixed derangement. The controls preserve the map distribution while breaking its alignment with the input.

## Protocol and interpretation

The [design](design.md) was committed as `f72ebba` before fitting these 20 new students. All four arms use USPS seeds 0–4, the same 7,291 fitting images, 100 pretraining epochs and 5,600 joint updates. Training sees original images only. Original test accuracy uses 2,007 images; the detached-symbol diagnostic uses the fixed eligible subset of 1,596. The clean-to-marked difference is computed within that same subset.

Compare against freshly fitted ordinary IDEC, the released adaptive Gaussian without saliency, and the Gaussian multiplied by these exact neighborhood-saliency maps. Eight contrasts times two accuracy endpoints give 16 two-sided paired t-tests, df = 4, with one Holm correction and pointwise 95% confidence intervals. This is a separate exploratory family from the earlier neighborhood study. It does not correct for every experiment considered in the project. Teacher maps are fixed across the five student seeds.

[Per-seed scores](per_seed.csv), [means and sample standard deviations](summary.csv), and [all tests](paired_tests.csv) preserve the outcomes and the exact assignment files. Each source manifest records training code, map and metadata hashes. A CPU numerical test confirms that unit weighting gives identical parameter updates to the original IDEC loop.

## Results

USPS accuracy is mean ± sample standard deviation over five student seeds. Matched loss is a mean in percentage points.

| Method | Original ACC (%) | Marked ACC (%) | Matched loss |
|---|---:|---:|---:|
| Ordinary IDEC, fresh fit | 69.49 ± 1.32 | 66.37 ± 0.80 | 4.15 |
| Saliency only, pretraining | 69.22 ± 1.36 | 66.70 ± 1.35 | 2.93 |
| Saliency only, both stages | 68.56 ± 0.63 | 65.09 ± 1.15 | 3.56 |
| Shuffled saliency, pretraining | 69.69 ± 1.15 | 66.54 ± 1.51 | 3.22 |
| Shuffled saliency, both stages | 69.17 ± 1.01 | 65.73 ± 1.64 | 3.53 |
| Adaptive Gaussian only, archived | 69.25 ± 0.61 | 67.67 ± 1.09 | 2.33 |
| Gaussian × same saliency, pretraining | 69.66 ± 1.00 | 67.32 ± 1.18 | 2.44 |

Removing the Gaussian does not produce a clear gain with these maps and this weighting rule. Pretraining-only saliency changes original accuracy by −0.27 points and marked accuracy by +0.34 points versus the fresh pixel control. For marked accuracy, the pointwise 95% interval is [−1.12, 1.79], raw p = 0.5540, Holm p = 1. The aligned-versus-shuffled pretraining contrast is only +0.16 points on marked images, with interval [−2.54, 2.86], raw p = 0.8751, Holm p = 1.

Both-stage saliency is lower than the archived adaptive Gaussian by 2.58 points on marked images, with interval [−3.54, −1.62], raw p = 0.0017 and Holm p = 0.0273. This is the only contrast passing the prespecified 0.05 Holm threshold. No positive contrast passes it.

The smaller matched loss for pretraining-only saliency is not sufficient evidence of an improved model. Its eligible-clean accuracy is lower than ordinary IDEC while its marked accuracy changes little. Both original and marked performance must be considered.

The [map diagnostic](../neighborhood_structure/saliency.png) helps explain why this particular prior may be weak: the mean saliency-only weight on original nonzero pixels is 1.0737, versus 0.9774 on the inserted symbols. The estimator still considers many background changes informative. That observation is consistent with the failed aligned-map control; it does not prove a complete causal explanation. It also does not rule out a different saliency estimator or weighting strength.

These results support keeping saliency weighting as a testable framework, but do not support replacing the current final method with this saliency-only candidate. The prior is a reasonable modeling assumption; the present map has not demonstrated useful relevance selection.

The ordinary control is a fresh rerun. The earlier archived ordinary mean was 69.95% original and 66.64% marked, and is retained in the [preceding study table](../neighborhood_structure/README.md#results). All fresh-control contrasts here consistently use the new 69.49% / 66.37% run.

## Reproduce

Run from the `IDEC` directory:

```powershell
..\.venv\Scripts\python.exe saliency_reweight_analysis.py
..\.venv\Scripts\python.exe -m pytest -q test_saliency_reweight.py
```

To refit while retaining the archived teacher maps:

```powershell
..\.venv\Scripts\python.exe saliency_reweight_study.py --cache ../tmp/idec-external-data --output scratch/saliency_reweight/usps --device cuda
..\.venv\Scripts\python.exe saliency_reweight_analysis.py --results scratch/saliency_reweight/usps --output scratch/saliency_reweight_analysis
```

The label-free fitting code uses the saved neighborhood maps. Class labels are consulted only after training to fit the cluster-to-class mapping on training assignments and to evaluate the frozen mapping on held-out images. The map generator and previous controlled fits are documented in the [neighborhood study](../neighborhood_structure/README.md).
