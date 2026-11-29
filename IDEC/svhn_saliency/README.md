# SVHN saliency-only pilot: seed 0

**The tested saliency estimator did not improve IDEC on SVHN.** Full RGB images with real backgrounds were used. Ordinary IDEC reached 19.54% test ACC; frequency-tuned contrast weighting reached 16.29% when used only in pretraining and 17.33% when retained during clustering. This is a negative result for this estimator and training recipe, not a rejection of every saliency prior.

The user prioritized SVHN before the proposed USPS method screen. No candidate was selected from new USPS outcomes. The estimator, weight floor, four arms and evaluation were committed in `3dd2b09` before fitting these students. The published MNIST/USPS final report and release remain unchanged.

A later [Gaussian-times-saliency extension](../svhn_gaussian/README.md) reuses these exact baselines and improves this seed's ACC to 21.90%. It adds a spatial relevance prior and does not overturn the negative saliency-only result below.

## Results

All rows use student seed 0, 73,257 official training images and 26,032 official test images. Main ACC uses the cluster-to-class mapping fitted on training labels after optimization and frozen for test evaluation. NMI and ARI use their usual unit scale, not percentages.

| Method | Test ACC (%) | Change vs ordinary (pp) | NMI | ARI |
|---|---:|---:|---:|---:|
| Ordinary IDEC | 19.5375 | 0.0000 | 0.09701 | 0.05265 |
| Saliency in pretraining only | 16.2915 | -3.2460 | 0.06337 | 0.02133 |
| Saliency in both phases | 17.3287 | -2.2088 | 0.06417 | 0.02506 |
| Shuffled saliency in both phases | 11.5742 | -7.9633 | 0.01555 | 0.00802 |

Aligned versus shuffled weighting in both phases gives +5.7545 percentage points. Thus spatial alignment appears consequential in this run, but aligned weighting still underperforms ordinary reconstruction. This control does not establish that the map selects digit identity rather than other image structure. The pretraining-only and both-phase aligned arms fork the same pretrained network and K-means centers.

All four models occupied all ten test clusters. The majority test class accounts for 19.5874% of images; this is a diagnostic constant-class predictor, not a matched ten-cluster baseline. These low ACC/NMI/ARI values show that the fully connected IDEC backbone and current training recipe did not recover digit identity well on this task. A one-seed result cannot establish significance, seed stability or the cause of that weakness.

For readers using the common convention of fitting the Hungarian mapping on test labels, the separately reported test-Hungarian ACCs are 20.2904%, 17.8012%, 18.4427% and 14.0327%, respectively. The qualitative ranking is unchanged. These are evaluation-only mappings and are not the main ACC column.

## Saliency and objective

For RGB input x in [0,1], compute

\[
S_i(u)=\left\|B_5(x_i)(u)-\frac{1}{HW}\sum_v x_i(v)\right\|_2,
\qquad
w_i(u)=0.25+0.75\frac{S_i(u)}{\overline S_i}.
\]

B5 is a reflected, separable [1,4,6,4,1]/16 smoothing filter. For a zero map use uniform weights. Repeat each spatial weight across RGB channels. This is an RGB-space adaptation of [Achanta et al.'s frequency-tuned saliency](https://projectsweb.cs.washington.edu/research/insects/CVPR2009/features/freqtuned_salient_regdetect.pdf); their full color implementation uses Lab. There is **no Gaussian location prior**. Smoothing applies the same operation at every location.

The weighted reconstruction loss is the mean of w(x - decoder(encoder(x)))² over samples, pixels and channels. Each image's mean weight is one. IDEC's KL term retains coefficient 0.1. Maps are fixed before student training; there is no label supervision, object mask, external pretrained model or test-time image modification. The shuffled control deranges maps across training examples using seed 42126.

The architecture is 3072-500-500-2000-10 with a mirrored decoder. Inputs are uint8 / 50. Every arm uses Adam at 0.001, batch size 256, 100 pretraining epochs, K-means with 20 restarts, 5,600 IDEC updates and a target refresh every 140 updates. There is no convergence claim or SVHN-specific optimization search. Official training order is permuted using seed 126; test order stays unchanged. The extra SVHN split is unused.

![First eight official test images and their maps](saliency_preview.png)

These are fixed test IDs 0–7, not examples selected by score. The maps can emphasize the central character, adjacent characters, illumination changes and other boundaries. Visual contrast is an explicit relevance assumption; it does not identify the target class automatically. SVHN provides no clean counterpart in this experiment, so this test cannot isolate a causal background-reconstruction effect or report clean-to-corrupted degradation.

## Evidence and reproduction

- [Frozen design](design.md), [all metrics](results.csv), [cluster sizes, mappings and class counts](diagnostics.json).
- [Source and dataset manifest](results/manifest.json), [map digest](results/map_evidence.json), [training log](training_log.txt).
- `results/*_0.npz`: training and test cluster IDs for all four students; `evaluation.npz`: official IDs and scoring labels; `preview.npz`: fixed RGB examples and maps.
- [Training](../svhn_saliency_study.py), [analysis](../svhn_saliency_analysis.py), [shared map code](../saliency_screen_study.py).

From `IDEC/`, rescore the saved results without downloading images or fitting networks:

```powershell
python svhn_saliency_analysis.py
```

To fit a fresh run into an independent directory and analyze it:

```powershell
python svhn_saliency_study.py --cache .cache/svhn --output scratch/svhn_saliency
python svhn_saliency_analysis.py --results scratch/svhn_saliency --output scratch/svhn_saliency_analysis
```

The loader downloads official `.mat` files and verifies the [Torchvision reference MD5 checksums](https://github.com/pytorch/vision/blob/main/torchvision/datasets/svhn.py), records SHA256 values, preserves the 32x32 RGB representation and maps label 10 to 0 for evaluation. Full raw images and full saliency arrays are regenerated locally rather than distributed in the repository. See the [official SVHN page](https://ufldl.stanford.edu/housenumbers/) for dataset provenance and noncommercial-use terms.

Validation: 61 repository tests passed. An additional independent audit checked both raw file hashes, every saved label against the original `.mat` files, the first 16 RGB saliency/weight maps against a SciPy implementation, and all four ACCs by rebuilding the training contingency matrices. No t-test was performed for this one-seed pilot.
