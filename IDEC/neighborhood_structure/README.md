# Learning what IDEC should preserve

This exploratory follow-up replaces pixel reconstruction targets with coordinates derived from neighboring training examples. A second candidate uses sensitivity of those neighborhoods to weight image reconstruction. The protocol was committed as `695f630` before the new student outcomes were scored. Previous USPS baselines were already known. All new students use the released data splits and training budget.

## What original IDEC preserves

Original IDEC keeps the decoder during clustering and penalizes the difference between the input and its reconstruction. This encourages the latent representation to remain informative about the input while the clustering objective moves it. On images, useful reconstruction information may include contours, relative arrangement of parts, position, intensity and background details. The original objective does not identify which of these are relevant to the intended classes. “Local structure” in the paper refers to structure of the data-generating distribution; it is not a defined list of spatial patches or an explicit constraint preserving every nearest-neighbor distance. See [IDEC, section 3.2](https://ijcai.org/proceedings/2017/0243.pdf).

The follow-up's principle is **use stable similarities between examples to guide what the representation preserves**. Teacher agreement is a heuristic for stability. Neither agreement nor image saliency establishes semantic relevance without further evidence.

## Method

Fit two ordinary autoencoders on the clean training images, with teacher seeds 126 and 127, and freeze them. Each teacher provides 15 nearest neighbors for every fitting example, excluding that example itself. No class label enters teacher fitting, graph construction, saliency or student optimization. USPS uses 7,291 fitting images; the Fashion-MNIST check uses the fixed 12,000-image training subset.

For teacher t, assign a directed edge to each selected neighbor:

```math
A^{(t)}_{ij}=\exp\!\left(-\frac{\|z_i^{(t)}-z_j^{(t)}\|^2}{\sigma_i^{(t)}\sigma_j^{(t)}}\right),
\qquad
\sigma_i^{(t)}=\text{distance to neighbor 15}.
```

Other entries are zero. Combine the two graphs using

```math
C=\sqrt{A^{(1)}\odot A^{(2)}}+0.05(A^{(1)}+A^{(2)}),
\qquad W_{ij}=\max(C_{ij},C_{ji}).
```

Let D contain the row sums of W. Extract the 10 leading nonconstant eigenvectors of the symmetric normalized affinity matrix D^(-1/2) W D^(-1/2). Ten matches the existing bottleneck width. Multiply each vector by its eigenvalue, then normalize each example's coordinate vector to unit length. The resulting vector h_i describes an example's position in the teacher graph.

Center these coordinates and embed them through a fixed orthonormal matrix Q into the existing decoder's 784 outputs. Scale the target r_i to match the mean squared energy of the pixel targets:

```math
r_i=\alpha Q(h_i-\bar h),\quad Q^\top Q=I,
\qquad
\frac{1}{Nd}\sum_i\|r_i\|^2=\frac{1}{Nd}\sum_i\|x_i\|^2.
```

The student always receives the original image x_i. Pretraining reconstructs r_i. Joint optimization uses

```math
\mathcal L=\frac{1}{Nd}\sum_i\|g(f(x_i))-r_i\|^2+0.1\,\mathrm{KL}(P\|Q_{\rm cluster}).
```

These decoder outputs are graph coordinates encoded in 784 dimensions; they are not reconstructed pictures. The graph target can be constructed from general vector representations and does not call the handwriting feature extractor. The implementation reuses only the generic nearest-neighbor and target-embedding functions in `cluster_feature_selection.py`.

The **single-teacher** control uses teacher 126 with the same embedding and loss. The **permuted-target** control reassigns the same graph coordinates to different training examples through a fixed derangement. This tests whether the association between an example and its target matters.

The **neighborhood-saliency** candidate replaces each 4-by-4 region with the training pixel mean and measures the fraction of shared neighbors lost. It interpolates the 7-by-7 score map, squashes it by score/(score + image mean), and combines it with the existing adaptive Gaussian. The normalized reconstruction weight is proportional to Gaussian times (0.5 + saliency). It is used only for pretraining; fine-tuning uses ordinary pixel reconstruction. The shuffled control retains the image's own Gaussian and uses another image's saliency. Both use the same position and brightness priors.

## Evaluation and limits

Every USPS arm uses five student seeds, 0–4, with 100 pretraining epochs and 5,600 joint updates. A cluster-to-class permutation is fitted using training labels only after optimization, then frozen for all test views. The original test set contains 2,007 examples. The paired background diagnostic contains 1,596 eligible examples; additions do not touch original nonzero pixels.

Original and marked accuracy use different populations. The clean-to-marked loss is computed on the same 1,596 images on both sides. A marked score above full-test accuracy therefore does not establish a benefit from adding symbols.

The [prespecified design](design.md) lists eight method contrasts and two accuracy endpoints, giving 16 two-sided paired t-tests across five matched student seeds (df = 4). One Holm correction covers all 16 tests. The 95% intervals are pointwise, unadjusted intervals. All seeds share one fixed teacher pair, so these intervals do not include variation from teacher initialization or data splits. Fashion-MNIST is a single-seed descriptive check.

[Per-seed results](per_seed.csv) retain all 33 new fits and 20 archived controls, with assignment paths and SHA-256 hashes. [Means and sample standard deviations](summary.csv) and [all prespecified tests](paired_tests.csv) can be regenerated from those assignments.

## Results

USPS accuracy is mean ± sample standard deviation over five seeds, in percent. Matched loss is the five-seed mean in percentage points:

| Method | Original ACC | Marked ACC | Matched loss |
|---|---:|---:|---:|
| Ordinary IDEC, fresh fit | 69.49 ± 1.32 | 66.37 ± 0.80 | 4.15 |
| Consensus graph target | 73.49 ± 1.99 | 76.69 ± 3.76 | 1.88 |
| Single-teacher graph target | 72.64 ± 1.18 | 76.69 ± 1.87 | 1.64 |
| Permuted graph targets | 20.92 ± 3.03 | 21.03 ± 1.21 | 1.37 |
| Adaptive Gaussian × neighborhood saliency | 69.66 ± 1.00 | 67.32 ± 1.18 | 2.44 |
| Adaptive Gaussian × shuffled saliency | 70.51 ± 4.57 | 68.46 ± 4.25 | 2.07 |
| Adaptive Gaussian, archived | 69.25 ± 0.61 | 67.67 ± 1.09 | 2.33 |
| Fixed Gaussian, archived | 69.85 ± 0.91 | 68.05 ± 3.23 | 2.87 |
| Adaptive Gaussian × earlier gradient saliency | 69.69 ± 1.45 | 69.12 ± 3.82 | 2.62 |
| Ordinary IDEC, archived | 69.95 ± 1.01 | 66.64 ± 0.83 | 3.71 |

The graph candidate improves original accuracy by 4.01 points and marked accuracy by 10.33 points against the fresh pixel control. The respective pointwise 95% intervals are [0.67, 7.34] and [5.26, 15.40], raw p-values are 0.0289 and 0.0048, and Holm-adjusted p-values are 0.2598 and 0.0626. Neither contrast passes the prespecified 0.05 family threshold. Only the two graph-versus-permutation tests pass that threshold. Report this as a promising observed improvement, not a confirmed general advantage.

The consensus-minus-single differences are +0.86 points on original images and effectively zero on marked images; both adjusted p-values equal 1. The experiment does not establish a benefit from adding teacher agreement. The aligned Gaussian-saliency product also fails to outperform its shuffled-map control. Reconstructing structured targets is more promising here than the tested image weighting, but no result proves that the encoder discarded all irrelevant information.

The fresh ordinary fit differs from the earlier archived run despite the matched protocol and seeds. Both are retained above. Prespecified fresh-control tests use the new runs and do not substitute a more favorable archived baseline.

Fashion-MNIST seed 0, reported descriptively:

| Method | Original ACC | Marked ACC | Matched loss |
|---|---:|---:|---:|
| Ordinary IDEC | 53.12 | 54.58 | 2.11 |
| Consensus graph target | 62.68 | 70.91 | 1.15 |
| Adaptive Gaussian × neighborhood saliency | 50.11 | 53.60 | 0.99 |

This is evidence from one additional image dataset and one student seed. It does not establish performance across general data domains. The [saliency-only follow-up](../saliency_reweight/README.md) separately removes the Gaussian while retaining these same maps.

## Saliency audit

The [held-out map diagnostic](saliency.png) and [per-image measurements](map_audit.csv) use original and added-pixel masks only for evaluation. Those masks and images are excluded from fitting. Averaging pixel weights within each image and then across the 1,596 images gives:

| Map | Original nonzero pixels | Added symbol pixels |
|---|---:|---:|
| Neighborhood saliency, on a 0–1 scale | 0.4740 | 0.3869 |
| Saliency-only weights, mean weight 1 | 1.0737 | 0.9774 |
| Adaptive Gaussian, mean weight 1 | 1.3429 | 0.6309 |
| Product, mean weight 1 | 1.3777 | 0.5898 |

The sensitivity map still responds to background symbols. The Gaussian already explains much of the original-versus-symbol weighting difference. These diagnostics do not establish semantic foreground detection, and the product's utility must be checked against the Gaussian and shuffled-map controls.

## Reproduce

Run from the `IDEC` directory with the project environment. CPU rescoring requires no training:

```powershell
..\.venv\Scripts\python.exe neighborhood_structure_analysis.py
..\.venv\Scripts\python.exe -m pytest -q test_neighborhood_structure.py test_digit_gaussian.py
..\.venv\Scripts\python.exe neighborhood_structure_figures.py --cache ../tmp/idec-external-data
```

For fresh fits, write to an empty separate directory and then rescore it:

```powershell
..\.venv\Scripts\python.exe neighborhood_structure_study.py --dataset usps --cache ../tmp/idec-external-data --output scratch/neighborhood_structure --device cuda
..\.venv\Scripts\python.exe neighborhood_structure_study.py --dataset fashion --cache ../tmp/idec-external-data --output scratch/neighborhood_structure --device cuda
..\.venv\Scripts\python.exe neighborhood_structure_analysis.py --results scratch/neighborhood_structure --output scratch/neighborhood_structure_analysis
..\.venv\Scripts\python.exe neighborhood_structure_figures.py --results scratch/neighborhood_structure --cache ../tmp/idec-external-data --output scratch/neighborhood_structure_analysis
```

The two unit tests use a dense independent eigensolver and a synthetic encoder that reads exactly one region. They check spectral-coordinate geometry, neighbor exclusion including after occlusion, and whether saliency responds only to a region used by that encoder. They do not establish that a learned encoder selects semantically relevant features.

Locally scaled affinities follow [Self-Tuning Spectral Clustering](https://proceedings.neurips.cc/paper/2004/hash/40173ea48d9567f1f393b20c855bb40b-Abstract.html). Regional perturbation is motivated by [Zeiler and Fergus](https://arxiv.org/abs/1311.2901); the present saliency criterion uses unlabeled neighbor retention. The image priors and empirical evaluation remain distinct from the graph target's representation-level construction.
