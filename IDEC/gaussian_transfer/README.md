# Earlier Gaussian × saliency study on five external datasets

The current five-seed ablation on MNIST and USPS compares adaptive and fixed Gaussians without saliency. The tables below preserve the earlier transfer experiments. [Current five-seed experiment](../digit_gaussian/README.md)

We fitted ordinary IDEC and adaptive Gaussian × image-aligned cluster saliency on USPS, Kuzushiji-MNIST, Fashion-MNIST, CIFAR-10 and Caltech-UCSD Birds-200-2011. The study tests whether the rule selected on MNIST helps cluster other data when trained from scratch. The [design recorded before fitting](design.md) specifies the outcomes, edits and five paired student seeds.

## Original-image accuracy

| Dataset | Ordinary IDEC | Adaptive Gaussian × saliency | Paired change (pp) | Paired SD (pp) | Positive seeds |
|---|---:|---:|---:|---:|---:|
| USPS | 69.95% | 69.69% | -0.26 | 1.90 | 3/5 |
| Kuzushiji-MNIST | 27.87% | 30.38% | +2.51 | 3.54 | 3/5 |
| Fashion-MNIST | 54.19% | 49.81% | -4.38 | 2.76 | 0/5 |
| CIFAR-10 (gray) | 22.10% | 22.05% | -0.05 | 1.31 | 4/5 |
| CUB-200 (gray) | 1.13% | 0.95% | -0.18 | 0.12 | 0/5 |

Kuzushiji-MNIST gave the only positive mean effect on original images, with three positive seeds. On CIFAR-10 four small gains were offset by a 2.30-point drop at seed 1. On Fashion-MNIST and CUB every seed favored ordinary IDEC. The reported differences use unrounded seed scores.

## Inputs and fitting

| Dataset | Fit / official test images | Input to both methods | External source |
|---|---:|---|---|
| USPS | 7,291 / 2,007 | Handwritten digits resized from 16 × 16 | [USPS ZIP data](https://hastie.su.domains/ElemStatLearn/data.html) |
| Kuzushiji-MNIST | 12,000 / 10,000 | Ten classes of Japanese characters, native 28 × 28 | [CODH dataset and files](https://github.com/rois-codh/kmnist) |
| Fashion-MNIST | 12,000 / 10,000 | Ten clothing categories, native 28 × 28 | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist) |
| CIFAR-10 | 12,000 / 10,000 | Entire scene converted to grayscale and resized from 32 × 32 | [Toronto dataset](https://www.cs.toronto.edu/~kriz/cifar.html) |
| CUB-200-2011 | 5,994 / 5,794 | Entire photo converted to grayscale and resized to 28 × 28 | [CaltechDATA images, split and bird boxes](https://data.caltech.edu/records/65de6-vp158) |

Each dataset starts with its own images, a ten-dimensional embedding and one center per known class (200 for CUB and ten elsewhere). A single ordinary autoencoder and K-means teacher per dataset supplies saliency for the five weighted students. At each student seed the two arms have the same initialization, fitting split, minibatch schedule and optimizer. Only the student pretraining reconstruction weights differ. We keep the width at seven pixels, the saliency floor at 0.5, and each image's mean weight at one. Both students run 100 epochs of pretraining and 5,600 ordinary IDEC updates. The clustering fit uses no class labels or bounding boxes. [Training code](../gaussian_transfer_study.py) · [Weight formula](../report/algorithm.tex)

## Reading the results

USPS is also one of the original paper's benchmarks. Guo et al. report 76.05% using 9,298 native 16 × 16 digits and their USPS-specific SGD settings. Here both methods use the MNIST-derived training recipe, resize the digits to 28 × 28, and score only the official held-out split. The paper also tested Reuters-10K news vectors. Our Gaussian prior uses distances on a pixel grid, so the transfer study selects image datasets. [Guo et al., Sections 4.1–4.3](https://www.ijcai.org/proceedings/2017/0243.pdf)

The primary endpoint evaluates every original test image. After fitting, the Hungarian algorithm finds one cluster-to-class permutation on the fitting images for each student. The permutation stays fixed on all test views. ACC is clustering accuracy as a percentage. NMI and ARI are label-permutation-invariant agreement measures. Occupied counts the clusters used on the full original test split. Each difference in the paired file subtracts ordinary IDEC from its weighted counterpart at the same seed. Positive ACC differences favor weighting. Negative loss or flip-rate differences mean less sensitivity to the given edit. The paired SD is the sample standard deviation of the five differences. [All 50 scores](per_seed.csv) · [Method means](summary.csv) · [Differences for each seed and metric](paired.csv)

## Matched background edits

| Dataset | Eligible / test | Ordinary ACC, original → edited | Weighted ACC, original → edited | Cluster changes, ordinary / weighted |
|---|---:|---:|---:|---:|
| USPS | 1,596 / 2,007 | 70.35% → 66.64% | 71.74% → 69.12% | 7.84% / 6.50% |
| Kuzushiji-MNIST | 9,411 / 10,000 | 28.35% → 26.03% | 30.75% → 29.24% | 11.29% / 11.97% |
| Fashion-MNIST | 6,149 / 10,000 | 57.90% → 56.28% | 52.37% → 51.81% | 5.21% / 4.71% |
| CUB-200 (gray) | 5,794 / 5,794 | 1.13% → 0.62% | 0.95% → 0.78% | 92.41% / 89.48% |

Weighting reduced the mean original-to-edited accuracy loss in all four comparisons. On Kuzushiji-MNIST it also increased the share of images that changed clusters, from 11.29% to 11.97%. A switch can move between two incorrect labels or correct an earlier mistake. On Fashion-MNIST the marked accuracy itself decreased even though the additional loss from adding marks was smaller.

For USPS, Kuzushiji-MNIST and Fashion-MNIST, the generator uses every test image with room for two disjoint 5 × 5 symbols outside a one-pixel buffer around every nonzero source pixel. Original and marked accuracies in this comparison use the very same eligible images. CUB uses a different edit. Each test image is paired with a copy whose pixels outside the bird box and one-pixel guard have half their original intensity. A protected rectangle can include real background. All 5,794 CUB pairs enter the denominator. The edit changed 5,753 images, and 41 guarded boxes covered the frame. CIFAR-10 contributes only the original-image endpoint. Its background fields in the CSV files are empty.

On CUB, ordinary and weighted IDEC used an average of 183.2 and 186.6 of the 200 clusters. Their adjusted Rand indices were 0.0026 and 0.0028. The students split the photos into many groups, but these groupings barely tracked bird species. Dimming the exterior changed 92.41% and 89.48% of cluster assignments, respectively. Conclusions about full-resolution color photographs would require a different experiment.

These five-seed fits assess the complete Gaussian × saliency rule. A [follow-up at seed 0](without_saliency/README.md) compares ordinary IDEC, a simple fixed Gaussian, an adaptive Gaussian alone and the adaptive Gaussian × saliency model. Both Gaussian-only variants scored above the combined model on all five original test sets at this seed. The fixed Gaussian beat ordinary IDEC on three. The later digit study adds the remaining four USPS Gaussian-only seeds. The earlier MNIST component ablation includes fixed, adaptive, saliency-only and shuffled-saliency controls. [Earlier MNIST component ablation](https://github.com/JohnR31N/cs126FinalProj/tree/idec-final-v2.3.1/IDEC/final)

## Reproduce

Use the [project environment instructions](../final/README.md#setup) and run these commands from the `IDEC` directory. The first command rescores the released per-image data on CPU without downloading the original images. The other two train fresh models from checksum-verified official data and score their output.

```shell
python gaussian_transfer_analysis.py --output scratch/transfer_scores
python gaussian_transfer_study.py --cache .cache/external --output scratch/transfer_fits --device cuda
python gaussian_transfer_analysis.py --results scratch/transfer_fits --output scratch/transfer_refit_scores
```

To run one dataset, pass the same `--datasets` value to the fit and scoring commands. The available values are `usps`, `kmnist`, `fashion`, `cifar10_gray` and `cub200_gray`. The default scoring command checks completeness across all five datasets. Fit outputs include the manifest, split IDs, labels, edit metadata and three assignment arrays per student (`train`, `clean`, `altered`). CUB stores official one-based image IDs and zero-based class IDs. The `eligible_ids` array indexes the ordered test split in every dataset. Original images are obtained from their publishers. [Archived inputs to scoring](results) · [Data preparation](../gaussian_transfer_data.py) · [Scoring code](../gaussian_transfer_analysis.py)
