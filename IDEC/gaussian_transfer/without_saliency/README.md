# Simple Gaussian and saliency ablation at seed 0

At student seed 0, a single Gaussian mask centered at (13.5, 13.5) improved original-test accuracy over ordinary IDEC on USPS, Kuzushiji-MNIST and grayscale CIFAR-10. Ordinary IDEC scored higher on Fashion-MNIST and grayscale CUB-200. The simple Gaussian scored above the full adaptive Gaussian × saliency method on all five original test sets. Each dataset used one fixed-center student, one adaptive-center student without saliency and the two previously published seed-0 references. [Fixed-center design](fixed_design.md) · [Adaptive-center design](design.md) · [All scores](per_seed.csv) · [Paired differences](contrasts.csv)

| Original official test | Ordinary IDEC | Fixed Gaussian | Adaptive Gaussian alone | Adaptive × saliency | Fixed minus ordinary (pp) |
|---|---:|---:|---:|---:|---:|
| USPS | 68.91% | 69.61% | 70.10% | 69.06% | +0.70 |
| Kuzushiji-MNIST | 28.64% | 30.84% | 31.95% | 30.73% | +2.20 |
| Fashion-MNIST | 53.34% | 50.34% | 52.09% | 50.13% | −3.00 |
| CIFAR-10 (gray) | 22.24% | 23.22% | 23.02% | 22.30% | +0.98 |
| CUB-200 (gray) | 1.21% | 1.05% | 1.10% | 0.88% | −0.16 |

Both Gaussian-only models divide pixel weights by their image-wide mean and use width seven. Fixed gives every image the same mask. Adaptive moves the center to the observed intensity centroid under the fixed Gaussian. Both omit the saliency teacher and gradient computation. Moving the center raised original-test ACC in four datasets and lowered it by 0.20 points on CIFAR-10. Adding saliency to the adaptive center lowered ACC on all five at this seed. All four students use ordinary IDEC for fine-tuning. Each student's fitting assignments set its own cluster-to-class permutation for testing. Differences use unrounded scores.

## Background edits at seed 0

The same eligible test images receive the same edit in every arm. The first three datasets receive two detached symbols. CUB has its brightness halved outside a guarded bird box. CIFAR-10 has only the original-image comparison. [Image selection and preprocessing](../README.md)

| Edited test | Pairs | Ordinary IDEC | Fixed Gaussian | Adaptive Gaussian alone | Adaptive × saliency | Fixed minus ordinary (pp) |
|---|---:|---:|---:|---:|---:|---:|
| USPS | 1,596 | 66.35% | 66.92% | 68.86% | 67.11% | +0.56 |
| Kuzushiji-MNIST | 9,411 | 27.83% | 29.41% | 31.22% | 28.70% | +1.58 |
| Fashion-MNIST | 6,149 | 55.23% | 53.96% | 54.66% | 53.73% | −1.27 |
| CUB-200 (gray) | 5,794 | 0.67% | 0.88% | 0.83% | 0.81% | +0.21 |

CUB remained difficult for all four students. On the edited images, adaptive Gaussian alone had one more correct assignment than the adaptive product. The fraction that switched clusters after the edit was 88.14% with adaptive Gaussian alone and 86.85% with saliency. Accuracy and switches describe different outcomes.

## Comparison with the MNIST component ablation

In the earlier MNIST ablation at seed 0, ordinary IDEC and the fixed Gaussian scored 77.00% and 74.16% on clean digits. They scored 68.78% and 69.08% after adding symbols. On those marked images the adaptive Gaussian alone reached 68.06% and the adaptive product reached 73.07%. Across all five MNIST seeds the mean marked accuracies were 64.62%, 68.92%, 70.28% and 71.59% for ordinary, fixed, adaptive and adaptive × saliency. The five external comparisons above all use seed 0. Their single-seed design leaves variability across initializations unmeasured. [MNIST scores by seed](../../final/per_seed.csv) · [MNIST method means](../../final/ablation.csv)

## Run and verify

Use the [project environment](../../final/README.md#setup). From the `IDEC` directory, the first command rescores all 20 saved students without downloading images. The next two commands fit the fixed and adaptive Gaussian-only arms, respectively, once per dataset. The last command scores the two sets of refits against the same seed-0 references. All scripts accept the same `--datasets` choices as the main transfer study.

```shell
python gaussian_without_saliency_analysis.py --output scratch/without_saliency_scores
python simple_gaussian_transfer.py --cache .cache/external --output scratch/simple_gaussian --device cuda
python gaussian_without_saliency.py --cache .cache/external --output scratch/without_saliency --device cuda
python gaussian_without_saliency_analysis.py --fixed-results scratch/simple_gaussian --results scratch/without_saliency --output scratch/without_saliency_refit_scores
```

To refit only the simple Gaussian, run its fit command and use only `--fixed-results scratch/simple_gaussian` with the scoring command. Its other arms default to the archived predictions. Each Gaussian-only manifest records the checksum of the shared evaluation metadata. Each fit also verifies every split ID, label and edit field before training. The published assignments support independent computation of accuracy, NMI, ARI, occupied clusters, accuracy loss and assignment changes. [Fixed-center predictions](fixed_results) · [Adaptive-center predictions](results) · [Reference assignments](../results)
