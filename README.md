# Adaptive Gaussian reconstruction for IDEC

**John Zhang and Ryan Jian · COSI 126A, Unsupervised Learning and Data Mining**

**Current MNIST + SVHN exploration:** the [complete three-seed IDEC comparison](IDEC/mnist_idec/)
now includes the previously missing MNIST baseline seeds. Ordinary IDEC versus
adaptive Gaussian mean ACC is 85.65% versus 88.49% on MNIST and 18.21% versus
21.77% on SVHN. MNIST NMI is slightly lower with Gaussian, so the metrics do not
show uniform improvement.

The [three-seed SVHN comparison](IDEC/svhn_three_seed/)
is complete. Mean ACC is 18.21 +/- 2.01% for ordinary IDEC, 21.77 +/- 1.26% for
Gaussian and 21.16 +/- 0.64% for Gaussian × saliency. Both weighted methods
improved ACC in all three seeds; the extra saliency multiplier had mixed effects.

The [MNIST transfer of the SVHN 21.90% recipe](IDEC/mnist_gaussian/)
found adaptive Gaussian × saliency reached 82.57% MNIST ACC versus 85.93%
for ordinary IDEC; Gaussian without the pixel-wise saliency multiplier reached
90.79%. These are seed-0 results. The [SVHN pilot](IDEC/svhn_gaussian/) and the
negative [consensus-saliency pilot](IDEC/consensus/) remain available with all
controls. A [diagnostic follow-up](IDEC/mnist_gaussian/diagnosis/) isolates training
stages and checks two additional seeds; most of the original gap arises before
IDEC refinement, with substantial initialization sensitivity. The report, slides and release linked below describe the earlier
five-seed Gaussian study.

[Research report (PDF)](IDEC/report/report.pdf) · [Presentation slides (PDF)](IDEC/slides/slides.pdf) · [Five-seed data and tests](IDEC/digit_gaussian/) · [Download the project ZIP](https://github.com/JohnR31N/cs126FinalProj/releases/download/idec-final-v3.0/IDEC_final.zip)

IDEC rewards its decoder for reconstructing a background outline as well as a digit stroke. Our question is whether copying irrelevant background can hurt digit clustering, and whether giving more weight to handwriting reduces that cost. In a controlled MNIST diagnostic, the input digit and its two detached symbols stayed identical. Changing the reconstruction target from the marked image to the known clean digit raised accuracy from 65.40% to 71.44%. [Diagnostic design and results](IDEC/varied/)

Our method gives greater weight to the area likely to contain the handwriting. For each clean training image, it estimates the intensity centroid under a midpoint Gaussian. A circular Gaussian centered there weights the reconstruction error during autoencoder pretraining. The simple Gaussian ablation uses the same seven-pixel width and keeps the center fixed. All three arms use ordinary IDEC fine-tuning. The final model uses no saliency map, digit mask or clean-background target. [Equations in Appendix A](IDEC/report/report.pdf#page=6) · [Training implementation](IDEC/fit_digit_gaussian.py)

## Held-out clustering accuracy

Values are percentages, mean ± sample standard deviation across five matched student seeds (0–4). Every model trained on clean digits. The primary background test added two geometric symbols without touching the handwriting.

| Dataset | Test images | Ordinary IDEC | Fixed Gaussian | Adaptive Gaussian |
|---|---|---:|---:|---:|
| MNIST | Original (10,000) | 73.23 ± 3.53 | 74.07 ± 2.80 | **76.20 ± 1.36** |
| MNIST | With symbols (10,000) | 64.62 ± 4.52 | 68.92 ± 2.62 | **70.28 ± 1.47** |
| USPS | Original (2,007) | **69.95 ± 1.01** | 69.85 ± 0.91 | 69.25 ± 0.61 |
| USPS | With symbols (1,596) | 66.64 ± 0.83 | **68.05 ± 3.23** | 67.67 ± 1.09 |

Moving the center improved mean marked-image accuracy over the fixed Gaussian by 1.36 percentage points on MNIST (95% CI −2.74 to +5.46, raw paired *p* = 0.4087). On USPS the change was −0.38 points (−3.84 to +3.09, *p* = 0.7783). Both Gaussian variants had higher mean marked accuracy than ordinary IDEC on both datasets. None of the 18 two-sided paired tests reached 0.05 after Holm correction. The extra benefit of recentering remains uncertain. [Per-seed counts](IDEC/digit_gaussian/per_seed.csv) · [All contrasts, intervals and p-values](IDEC/digit_gaussian/paired_tests.csv)

## Original paper and our experiment

Guo et al. evaluated the MNIST and USPS digit datasets and the REUTERS-10K news corpus. The published IDEC result on MNIST used all 70,000 images for both fitting and scoring. We reproduced **88.10%** with the authors’ pretrained weights, versus **88.06%** reported in the paper. The table above measures generalization to held-out digits after fresh training on 12,000 MNIST or 7,291 USPS images. Labels determine the cluster-to-digit mapping only after training. [Original paper](https://www.ijcai.org/proceedings/2017/0243.pdf) · [Reproduction record](IDEC/reference/result.json)

## Reproduce the results

The saved assignments are sufficient to regenerate every table and test on CPU. From `IDEC`, run `python digit_gaussian_analysis.py --output scratch/digit_scores`. The guide includes environment setup, fresh GPU fitting and the commands to rebuild the figures and PDFs. [Reproduction guide](IDEC/final/README.md) · [Study design and evidence](IDEC/digit_gaussian/README.md) · [Earlier experiments](IDEC/README.md#earlier-experiments)
