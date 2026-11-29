# Adaptive Gaussian reconstruction for IDEC

**John Zhang and Ryan Jian · COSI 126A final project**

**The challenge we identify in IDEC.** A pixel error on the outline of a background shape carries the same penalty as an equally large error on a digit stroke. IDEC's encoder can therefore learn to remember details unrelated to digit identity, which can hurt clustering.

**Our philosophy.** Keep what makes a digit recognizable. A seven with a triangle beside it is still a seven. The model can afford to forget exactly what that triangle looks like.

**Our solution.** We use two clues available without digit labels or a foreground mask. Handwriting in MNIST usually lies near the center, so an **adaptive Gaussian prior** gives more weight near an estimated center for each image. **Cluster saliency** gives extra weight to pixels that help distinguish the image's two closest candidate clusters. We multiply these signals to weight reconstruction errors during autoencoder pretraining, then fine-tune with ordinary IDEC. The main model learns from clean digits alone.

[Research report (PDF)](IDEC/report/report.pdf) · [Mathematical specification, Appendix A](IDEC/report/report.pdf#page=8) · [Presentation (PDF)](IDEC/slides/slides.pdf) · [Complete project ZIP](https://github.com/JohnR31N/cs126FinalProj/releases/download/idec-final-v2.3.1/IDEC_final.zip) · [Reproduction commands and sources](IDEC/final/README.md)

## Evidence for the drawback

On matching clean and marked domains, DEC fell from 77.63% to 70.86% and IDEC from 73.23% to 65.14%. Adding two detached geometric symbols made clustering harder for both methods. In a separate experiment we kept every marked input identical and changed the decoder target. When the target omitted the symbols, digit accuracy rose from **65.40% to 71.44%**, with a gain in all five seeds. That intervention isolates a cost of rewarding background reconstruction. The clean target is available only for this diagnostic. [Target intervention and per-seed effects](IDEC/varied/results/paired.json) · [Matched DEC and IDEC results](IDEC/dec_background/results/summary.csv)

## Final ablation

The primary evaluation fits on 12,000 clean MNIST digits and adds symbols only at test time. The digit identity and every original stroke pixel stay fixed. Scores are mean clustering accuracy on 10,000 held-out digits across five paired student seeds.

| Pretraining weights | Clean fit / clean test | Clean fit / marked test | Marked fit / marked test |
|---|---:|---:|---:|
| Ordinary IDEC | 73.23% | 64.62% | 65.14% |
| Fixed Gaussian | 74.07% | 68.92% | 68.80% |
| Saliency only | 71.83% | 64.33% | 67.51% |
| Adaptive Gaussian | 76.20% | 70.28% | 69.71% |
| Fixed Gaussian × aligned saliency | 75.95% | 71.51% | 70.52% |
| Adaptive Gaussian × shuffled saliency | 73.80% | 68.47% | 68.63% |
| **Adaptive Gaussian × aligned saliency** | **76.10%** | **71.59%** | **71.06%** |

On the primary endpoint, the final model gained **6.98 percentage points** over ordinary IDEC (all five seeds) and **3.12 points** over shuffled saliency with the same adaptive center (four of five). Moving the Gaussian center while keeping aligned saliency added only **0.09 points** (two of five). Background-induced accuracy loss fell from 8.62 to 4.50 points. These comparisons use unrounded within-seed differences. [Per-seed scores](IDEC/final/per_seed.csv) · [Paired contrasts](IDEC/final/paired.csv)

![Clean and marked versions of one training digit with its adaptive Gaussian, cluster saliency and final pretraining weights](IDEC/final/weights.png)

For context, clean-trained **DEC reached 75.62% on the same marked test**, above the final IDEC variant in each of the five seeds. DEC uses reconstruction for initialization and clustering loss alone during fine-tuning. [Matched DEC runs](IDEC/dec_background/results/runs.csv)

## Does the same rule work on other images?

We trained fresh ordinary and adaptive students on five external datasets with the Gaussian width and saliency rule fixed. On original test images, weighting raised mean ACC from **27.87% to 30.38%** on Kuzushiji-MNIST (three of five seeds) and lowered it from **54.19% to 49.81%** on Fashion-MNIST (all five). On 28 × 28 grayscale CUB-200 bird photos both methods scored about 1%. A smaller response to background marks can coexist with lower object accuracy. On eligible Fashion-MNIST images, for example, adding two symbols cost 1.62 points for ordinary IDEC and 0.56 for the weighted method, yet the weighted method also started with weaker clothing clusters. [USPS, Kuzushiji-MNIST, Fashion-MNIST, CIFAR-10 and CUB-200 results](IDEC/gaussian_transfer/README.md) · [Every paired difference](IDEC/gaussian_transfer/paired.csv)

At seed 0, a simple Gaussian centered at the image midpoint improved on ordinary IDEC by 0.70 points on USPS, 2.20 on Kuzushiji-MNIST and 0.98 on CIFAR-10. It lost 3.00 points on Fashion-MNIST and 0.16 on CUB. The fixed prior scored above the full adaptive Gaussian × saliency model on the original test images of all five datasets at this seed. [Fixed and adaptive Gaussian ablation](IDEC/gaussian_transfer/without_saliency/README.md)

## Does adapting the shape help?

The [shape follow-up](IDEC/gaussian_shape/README.md) adds 25 clean-trained fits and a second 10,000-digit marked holdout. Ordinary IDEC scored **64.65%**, the adaptive circle **70.65%**, and a Gaussian elongated along the observed strokes **70.98%**. The ellipse reduced cluster changes after adding symbols in all five seeds, but raised accuracy over the circle in only three. The adaptive circle remains the final method under the prespecified four-of-five rule.

## Does the encoder forget the background?

We changed only the brightness of two symbols on the same digit and froze each trained encoder. After marked training, a linear readout correctly identified the brighter view in **91.93%** of pairs with ordinary IDEC and **93.35%** with adaptive Gaussian × saliency. Yet brightening the symbols changed **4.16%** of ordinary cluster assignments and **3.19%** of adaptive assignments, a reduction in every seed. The background change remains readable in the code even as it affects fewer digit decisions. [Controlled image pairs, complete results and interpretation](IDEC/background_probe/README.md)

## Original paper reproduction on full MNIST

Guo et al. report **88.06%** on full MNIST. Our author-checkpoint reproduction reaches **88.10%** on the same 70,000 images used for fitting. On these clean images, two freshly pretrained seed-0 students reached **87.68%** with ordinary IDEC and **87.36%** with the final adaptive weighting (−0.32 points). Both used 20,000 IDEC updates. The 73.23% five-seed control above starts with 12,000 fitting digits and scores unseen digits. [Full-data experiment and assignments](IDEC/full_gaussian/README.md) · [Original paper](https://www.ijcai.org/proceedings/2017/243) · [Reproduction record](IDEC/reference/result.json)

## Project files

- [Run the final experiments or rebuild the tables and plots](IDEC/final/README.md)
- [Editable report](IDEC/report/report.tex) and [editable Beamer slides](IDEC/slides/slides.tex)
- [Five external datasets with the final adaptive Gaussian and ordinary IDEC](IDEC/gaussian_transfer/README.md)
- [Earlier IDEC studies, including the Fisher feature-selection experiments](IDEC/README.md)
