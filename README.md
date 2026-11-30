# Adaptive Gaussian reconstruction for IDEC

**John Zhang and Ryan Jian · COSI 126A, Unsupervised Learning and Data Mining**

**Selected final method:** adaptive Gaussian reconstruction weighting, evaluated
on **MNIST and SVHN**. An unsupervised contrast map estimates each image's Gaussian
center; the Gaussian itself supplies the reconstruction weights. The Gaussian
times saliency variant is a component comparison.

[Final report](IDEC/report/report.pdf) · [Presentation](IDEC/slides/slides.pdf) · [Submission and reproduction guide](IDEC/submission/README.md) · [Complete four-method comparison](IDEC/gaussian_center/README.md)

[Download the final project package](https://github.com/JohnR31N/cs126FinalProj/releases/download/idec-final-v4.0/IDEC_final.zip)

## From MNIST to SVHN

We begin with MNIST to connect our project to the
[original IDEC study](https://www.ijcai.org/proceedings/2017/0243.pdf). Its
centered handwritten digits and simple backgrounds provide a clean setting in
which to reproduce the method. IDEC combines clustering with reconstruction to
preserve input structure as the embedding changes.

We then extend the same digit-identity task to SVHN. Street-number images contain
natural background texture, color and illumination variation, and sometimes
neighboring digits. These structures can be useful for reconstructing an image
without being useful for grouping images by the identity of the target digit.
This motivates examining a limitation of unconditional local-structure
preservation: reconstruction treats target and surrounding structure alike.

**Research statement:** We investigate whether selectively preserving the likely
target region improves deep clustering when images contain irrelevant visual
structure.

**Challenge:** Reconstructing every region equally may encourage the embedding
to retain task-irrelevant features, which can interfere with digit clustering.

**Philosophy:** Focus on the likely target region and give less importance to
surrounding information.

**Solution:** Estimate a center for each image, place a Gaussian there, and give
nearby reconstruction errors more weight. This implements selective preservation
while retaining some reconstruction supervision everywhere.

The change from MNIST to SVHN motivates this test; a difference in accuracy
between the datasets alone cannot identify the cause. Our earlier
[controlled MNIST diagnostic](IDEC/varied/design.md) provides more direct evidence:
with identical inputs containing detached background symbols, changing the
reconstruction target to the known clean digit raised mean ACC from 65.40% to
71.44%. That diagnostic uses privileged clean targets. The selected Gaussian
method uses only the observed training images.

## Selected method

For each training image, a fixed unsupervised contrast map measures the distance
between its smoothed pixel values and its global mean color or intensity. The
map's weighted centroid sets the Gaussian center. Only the center adapts; the
width is one quarter of the image width (7 pixels on MNIST, 8 on SVHN).

The Gaussian is normalized to mean one and mixed with a uniform weight floor:
`w = 0.25 + 0.75 * G / mean(G)`. These weights apply during both autoencoder
pretraining and IDEC refinement. The original architecture and clustering loss
are retained. Saliency locates the center; it is not multiplied into the final
pixel weights. See the [equations and implementation links](IDEC/mnist_idec/README.md#selected-method).

This is a spatial prior for a compact target region. Its center can be
influenced by background contrast; it does not provide semantic segmentation.

## Matched results on MNIST and SVHN

ACC uses Hungarian matching on the held-out test set. Values are mean ± sample
standard deviation across matched student seeds 0, 1 and 2. All methods use the
same training schedule within each dataset.

| Method | MNIST ACC (%) | SVHN ACC (%) |
|---|---:|---:|
| Ordinary IDEC | 85.65 ± 0.68 | 18.21 ± 2.01 |
| Fixed Gaussian | 87.70 ± 2.31 | **22.84 ± 0.77** |
| Adaptive Gaussian | **88.49 ± 2.96** | 21.77 ± 1.26 |
| Gaussian times saliency | 84.78 ± 4.04 | 21.16 ± 0.64 |

On SVHN, adaptive Gaussian improves ACC, NMI and ARI in all three seeds. On
MNIST, ACC improves in two of three seeds, mean NMI decreases slightly, and mean
ARI increases slightly. The [complete evidence](IDEC/gaussian_center/README.md)
includes all metrics and individual outcomes.

Adding a pixel-wise saliency multiplier gives mean ACC of 84.78% on MNIST and
21.16% on SVHN, below Gaussian alone on both datasets. We select Gaussian alone
for the final method based on this comparison. These are exploratory results;
the test scores have been inspected during method development. Three seeds do
not establish statistical significance. The subsequent matched fixed-center
ablation finds fixed Gaussian better on every SVHN seed. Adaptive exceeds fixed
by 0.79 points on average on MNIST and trails it by 1.08 points on SVHN. The
results support spatial weighting more consistently than center adaptation.

## DEC versus IDEC on SVHN

A [separate three-seed experiment](IDEC/svhn_dec/README.md) forks DEC and IDEC
from identical uniformly pretrained encoders and K-means centers. DEC reaches
17.41 ± 2.38% ACC and IDEC reaches 17.97 ± 2.00%. IDEC wins ACC in every seed,
with a mean paired gain of 0.55 points. NMI and ARI changes vary across seeds.

This comparison does not show that removing reconstruction helps SVHN. It asks
whether retaining reconstruction is useful; Gaussian weighting asks whether
selective reconstruction can improve on equal weighting. The fresh paired IDEC
baseline is separate from the archived 18.21% mean above. We preserve both and
do not substitute runs between experiments. Neither improvement alone proves
that the embeddings discarded background information.

## Original paper reproduction and reproducibility

Our [author-weight MNIST reproduction](IDEC/reference/result.json) reaches
**88.10% ACC**, compared with the paper's **88.06%**. That experiment fits and
scores all 70,000 images. The current table instead uses fresh pretraining on
60,000 training images and evaluates 10,000 held-out images, so 88.10% is not its
ordinary-IDEC baseline. SVHN uses 73,257 training and 26,032 held-out RGB images.

The saved predictions and embeddings support CPU verification without training
or downloading datasets. From `IDEC/`, run:

```powershell
python gaussian_center_analysis.py --output scratch/center_check
python svhn_dec_analysis.py --output scratch/dec_check
```

The [submission guide](IDEC/submission/README.md)
links the raw evidence, manifests, independent metric checks and training entry
points. The original IDEC implementation remains available.

## Earlier study and supporting experiments

The [v3.0 release](https://github.com/JohnR31N/cs126FinalProj/releases/tag/idec-final-v3.0)
preserves the report, slides and ZIP for the **earlier five-seed MNIST/USPS study**.
That method uses a different center estimator and weights pretraining only.
The current PDFs linked above cover MNIST/SVHN, the matched fixed-center ablation
and the separate DEC/IDEC comparison.

The [experiment index](IDEC/README.md) preserves that study, the background
diagnostics, saliency comparisons and negative results. The
[MNIST stage diagnosis](IDEC/mnist_gaussian/diagnosis/README.md) examines why the
extra saliency multiplier hurt some runs and records the initialization
sensitivity.
