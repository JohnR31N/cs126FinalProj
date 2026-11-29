# Transfer the 21.90% SVHN recipe to MNIST

Freeze this seed-0 study before observing its outcomes. The completed SVHN
adaptive-Gaussian-times-saliency pilot reached 21.8961% test ACC. This experiment
tests that recipe on MNIST, rather than substituting the older gradient-saliency
study or the newer consensus-saliency study.

## Preserved method

Reuse `saliency_screen_study.visual_map(images, "frequency", shape)`: smooth each
channel with the reflected 5x5 binomial filter and compute the Euclidean channel
distance from the image's global mean color. MNIST has one grayscale channel.
No supervised teacher, class labels, foreground mask or augmentation is used.

For nonnegative saliency S, estimate center mu = sum(S*u)/sum(S). Fall back to
the image midpoint for a zero map. Use G(u) = exp(-||u-mu||^2/(2*sigma^2)).
The frozen SVHN width is one quarter of the image width: 8/32. Transfer that
relative width to MNIST as 7/28. Only the center adapts. The fixed-center control
uses (13.5,13.5). Do not tune the width on the new test results.

Fit all five original comparison arms freshly with seed 0:

1. `uniform`: ordinary IDEC.
2. `saliency_both`: R=S.
3. `adaptive`: R=G; saliency still estimates its center.
4. `fixed_product`: R=G_fixed*S.
5. `adaptive_product`: R=G*S, the candidate that reached 21.90% on SVHN.

In arms 2-5 use w=.25+.75*R/mean(R) during **both** autoencoder pretraining and
IDEC refinement. Zero maps give uniform product weights. Preserve mean weight
one. This deliberately uses the older SVHN formula, not the consensus study's
floor-before-normalization formula. Inputs and reconstruction targets remain
unchanged. Each arm starts from the same seed and architecture, but its pretrained
parameters and K-means centers may differ because pretraining is the intervention.

## Protocol and evidence

Use all 60,000 official MNIST training images, shuffled by split seed 126, and
all 10,000 official test images. This is a held-out extension, separate from the
88.10% author-weight, 70,000-image transductive paper reproduction.

Reuse the existing 784-500-500-2000-10 mirrored autoencoder; pixels in [0,5.1];
100 AE epochs; Adam learning rate .001; batch size 256; K-means 20 restarts;
5,600 refinement updates; target refresh interval 140; KL coefficient .1.
No model selection, early stopping or parameter search uses labels. Class labels
only evaluate the completed fits.

As a supplementary robustness test, reuse the first two existing randomized
background-symbol test views from `varied_backgrounds.dataset()`. All training
remains on clean images. No symbol touches the handwriting or its one-pixel
guard. The primary result is clean-test clustering, and the marked-test results
cannot by themselves establish reduced nuisance memorization during training.

Record the old SVHN recipe's manifest digest, current source digests, official
data checksums, training/test image IDs, map and weight digests, Gaussian center
statistics, runtimes, cluster assignments, centers and embeddings. Store local
model checkpoints for later diagnostics. Compute saliency once, freeze it, and
reuse it across all weighting arms. Save fixed first-test-image previews.

Report test Hungarian ACC, NMI and ARI, plus separately labelled train-mapped
ACC, cluster occupancy, embedding variance and background-redraw flips. Compare
the candidate with each matched arm. One seed supplies descriptive evidence, not
a t-test or a stable improvement claim. Preserve all outcomes, including losses.
