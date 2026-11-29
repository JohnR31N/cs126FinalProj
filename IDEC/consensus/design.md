# Frozen seed-0 test: selective reconstruction with consensus saliency

This design is fixed before observing the new clustering results. The project
datasets are MNIST and SVHN. The question is whether saliency that persists under
mild photometric perturbations identifies useful information to preserve during
IDEC clustering. Stability is a hypothesis about relevance, not a guarantee.

## Primary comparison

Each training domain uses one seed-0 uniform autoencoder initialization and one
K-means fit. Six forks start with exactly the same model and centers:

1. DEC: KL clustering loss only.
2. IDEC: ordinary, uniformly weighted reconstruction plus KL.
3. Single SR: one spectral-residual map of the input.
4. Mean SR: family-balanced average saliency from six perturbed views.
5. Consensus SR: mean multiplied by `exp(-20 * population_variance)`.
6. Shuffled consensus: independently permute pixels of each consensus map,
   keeping its exact weight histogram while breaking spatial meaning.

Only the clustering-stage reconstruction weights change. Pretraining remains
uniform in every arm, isolating the local-structure constraint during clustering.
This does not evaluate weighting during pretraining or remove nuisance information
that the shared initialization has already learned. No embedding consistency,
Gaussian prior, FMix, supervised saliency model or mixed-sample augmentation is
used in this first test.

## Data and unchanged training

- MNIST clean: all 60,000 training images (permutation seed 126), all 10,000
  official test images. This held-out experiment is separate from the archived
  author-weight, 70,000-image transductive paper reproduction (88.10%).
- SVHN: official 73,257 training and 26,032 test crops, full RGB, no extra split.
  The central digit label is used only after fitting to evaluate clustering.
- MNIST marked diagnostic: reuse `varied_backgrounds.dataset()` with the existing
  12,000 training images and two detached 5x5 background symbols per image.
  Test on 10,000 clean digits, their first marked view, and a background redraw.
  The clean 60,000-image fit and marked 12,000-image fit are different protocols;
  their difference cannot estimate a causal effect of background training.
  The six methods are compared within each domain. Clean counterparts and known
  foreground masks are used for rendering and evaluation only, never fitting.

Reuse `Autoencoder`, `student_q`, and `target_distribution` in
`idec_final/model.py`; `svhn_saliency_study.initialize_logged` for pretraining;
`saliency_reweight_study.refine` for IDEC refinement; and
`dec_background_study.fit_clusters(..., "kl", ...)` for DEC. Architecture is
input-500-500-2000-10 with mirrored decoder; input pixels are scaled to [0,5.1].
Use Adam 0.001, 100 AE epochs, batch size 256, K-means 20 restarts, 5,600
refinement updates, target refresh every 140 steps, gamma 0.1. No label-based
early stopping or parameter selection. The baseline implementation is unchanged.

## Maps and loss

Reuse the native-resolution spectral-residual implementation in
`saliency_screen_study.visual_map(..., "spectral", shape)`: grayscale channel
mean, 3x3 circular spectral smoothing and 3x3 reflected spatial smoothing. This
is a documented SR adaptation, not an exact reproduction of the saliency paper.
Normalize each map by subtracting its minimum, dividing by its 99th-percentile
minus minimum and clipping to [0,1]. Reject constant input images or degenerate
maps. Do not stretch the final consensus map back to [0,1].

For each original image use two independently drawn views from each family:

- brightness and contrast factors independently uniform in [0.9,1.1];
- reflected 5x5 Gaussian blur, sigma uniform in [0.4,0.8] pixels;
- Gaussian pixel noise, standard deviation uniform in [0.01,0.03] on [0,1].

Clip perturbed pixels to [0,1]. Map seed is 16126; computation batch size is 512.
All views share the original coordinate system, so geometric inverse warping is
not required. Crops, translation and partial visibility are deferred. Statistics
exclude invalid observations, weight families equally, and require at least four
valid views across all three families. Unsupported pixels receive neutral weight
one. Constant/degenerate maps yield uniform reconstruction weights.

For a supported pixel, `C = mean * exp(-beta*variance)` and
`a = rho + (1-rho)*C`, with beta=20 and rho=0.25 fixed in advance. Effective
weights are `a / mean(a)`. Replicate the spatial weights over channels. Thus
`mean(weight * squared_error)` equals
`sum(a * squared_error) / (channels * sum(a))` per image. Uniform weights recover
the original MSE exactly. Mean SR is the beta=0 ablation. Single, mean, consensus
and shuffled arms all use this same normalization. Shuffling uses seed 42126.
Neither maps nor augmented views are optimized, and augmented images are not
training inputs. The intervention is solely the frozen reconstruction weights.

## Evidence and decision

Save source and raw-data digests, map digests, shared initialization fingerprints,
training times, predictions, centers and 10D embeddings. Cache full float32 maps
locally; commit deterministic example views, maps and weights. Report map
construction, shared pretraining and per-fork training times separately.

Report test Hungarian ACC as the standard clustering measure, NMI and ARI, with
train-derived frozen-mapping ACC as a separately labelled held-out diagnostic.
Also report cluster sizes and latent variance; a loss of nuisance information
alone could be collapse. On marked MNIST, evaluate cluster NMI with randomized
symbol shape/intensity, linear probes of those attributes, normalized embedding
sensitivity and assignment flips when only the background is redrawn, and
10-neighbor overlap on a fixed 1,024-example subset. No SVHN background-only
counterfactual or relevance mask is available; its ACC cannot establish the
background-suppression mechanism by itself.

The key contrasts are consensus minus mean, consensus minus single, and
consensus minus shuffled. A score increase without the controlled diagnostics
does not prove selective background suppression. One seed is a screening result,
not a significance test. Negative results remain in the repository. Further
methods or parameter searches require separately documented exploratory runs.
