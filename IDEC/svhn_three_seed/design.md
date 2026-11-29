# Complete the fixed SVHN recipe at seeds 0, 1 and 2

The user requested three SVHN seeds after the completed seed-0 Gaussian study
and the MNIST diagnosis. Freeze this extension before observing seeds 1/2.
Reuse the exact archived seed-0 predictions rather than replacing the 21.8961%
product result with a new fit. Fit seeds 1 and 2 for all three methods below.

## Actual implementation and fixed protocol

- `svhn_saliency_study.load_data`: the verified official 73,257 training and
  26,032 test RGB images, no extra split; training-order seed 126, NCHW flattening,
  and input values uint8/50. Labels are evaluation metadata only.
- `svhn_saliency_study.config` and `initialize_logged`: mirrored
  3072-500-500-2000-10 AE, Xavier initialization, 100 pretraining epochs,
  Adam .001, batch size 256, K-means 20 restarts. Only student seed changes.
- `saliency_screen_study.visual_map(..., "frequency", (3,32,32))`: the existing
  unsupervised smoothed RGB contrast estimator. Recompute once and require its
  full-array digest to match the previous pilot before any new fit.
- `svhn_gaussian_study.gaussian_signals`: center at the saliency centroid,
  midpoint fallback for a zero map, circular Gaussian sigma=8. Width stays fixed.
- `saliency_screen_study.weights_from_map`: w=.25+.75*R/mean(R), repeated across
  the three channel planes. Zero signals use uniform weights.
- `saliency_reweight_study.refine`: 5,600 updates, target refresh every 140,
  gamma=.1 and the unchanged reconstruction + clustering KL implementation.

Compare `uniform` (ordinary IDEC), `adaptive` (R=G) and `adaptive_product`
(R=G*S). G still uses saliency to estimate its center; only the pixel-wise
saliency multiplier is removed. Apply the chosen weights in both pretraining
and refinement. No augmentation, saliency tuning, weight softening or stage
changes from the subsequent MNIST diagnosis enter this experiment.

The same student seed is matched across methods, but their pretrained AEs and
K-means centers intentionally differ because pretraining is part of the method.
No class labels, test metrics, early stopping or hyperparameter search select
training updates. Preserve all six new fits, including losses.

## Provenance and reporting

Copy the three seed-0 prediction files byte-for-byte into the extension results,
mark them reused and record their source paths and SHA-256 values. Link both
old manifests and evaluation metadata; preserve the old experiment. Record
the new source/environment manifest, input checksums, map/weight digests,
initialization signatures, model predictions, 10D embeddings, centers and runtimes.
Keep initial and final model checkpoints locally for future diagnostics.

The primary ACC uses a test-set Hungarian assignment consistently for all
nine method/seed combinations. Retain training-mapped ACC as a separately
labelled secondary measure. Also report NMI, ARI, cluster occupancy and sizes.
For the two new seeds, save initial K-means scores separately from final scores.

Report each seed, mean and sample SD across exactly seeds 0/1/2, and matched
method differences with their mean, sample SD and win counts. Three exploratory
seeds are not a confirmatory significance claim; no t-test is planned for this
extension. The test set has already informed earlier method development.
Check metric formulas independently and verify the saved public artifacts from
a fresh Git export before release.
