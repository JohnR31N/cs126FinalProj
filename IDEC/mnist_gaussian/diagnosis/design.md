# Diagnose the MNIST Gaussian-times-saliency failure

This is a post-hoc diagnosis after the seed-0 transfer at commit 61923d8.
Adaptive Gaussian scored 90.79% and its saliency product 82.57%. The saved
contingency tables show 899 additional errors on digits 4 and 9 for the product,
partially offset by improvements elsewhere. Do not treat this observation as
a causal explanation or tune hyperparameters to these test labels.

1. Audit all five original checkpoints against their saved predictions. Compute
   class confusion, reconstruction error by observed intensity, weight concentration,
   and sensitivity of the actual encoder gradients to switching G to G*S.
   Intensity bins and digit labels are diagnostics only, never training information.
2. Freshly pretrain three seed-0 AEs using uniform, G, and G*S weights. Save their
   initial states, centers and predictions. Fork each exact initial state into
   uniform, G and G*S refinement: a 3x3 stage intervention. Use the unchanged
   initialize_logged and refine functions. Check hashes of each fork's starting
   parameters and centers. Save all nine results, including failures.
3. Repeat the complete G/G*S methods for seeds 1 and 2 without changing any
   hyperparameter. These are an exploratory initialization-sensitivity check, not
   a prespecified confirmatory multi-seed result or a model-selection procedure.
4. At each seed-0 initialization, use the same first eight training batches to
   measure encoder-gradient norm and cosine for uniform, G and G*S reconstruction
   against the existing gamma*KL objective, with the same model/target in a row.
   Mean pixel weight one need not imply equal weighted loss or gradient magnitude.

Keep all 60,000/10,000 images, ordering, 100 AE epochs, 5,600 IDEC updates,
K-means 20 restarts, sigma=7, floor=.25 and gamma=.1 unchanged. Save the new
diagonal results separately from the historical ones; inspect replay differences.
Do not replace the old baseline with whichever fresh fit looks better.

A pixel's raw intensity is not a ground-truth semantic relevance label. Lower
reconstruction error, more concentrated weights, or a 4/9 confusion alone does
not prove which image information causes a clustering change. Distinguish
observed failure mode, stage-intervention evidence and still-untested explanations.
