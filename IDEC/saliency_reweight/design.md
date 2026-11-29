# Saliency-only reconstruction weighting

This requested follow-up removes the adaptive Gaussian from the existing neighborhood-saliency candidate. It retains exactly the same saved teacher maps, interpolation, squashing, training split, student seeds 0–4 and optimization budget. Earlier graph results and earlier USPS baselines are known. No outcome from a saliency-only student is used to select this design.

The prior is that regions highlighted by the unsupervised saliency estimator deserve greater reconstruction weight. This is an assumption about relevance, not a semantic ground-truth mask. For a map S in [0,1], use w=(0.5+S)/(0.5+mean(S)). The uniform floor avoids hard removal and matches the factor in the existing Gaussian product. Weighting is soft; low-saliency regions are still reconstructed.

Run aligned and image-shuffled maps, each with two schedules: weighted pretraining followed by ordinary IDEC, and the same weighted pretraining followed by weighted IDEC. Each schedule pair forks identical pretrained weights and K-means centers. The second schedule directly tests continuous weighted reconstruction during clustering. Fresh clean training only; original and detached-symbol test views, metadata and post-fit training-only Hungarian mapping are unchanged.

USPS has 20 new fits: four arms times five seeds. Prespecify eight contrasts, each for full original ACC and eligible marked ACC: pretraining-only versus fresh pixels, released adaptive Gaussian, Gaussian times the same saliency, and shuffled pretraining-only; both-stages versus pretraining-only, shuffled both-stages, fresh pixels and released adaptive Gaussian. Use two-sided paired t-tests across five student seeds (df=4), pointwise 95% intervals and one Holm family of 16. This is an exploratory follow-up on the already studied split, not an independent confirmatory test. Teacher-map uncertainty is not included in the five student seeds.

Keep the earlier neighborhood study unchanged. Saved map hashes, the earlier source manifest, and source hashes link the new fits to their inputs. Report every arm regardless of outcome.

