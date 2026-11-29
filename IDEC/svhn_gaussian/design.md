# SVHN seed-0 adaptive Gaussian times saliency

This user-requested extension follows the completed, negative saliency-only pilot. Those outcomes are known: uniform ACC 19.5375%, saliency in both phases 17.3287%, and shuffled saliency in both phases 11.5742%. Freeze this extension before fitting its three new students. Reuse that pilot's exact official RGB split, architecture, seed 0, optimizer, reconstruction floor .25, map estimator and training budget.

Interpret the requested adaptive center as the saliency-weighted spatial centroid of each image. For pixel coordinates u=(x,y), x,y in {0,...,31}, let mu_i = sum_u S_i(u) u / sum_u S_i(u). Use image center (15.5,15.5) for a zero map. The circular Gaussian is G_i(u)=exp(-||u-mu_i||^2/(2 sigma^2)), with sigma=8 pixels (one quarter of image width). Only the center adapts; width is fixed before outcomes. This has no digit-specific shape feature, supervised object mask or external learned saliency detector. It remains vulnerable to salient background pulling the estimated center.

Fit three new arms, all weighted in both AE pretraining and IDEC refinement:

1. `adaptive`: R=G_i. Saliency is used to estimate the center but is not multiplied into the pixel weights. This is the control for the additional saliency factor, not a wholly saliency-free estimator.
2. `fixed_product`: R=G_fixed S_i, with G_fixed centered at (15.5,15.5).
3. `adaptive_product`: R=G_i S_i, the requested candidate.

For all three, w=.25+.75 R/mean(R), repeated across RGB channels. A zero signal gives uniform weights. This retains the previous mean weight of one and uniform floor. The input and reconstruction target remain the original image; only the reconstruction penalty is weighted. There is no test-time masking. Save all outcomes.

Compare adaptive_product against the archived ordinary IDEC and saliency_both arms, against adaptive to isolate the saliency multiplier, and against fixed_product to isolate adaptive versus fixed center. These are matched seed-0 descriptive contrasts, not t-tests. The ordinary and saliency baselines are reused, not refitted or relabeled as new runs. Report that sequential method development has now exposed this test split; any apparent improvement needs independent seeds or validation before a final-method claim.

Record the previous source manifest using an LF-normalized digest, exact previous assignments/evaluation hashes, the original saliency-array digest, center/width statistics, predictions and fixed test-image previews. The earlier saliency-only evidence and published project report remain unchanged.
