# SVHN: DEC versus IDEC from identical pretrained states

Recorded before the new three-seed fits on November 29, 2026. The earlier
consensus pilot used seed 0 and gave DEC 19.05% versus IDEC 19.94% ACC. It is
retained separately. This study answers the user's request for a direct SVHN
comparison without substituting outcomes into the archived Gaussian study.

For each seed 0, 1 and 2, pretrain one ordinary uniform autoencoder on the full
SVHN training split. Copy its parameters and K-means centers exactly into two
forks. Verify their starting fingerprints. Refine one fork with .1 KL alone
(DEC control), and the other with pixel MSE + .1 KL (IDEC). Use the same optimizer,
ordered batches, 5,600 updates and 140-step target refresh. The KL scaling is
held fixed so removing reconstruction is the only objective change. DEC still
uses reconstruction in its common pretraining stage.

Reuse the existing 3072-500-500-2000-10 mirrored MLP, 100 AE epochs, Adam .001,
batch 256, K-means 20 restarts, input scale uint8/50, data-order seed 126 and
official 73,257/26,032 split. No labels enter either training stage. No extra
split, augmentation, hyperparameter search or early stopping.

Run three fresh paired starts, preserving the earlier baselines as historical
results. Save shared initialization predictions, final predictions/embeddings,
source and prediction hashes, decoder checks, timings and all outcomes. Compare
test-Hungarian ACC, NMI and ARI within each seed and report mean and sample SD.
No statistical significance or SVHN background-causality claim is prespecified.
IDEC may outperform DEC despite uniform reconstruction preserving nuisances,
because reconstruction may also preserve useful information.
