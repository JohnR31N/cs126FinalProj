# Complete the MNIST ordinary-IDEC baseline for the direct comparison

The user requested comparison with IDEC after the three-seed G/G*S comparison.
The current MNIST diagnosis contains ordinary IDEC only at seed 0, while both
weighted methods have seeds 0/1/2. Add only the missing ordinary-IDEC seeds 1/2.
Keep all seven existing MNIST final results and all nine SVHN results unchanged.

Use `mnist_gaussian_diagnosis.data` for the identical verified full MNIST
60,000/10,000 split, ordering seed 126 and pixel scale 5.1. Reuse
`svhn_saliency_study.initialize_logged` with all-one reconstruction weights:
784-500-500-2000-10 AE, 100 epochs, Adam .001, batch size 256, K-means 20 restarts.
Use `saliency_reweight_study.refine` with weights=None, gamma=.1, 5,600 updates,
and target refresh every 140. No Gaussian, saliency, augmentation, changed
initialization or label-based selection enters these two ordinary-IDEC fits.

For MNIST seed 0 reuse the diagnostic 86.06% ordinary result, matched with its
91.02% G and 82.40% G*S results. Do not substitute the earlier 85.93/90.79/82.57
run or compare the 70,000-image author-weight 88.10% reproduction against this
held-out protocol. Preserve every new result regardless of score.

Record the source manifest, official MNIST checksums, exact parent evaluation
hash, inherited assignment hashes, initial/final predictions and local model
checkpoints. The comparison script will independently rescore all 18 final
dataset/method/seed combinations, then report test-Hungarian ACC, NMI, ARI,
sample SD over exactly three seeds and matched method differences. Keep the
training-mapped ACC convention separately labelled. This remains exploratory;
do not turn three seed observations into a confirmatory significance claim.
