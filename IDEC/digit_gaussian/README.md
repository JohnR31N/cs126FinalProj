# Five-seed Gaussian ablation on MNIST and USPS

**John Zhang and Ryan Jian · COSI 126A**

The comparison tests one component of IDEC pretraining. All students reconstruct the observed clean training image. Ordinary IDEC gives every pixel equal weight. The simple Gaussian weights pixels by their distance from the image midpoint. The final adaptive Gaussian uses the same circular kernel and estimates its center separately for each image. It uses the intensity centroid under a midpoint Gaussian, with the midpoint as a fallback on blank images. Both kernels have a seven-pixel standard deviation and mean weight one. No arm uses saliency. All students then initialize ten centers by K-means and run ordinary IDEC fine-tuning. [Mathematical specification](../report/algorithm.tex) · [Experiment design](design.md) · [Fitting code](../fit_digit_gaussian.py)

## Held-out digit clustering

ACC is the percentage of images assigned to their digit after fitting a cluster-to-digit permutation on the training assignments and labels. The permutation stays fixed across test views. Each cell gives the mean and sample SD across the same five student seeds, 0–4.

| Dataset | Test view | Images | Ordinary IDEC | Fixed Gaussian | Adaptive Gaussian |
|---|---|---:|---:|---:|---:|
| MNIST | Original | 10,000 | 73.23 ± 3.53 | 74.07 ± 2.80 | 76.20 ± 1.36 |
| MNIST | With symbols | 10,000 | 64.62 ± 4.52 | 68.92 ± 2.62 | 70.28 ± 1.47 |
| USPS | Original | 2,007 | 69.95 ± 1.01 | 69.85 ± 0.91 | 69.25 ± 0.61 |
| USPS | With symbols | 1,596 | 66.64 ± 0.83 | 68.05 ± 3.23 | 67.67 ± 1.09 |

Training uses 12,000 clean MNIST or all 7,291 clean USPS training images. For the marked test, two detached grayscale symbols occupy empty regions with a one-pixel guard around the original ink. The edit succeeded on all 10,000 MNIST digits and on 1,596 of 2,007 USPS digits. The paired background penalty is original minus marked accuracy on exactly those same eligible images. Its mean was 8.62, 5.15 and 5.91 percentage points on MNIST and 3.71, 2.87 and 2.33 on USPS, in ordinary, fixed and adaptive order. [Dataset and arm summaries](summary.csv) · [Every seed, denominator and source assignment file](per_seed.csv)

## Paired tests

Each effect uses five within-seed differences. The tables give two-sided paired Student *t* tests (four degrees of freedom), pointwise 95% confidence intervals, raw *p* and Holm-adjusted *p*. We applied one Holm adjustment to all 18 comparisons across two datasets, three method pairs and three outcomes. Positive differences favor the first named method. For the background-penalty contrast, a positive difference means the first method lost fewer points.

| Dataset with symbols | Methods compared | Difference (pp) | 95% CI (pp) | Raw *p* | Holm *p* |
|---|---|---:|---:|---:|---:|
| MNIST | Adaptive − ordinary | +5.67 | [−1.62, +12.96] | 0.0969 | 1.0000 |
| MNIST | Adaptive − fixed | +1.36 | [−2.74, +5.46] | 0.4087 | 1.0000 |
| USPS | Adaptive − ordinary | +1.03 | [−1.03, +3.08] | 0.2372 | 1.0000 |
| USPS | Adaptive − fixed | −0.38 | [−3.84, +3.09] | 0.7783 | 1.0000 |

The adaptive prior had higher mean marked ACC than ordinary IDEC on both datasets. The fixed Gaussian had the highest marked mean on USPS. For the reduction in the matched penalty, adaptive versus ordinary gave +2.70 points on MNIST (raw *p* = 0.0350, Holm *p* = 0.5949) and +1.38 on USPS (0.0443, 0.7086). No comparison reached the Holm-adjusted 0.05 level. The uncertainty concerns initialization on these fixed splits and edits. The five MNIST seeds and the USPS seed-0 results were already known when the method and datasets were selected. [All 18 tests, including the five individual differences for each](paired_tests.csv) · [Marked-image differences by seed](paired.png)

## Where the 30 fits come from

- **MNIST, 15 fits.** The ordinary and fixed students share archives with the matched DEC/IDEC study. The adaptive students are its follow-up's clean-domain centroid arm. The marked view is the first saved rendering for every student. [Ordinary and fixed assignments](../dec_background/results/) · [Adaptive assignments](../gaussian_refinement/results/)
- **USPS, seven previous fits.** Ordinary IDEC contributes seed 0–4. Fixed and adaptive Gaussian-only each contribute the previously saved seed 0. [Ordinary assignments and evaluation IDs](../gaussian_transfer/results/usps/) · [Fixed seed 0](../gaussian_transfer/without_saliency/fixed_results/usps/) · [Adaptive seed 0](../gaussian_transfer/without_saliency/results/usps/)
- **USPS, eight additional fits.** Both Gaussian variants were trained at seeds 1–4 with 100 pretraining epochs and 5,600 IDEC updates. The design and fitting program were recorded before those runs. [New assignments and source manifests](results/usps/) · [Protocol commit](https://github.com/JohnR31N/cs126FinalProj/commit/9a95fd7)
- **Independent rerun.** The public default fit was also exercised separately on MNIST adaptive seed 0. It gave 74.54% original and 69.23% marked. The archived primary seed scored 74.40% and 68.06%. All tables consistently use the original paired seed. [Independent rerun assignments and manifest](refit/mnist/adaptive/)

## Reproduce

Run these commands from `IDEC` after environment setup. Rescoring the archived predictions runs on CPU without downloading images. It checks the evaluation IDs, validates the training manifests and rebuilds the three CSVs and five LaTeX tables. The per-seed file also gives NMI, ARI and the percentage of paired test images that switch clusters. [Environment and PDF build](../final/README.md)

```sh
python digit_gaussian_analysis.py --output scratch/digit_scores
python digit_gaussian_figures.py --evidence scratch/digit_scores --output scratch/digit_scores
python -m pytest -q
```

For a fresh fit of all 30 students, use the following commands. The data loader obtains the original digit data. `MNIST_CACHE` can point to the folder containing the four raw MNIST gzip files. The USPS cache is set independently with `--cache`. The optional `--weights` flag also draws the two training examples and their Gaussian centers.

```sh
python fit_final.py --datasets mnist usps --arms ordinary fixed adaptive --seeds 0 1 2 3 4 --cache .cache/external --output scratch/digit_fits --device cuda
python digit_gaussian_analysis.py --fits scratch/digit_fits --output scratch/refit_scores
python digit_gaussian_figures.py --evidence scratch/refit_scores --output scratch/refit_scores --weights --cache .cache/external
```

`python fit_final.py --seed 0` runs only MNIST adaptive seed 0. Further seeds can be added to a fitting directory using the same source and settings. For the paper's full-MNIST transductive result, the original authors' weights give 88.10% compared with 88.06% in their paper. [Original reproduction record](../reference/result.json)
