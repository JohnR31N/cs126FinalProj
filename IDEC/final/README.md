# Historical MNIST/USPS reproduction guide

For the current MNIST/SVHN project use the [final submission guide](../submission/README.md).
The instructions below document the earlier `idec-final-v3.0` study. Its PDFs
and editable sources are available in that tagged checkout.

**John Zhang and Ryan Jian · COSI 126A**

The earlier model weights autoencoder pretraining with an image-adaptive circular Gaussian. The ablation fixes the center of the same Gaussian. A third arm uses ordinary IDEC. All 30 students are grouped by dataset, method and seed. [Historical report and slides](https://github.com/JohnR31N/cs126FinalProj/releases/tag/idec-final-v3.0) · [Data and statistical analysis](../digit_gaussian/README.md)

## Setup

Use Python 3.12 and run the commands from the repository root. The recorded GPU runs used PyTorch 2.11.0 with CUDA 12.8. The CPU build suffices to rescore the archived predictions. In PowerShell, create and activate the virtual environment before installing packages.

```powershell
cd IDEC
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

On Linux, use `source .venv/bin/activate` after creating the environment. For CPU-only execution, use `https://download.pytorch.org/whl/cpu` for the PyTorch index. Run the commands below from the `IDEC` directory.

## Rebuild the tables from predictions

```sh
python digit_gaussian_analysis.py --output scratch/digit_scores
python digit_gaussian_figures.py --evidence scratch/digit_scores --output scratch/digit_scores
python -m pytest -q
```

The scorer uses each student's training assignments to freeze one cluster-to-digit mapping, then matches each marked image to its original image. It produces 30 per-seed rows, six dataset/method summaries and 18 two-sided paired tests. The original test uses every held-out digit. The background-penalty calculation uses the 10,000 eligible MNIST and 1,596 eligible USPS pairs. [Assignments and counts](../digit_gaussian/per_seed.csv) · [Summary](../digit_gaussian/summary.csv) · [Full tests and seed differences](../digit_gaussian/paired_tests.csv)

## Train fresh students

```sh
python fit_final.py --datasets mnist usps --arms ordinary fixed adaptive --seeds 0 1 2 3 4 --cache .cache/external --output scratch/digit_fits --device cuda
python digit_gaussian_analysis.py --fits scratch/digit_fits --output scratch/refit_scores
python digit_gaussian_figures.py --evidence scratch/refit_scores --output scratch/refit_scores --weights --cache .cache/external
```

A single `python fit_final.py --seed 0 --output scratch/one_fit` trains MNIST adaptive only. The loader verifies the digit data and evaluation IDs. Set `MNIST_CACHE` to reuse existing MNIST files. Pass `--device cpu` for CPU training. The independent default-command rerun scored 74.54% original and 69.23% marked, compared with 74.40% and 68.06% in the archived primary seed 0. [Rerun assignments](../digit_gaussian/refit/mnist/adaptive/) · [Training and evaluation protocol](../digit_gaussian/design.md)

## Rebuild the report and slides

For the `idec-final-v3.0` checkout, the tables and figures are ready for compilation
in Tectonic. Run these from `IDEC` to regenerate that version's PDFs.

```sh
tectonic report/report.tex
tectonic slides/slides.tex
```

To regenerate their input tables and paired-difference plot as well, run `python digit_gaussian_analysis.py` followed by `python digit_gaussian_figures.py --weights` before compiling. [Editable report](../report/report.tex) · [Mathematical appendix](../report/algorithm.tex) · [Editable slides](../slides/slides.tex)

## Earlier saliency experiments

The CSVs, figures and refit files beside this guide were published with the earlier Gaussian × saliency model. The current release keeps them so that the older analysis remains reproducible. The current tables and default training entry point are linked above. [Earlier release and reproduction instructions](https://github.com/JohnR31N/cs126FinalProj/tree/idec-final-v2.3.1/IDEC/final) · [Earlier component means](ablation.csv) · [Earlier paired contrasts](paired.csv)
