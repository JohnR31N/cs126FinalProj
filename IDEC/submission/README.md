# Final project: MNIST to SVHN

**John Zhang and Ryan Jian, COSI 126A**

The final project starts with the original IDEC MNIST reproduction and examines
selective reconstruction on MNIST and naturally cluttered SVHN. The proposed
method is adaptive Gaussian reconstruction weighting. Contrast saliency
estimates its center. Both AE pretraining and clustering refinement use the
Gaussian weights, with no pixel-wise saliency multiplier in the selected method.

- [Final report](../report/report.pdf), [editable report](../report/mnist_svhn.tex)
  and [mathematical appendix](../report/mnist_svhn_algorithm.tex).
- [Presentation](../slides/slides.pdf) and [editable Beamer source](../slides/mnist_svhn.tex).
- [Four-method, three-seed evidence](../gaussian_center/README.md).
- [Separate paired DEC/IDEC experiment](../svhn_dec/README.md).
- [Requirement coverage](requirements.md) and [presentation notes](presentation_notes.md).

Adaptive Gaussian improves mean ACC over IDEC on both datasets. Fixed Gaussian
performs better on SVHN. These outcomes are both included in the report. The
controlled MNIST target intervention supports a cost of reconstructing injected
background; the natural-image results do not isolate that mechanism on SVHN.

## Environment and datasets

Use Python 3.12. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r IDEC/requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
cd IDEC
```

On Linux/macOS activate `.venv/bin/activate`. CPU rescoring can use the PyTorch
CPU index at `https://download.pytorch.org/whl/cpu`. Recorded fitting used an
RTX 5080, PyTorch 2.11.0+cu128 and the versions in the manifests. GPU refits are
not guaranteed to be bitwise identical.

MNIST uses 60,000 training and 10,000 official test images. SVHN uses the cropped
RGB 73,257/26,032 splits with no extra data. Dataset loaders download official
files or their documented mirror and verify checksums. `MNIST_CACHE` can point
to existing MNIST IDX files. SVHN cache defaults to `.cache/svhn` inside `IDEC`.

## Verify the saved results on CPU

No dataset download or training is required for these commands:

```sh
python gaussian_center_analysis.py --output scratch/center_check
python svhn_dec_analysis.py --output scratch/dec_check
python -m pytest -q
```

The first command independently verifies the archived 18-row comparison and
six fixed controls, including source and prediction hashes. The second checks
the six DEC/IDEC forks and their three identical paired starts. Saved test
embeddings verify new predictions. The original historical SVHN seed-0 files
contain assignments only. All tables use every stated seed, means and sample SD.

## Fresh training

Run the two additions into new directories:

```sh
python gaussian_center_study.py --output scratch/center_refit --device cuda
python gaussian_center_analysis.py --results scratch/center_refit --output scratch/center_refit_scores
python svhn_dec_study.py --output scratch/dec_refit --device cuda
python svhn_dec_analysis.py --results scratch/dec_refit --output scratch/dec_refit_scores
```

To fit a completely fresh 24-model grid:

```sh
python gaussian_center_study.py --arms uniform fixed adaptive adaptive_product --datasets mnist svhn --seeds 0 1 2 --output scratch/full_refit --device cuda
python gaussian_center_analysis.py --fresh-grid --results scratch/full_refit --output scratch/full_refit_scores
```

The output contains evaluation labels, initial/final assignments, test embeddings,
centers and a manifest per dataset. The default archived-table analyzer preserves
the original 18 outcomes. The `--fresh-grid` command instead requires and scores
all 24 new fits without borrowing archived model outcomes.

Pass `--device cpu` for CPU training. Labels are stored for later scoring and
are not passed into weight construction or the training functions. The selected
method retains the original MLP and all common training hyperparameters.

## Figures and PDFs

Regenerate tables and scientific figures from verified summaries:

```sh
python gaussian_center_analysis.py
python svhn_dec_analysis.py
python submission_assets.py
tectonic report/report.tex
tectonic slides/slides.tex
```

The checked-in derived assets suffice for PDF compilation with Tectonic. The
report and slides include the same raw-table results. `center_findings.tex`,
`dec_findings.tex` and `dec_slide.tex` contain the written interpretation and
must be reconsidered if a fresh run changes the result.

## Attribution and historical evidence

The model/objective implementation follows Guo et al. (IDEC, IJCAI 2017), the
official IDEC repository and Xie et al. (DEC, ICML 2016). The loader cites the
MNIST source and Netzer et al. (SVHN, 2011). The report lists source links.
Our additions are the reconstruction weighting, controlled diagnostics,
paired experiments, analysis and reproducible artifact pipeline.

The author-weight reproduction uses all 70,000 MNIST images for fitting and
scoring and reaches 88.10% ACC. It is separate from the fresh held-out baseline.
The earlier five-seed MNIST/USPS report is preserved in the
[v3.0 release](https://github.com/JohnR31N/cs126FinalProj/releases/tag/idec-final-v3.0).
