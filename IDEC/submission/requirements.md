# Coverage of the course requirements

Checked against `docs/Final Project.pdf` in the repository. The final deliverables
are runnable code, presentation slides and a written report. The course does
not require a positive result or a particular page/slide count.

| Requirement | Final artifact |
|---|---|
| Two named team members | John Zhang and Ryan Jian on report and slide covers |
| Original research question, challenge, philosophy, assumptions and solution | Report sections 1-2, slides 2-3 |
| Reproduced baseline and differences from original protocol | Report section 2 and Table 1, `reference/result.json` |
| Specific limitation and testable hypothesis | Report section 3, controlled target intervention, slides 4-5 |
| Motivated modification and mathematical specification | Report section 4 and Appendix A, slides 6 and 13 |
| Fair baseline comparison with matched schedules | MNIST/SVHN 24-fit comparison and three paired DEC/IDEC starts |
| Multiple seeds, mean and variability | All three seeds, sample SD and paired contrasts |
| Component ablations | Fixed versus adaptive center, Gaussian versus Gaussian times saliency |
| More than one condition and dataset | MNIST, SVHN, and a separate controlled MNIST background diagnosis |
| Appropriate metrics and visualizations | ACC/NMI/ARI tables, image/maps figures and individual seed plots |
| Analysis of negative and mixed findings | Fixed Gaussian wins on SVHN, MNIST NMI tradeoff, saliency product limitations, paired DEC/IDEC findings |
| Computational cost and scope | Recorded timing files and report sections 6-7 |
| Eight required report sections | Sections 1-8 plus an algorithm appendix |
| Code organized by responsibility | Existing model/data/utilities, separate fitters, analyzers and presentation asset generation |
| Saved evidence, seeds, hyperparameters and attribution | NPZ/JSON/CSV files, design documents, manifests, reproduction guide and references |
| Presentation tells a research story | 12 main slides plus 2 technical backup slides |

The adaptive method was selected after earlier exploratory results. That history
is disclosed. The fixed-center and paired DEC extensions have committed designs
from before their new fits. No retrospective claim that all decisions were
prespecified is made. The materials are ready for team review and course upload;
actual presentation participation and submission to the course system remain
the students' actions.
