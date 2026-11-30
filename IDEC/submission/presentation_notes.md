# Presentation notes

Both authors should understand the entire project. A suggested handoff is after
the method slide, with one person explaining the motivation and method and the
other explaining the evaluation and conclusions. This is a rehearsal suggestion,
not a record of who performed which research work.

1. Introduce the selected method and the question of what reconstruction preserves.
2. Explain the MNIST-to-SVHN transition. The label remains digit identity, while
   the surrounding appearance becomes more complex. Dataset differences alone
   do not identify the cause of lower accuracy.
3. Distinguish the original authors' insight from our critique. Reconstruction
   constrains changes in the embedding. Explain why 88.10% reproduction and the
   held-out baseline use different protocols.
4. Explain the controlled target intervention: same marked input, different
   decoder target. The clean target comes from the generator and is diagnostic.
5. State the research objective as a sentence. State the philosophy in everyday
   language before introducing Gaussian weighting.
6. Explain that saliency only estimates the center. Width stays fixed and a
   weight floor retains some reconstruction everywhere. Both training stages use
   the weights. A contrast map can highlight an irrelevant object.
7. Explain matched data, student seeds and schedules. Labels are only for scoring.
8. Report means and variation. MNIST NMI slightly decreases despite better mean ACC.
9. Report the unfavorable adaptive-center result on SVHN directly. The experiment
   supports a spatial prior more clearly than it supports moving the center.
10. Explain why the best seed-0 product score was insufficient to select a winner.
    A supervised diagnostic probe does not make the clustering method supervised.
11. Explain DEC still has AE pretraining. Only the clustering-stage reconstruction
    term changes within a pair. Use this experiment's own IDEC control.
12. Separate observed performance, causal interpretation and remaining limitations.
13. Backup: normalization, fixed maps, zero-map fallback and the joint objective.
14. Backup: all clustering metrics, sample SD and evaluation convention.

For questions about background suppression, point to the controlled MNIST
intervention and explain that a corresponding SVHN nuisance intervention or probe
has not yet been performed. For questions about the best SVHN variant, report the
fixed Gaussian result rather than presenting adaptive as the universal winner.
