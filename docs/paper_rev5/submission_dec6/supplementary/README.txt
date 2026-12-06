Supplementary material for "Doppel: how CNN strong-lens finders are fooled by look-alikes and lens
galaxies, and how to test for it" (Mathur Chakravarthy and Kshirsagar).

run_statistics.json  Per-run summary of the twelve original ablation runs of model S
                     (baseline, A, B, C1, C2, G; seeds 1234 and 7): best epoch, simulated-test AUC
                     and ROC-read TPR at 1 and 10 per cent false positives, SLACS, Huang and
                     CASTLES AUCs, timing, GPU, PyTorch and Python versions, and the dataset
                     manifest hash (aa3390517274). These are the values in Tables A.2 and A.3.
aggregate_runs.py    The script that produced run_statistics.json from each run's metrics.json and
                     evaluation_best.json, and the mean, SD and 95 per cent intervals in Table A.2.
                     TPR@1% is read from each run's ROC curve (field tpr_at_fpr1).

The training code and full per-run records of runs A-C2 are not public (Appendix A.2).
