# SaturationRBF (pilot)
Build: `make` (C++17). Original MLP source retained as main_mlp.cpp.
Run: `./saturation_rbf train test classification 10 10 3000 0.01 5 --normalize yes --rbf-init kmeans --rbf-width local --penalty all`
Data format: dimension, sample count, then features and target per row. Output TSV. Classification accuracy is percent; macro metrics are fractions. Regression supports mse, huber (pseudo-Huber), logcosh. Normalization uses training statistics only.
Methods: standard, l2, width_reg, dsp_rbf, dsp_broad, dsp_dual, dsp_dual_l2. --lambda-broad defaults to positional lambda; --tau defaults to .8; --l2-alpha defaults to .0001. Widths are exp(rho), bounded relative to training dispersion. Random initialization samples training points; kmeans performs 20 Lloyd iterations. All methods use paired initializations for a given seed. Width regularization targets log(base/sqrt(hidden)).
Dead penalty uses squared hinge on minimum normalized squared distance over training samples per unit (piecewise differentiable, not smooth at nearest-point ties). Broad penalty uses squared hinge on mean activation. Dead/broad diagnostics use training samples and configured thresholds. Non-dead count is not an effective-rank estimate.
Gradient checks default to yes, on first seed per method. --gradient-check no disables them. --seed-start sets first seed. This is a pilot executable, not the full cross-validation/tuning pipeline. Use separate train/test data for actual evaluation.

## v2 additions
`--penalty all` now includes dsp_soft and dsp_soft_l2. The normalized soft minimum is m - T log(mean(exp(-(z-m)/T))), with m=min(z), T=0.25 by default (`--temperature`). dsp_soft_l2 includes the broad penalty and L2. Diagnostics penalty_dead is the hard-min diagnostic, not the soft objective term. Width statistics and output weight norm are reported. Gradient checks also probe narrow and broad widths. Condition number/effective rank are not implemented yet.

Run folds: `python3 run_experiments.py ionosphere --data-dir "$DATA" --task classification --tune`. Optional tuning uses training-only holdout and 3 seeds, selects macro F1 or MSE, and ties broad and dead lambda. Use separate output directories for different configurations; existing completed files are skipped. Monitor: `python3 monitor.py results/ionosphere/yes/local/mse`.

## v3 additions
AAR = mean over hidden units of squared output weights divided by epsilon + mean squared activation. `--aar-alpha` (default 0.0001) controls its coefficient; `--aar-epsilon` (default 0.01) controls denominator stabilization. Methods: aar, aar_broad, aar_dual, aar_soft. The runner tunes AAR alpha using the existing alpha grid; epsilon remains fixed. Soft-min computation skips provably inactive penalties using min(z)+T*log(N) <= F. Diagnostics include unweighted penalty_soft and penalty_aar. Condition number and effective rank are not implemented yet. Hard-min gradient checks may fail at ties; do not interpret these as smooth derivatives.

## v4: diversity regularization
New methods: diversity, diversity_l2, dsp_diversity_l2, dsp_soft_diversity_l2.
Options: --diversity-gamma 0.01 --diversity-epsilon 1e-8.
Penalty: mean squared centered activation correlations, with epsilon added to each variance. Analytic gradients include center and log-width derivatives. Diagnostics: penalty_diversity, mean_correlation (absolute), max_correlation (absolute), condition_number and effective_rank. Spectrum estimated from uncentered activation Gram matrix by Jacobi rotations; condition number is reported as inf for relative singular values <= 1e-7 or rank deficiency. Effective rank is exponential entropy of normalized singular values. Gram-based diagnostics are approximate near rank deficiency. The runner accepts fixed diversity gamma and epsilon; gamma is not automatically tuned. Use a fresh output directory for v4. Existing soft-min and hard-min behavior is unchanged.
