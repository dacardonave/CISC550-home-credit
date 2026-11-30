# Project notes

## Timeline
- Nov 23: EDA, cleaning and preprocessing pipeline
- Nov 30: models (logistic, SVM, tree, ensembles) with CV and tuning
- Dec 4: PCA, K-means, final comparison, threshold, interpretation
- Dec 7: Streamlit app, slides, presentation

## Decisions log
- 02 preprocessing: drop `_MODE`/`_MEDI` when an `_AVG` twin exists (28 cols); drop columns > 60% missing except `OWN_CAR_AGE` (6 cols); missing indicators only for EXT_SOURCE_1/3, AMT_REQ_CREDIT_BUREAU_YEAR and the housing block (EXT_SOURCE_2 is missing in 0.2% of rows, no signal); log1p only where it reduces skew (4 amounts + CREDIT_INCOME_RATIO); one-hot with `min_frequency=0.01`.
- Preprocessor is returned unfitted and goes inside each model pipeline, so CV re-fits it per fold (no leakage).
- Open item for 03: some housing columns have a tiny IQR, so robust scaling gives extreme values; check only if linear/SVM results suffer.
- 03 modeling, part 1: 5-fold stratified CV with the preprocessor inside the pipeline; ROC-AUC and PR-AUC; out-of-fold predictions kept for threshold/lift analysis. Logistic regression ~0.751 ROC-AUC / 0.23 PR-AUC; C and L1/L2 barely matter; class_weight changes the scale of probabilities, not the ranking. Clipping scaled features does not help (closes the open item from 02).
- 03 modeling, part 2: LinearSVC (full train) ~ logistic regression (ROC-AUC 0.750). RBF SVM only on a 20k stratified sample: needs class_weight="balanced" and clipping scaled features to +-5 (gamma="scale" is distorted by outliers: variance 64.7 vs 0.39 after clipping); then it only ties logistic regression on the same rows (0.7397 vs 0.7393). Kernel SVM fit time is noisy on a laptop; ~70-80% of rows become support vectors.
- 03 modeling, part 3: unpruned tree overfits (depth 59, 19,229 leaves; train 1.0 vs val 0.541). Best pre-pruned tree: max_depth=8, min_samples_leaf=1000 (val ROC-AUC 0.727, below logistic 0.751). ccp_alpha best 1e-5 (0.722). Depth-3 tree for explanation: EXT_SOURCE_MEAN, EXT_SOURCE_3, CREDIT_GOODS_RATIO; leaf default rates 35.3% to 2.5%. EXT_SOURCE_MEAN ~75% of importance; 32 of 166 features used. Grid searches cache the preprocessor per fold (joblib Memory in a temp dir).
- Execution time: 03_modeling caches expensive CV results (OOF scores, grid searches) in `models/cv_cache/` via a `cached()` helper. The key includes a hash of `src/data.py`, `src/features.py` and `src/preprocessing.py`, so any change to the preprocessing invalidates the cache automatically. `USE_CACHE = False` or deleting the folder forces a full recomputation. The folder is not versioned (models/ is in .gitignore), so a fresh clone recomputes everything on the first run.
- src/preprocessing.py: one-hot column names cleaned to [0-9A-Za-z_] (`feature_name_combiner`) because LightGBM rejects special characters. 02 re-executed; results unchanged.
- 03 modeling, part 4: Random Forest (300 trees, leaf 50) 0.752 = tie with logistic; LightGBM defaults 0.762, regularized (1000 trees, lr 0.02, subsample 0.8, colsample 0.5, min_child 100) 0.768 / PR-AUC 0.253 / lift 3.44 -> best model. Soft voting LR+RF+LGBM 0.762 (worse than LGBM alone), stacking LR+LGBM 0.767 (no gain, ~9x cost). Ensembles spread importance (top feature 20-26% vs 75% in single tree; 148-152 features used). Candidate for final model: LightGBM.
