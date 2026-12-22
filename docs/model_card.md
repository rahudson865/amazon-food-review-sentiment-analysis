# Model Card — Balanced Logistic Regression

**Author:** Reese (Reezy) Hudson

## Intended use

A local educational demonstration of supervised classification of food-review text into rating-derived positive or negative sentiment. The model is not designed for decisions about individuals, product safety, or verified product quality.

## Model and preprocessing

- Text normalized for HTML, casing, and whitespace.
- Same-text label conflicts removed; repeated normalized text deduplicated before splitting.
- TF-IDF with unigram and bigram features, minimum document frequency 3, and up to 40,000 features.
- Binary logistic regression with balanced class weights, liblinear solver, and at most 300 iterations.
- A distinct five-class experiment uses the multinomial-capable lbfgs solver.

## Evaluation

| Metric | Binary holdout |
|---|---:|
| Test observations | 7,808 |
| Accuracy | 91.57% |
| Balanced accuracy | 89.10% |
| Macro F1 | 85.42% |
| ROC AUC | 0.9623 |
| Negative precision | 68.31% |
| Negative recall | 85.51% |
| Positive precision | 97.20% |
| Positive recall | 92.69% |

The model is trained on 31,232 cleaned reviews and evaluated on a stratified holdout of 7,808 reviews. The reported metrics are derived from one split, not cross-validation. The demonstration configuration was preselected and is not a validated optimal model.

## Limitations

Label noise, positive-class imbalance, potential product/reviewer overlap, and near-duplicate reviews limit interpretation. The score produced by logistic regression is not calibrated. The model may behave differently for other product domains, languages, or periods. Do not interpret predicted sentiment as a factual quality assessment.

## Reproducibility and safe loading

Train using `python train.py` with the authorized source data. See [environment](environment.md) for the tested dependency versions and [results](results.json) for detailed per-class reports. Saved joblib objects are ignored in Git; only load a model produced by a trusted training pipeline.
