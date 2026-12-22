# Amazon Fine Food Reviews Sentiment Classification

**Reese (Reezy) Hudson** | Natural language processing, supervised learning, and text analytics

## Overview

This project investigates how written food reviews can be translated into structured indicators of consumer sentiment. It builds upon coursework in artificial intelligence by comparing classical text classifiers, addressing class imbalance, and evaluating the distinction between binary sentiment and five-class rating prediction.

The practical objective is to demonstrate how unstructured customer feedback can support review classification and exploratory analysis. The system is a research and learning prototype, not a production recommendation engine.

## Dataset

The supplied review dataset contains **45,164 reviews and 10 columns**. Only the review body (`Text`) is used as a feature; the numeric `Score` supplies the target label.

| Task | Label definitions | Cleaned observations | Training | Test |
|---|---|---:|---:|---:|
| Binary sentiment | 1–2 stars = negative; 4–5 stars = positive; 3-star reviews excluded | 39,040 | 31,232 | 7,808 |
| Five-class rating | 1, 2, 3, 4, or 5 stars | 42,078 | 33,662 | 8,416 |

The raw data is excluded from Git because the source and redistribution rights have not been independently verified. See [data instructions](data/README.md) and the [data dictionary](docs/data_dictionary.md).

## Analytical workflow

1. Inspect the dataset and rating distribution.
2. Normalize markup, HTML entities, casing, and whitespace. Retain negations as text.
3. Remove invalid and empty observations, conflicting same-text label groups, and repeated normalized review text.
4. Use a stratified 80/20 train-test split with a reproducible random seed of 42.
5. Fit count or TF-IDF vectorization inside each model pipeline, using only training observations. TF-IDF uses one- and two-word tokens; vocabulary is capped at 40,000 features for the substantive text classifiers.
6. Compare six models on binary sentiment and three configurations on five-class rating prediction.
7. Report accuracy, balanced accuracy, macro F1, per-class precision and recall, and binary ROC AUC and average precision.
8. Save comparison charts, confusion matrices, complete JSON results, and the balanced logistic regression pipeline for a local demonstration.

## Results

### Binary sentiment

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Majority baseline | 84.44% | 50.00% | 45.78% |
| Count Naive Bayes | 90.95% | 82.72% | 82.75% |
| TF-IDF Naive Bayes | 86.28% | 56.13% | 57.18% |
| TF-IDF logistic regression | 91.80% | 75.51% | 80.82% |
| Balanced logistic regression | 91.57% | 89.10% | 85.42% |
| Complement Naive Bayes | 92.41% | 80.20% | 83.76% |

![Binary model comparison](visualizations/binary_comparison.png)

The positive class represents approximately 84% of cleaned binary reviews, making ordinary accuracy misleading when considered alone. Balanced logistic regression achieved the highest macro F1 and balanced accuracy among the tested models, with a macro F1 of **85.42%**, balanced accuracy of **89.10%**, and ROC AUC of **0.9623**. Complement Naive Bayes achieved the highest overall accuracy (92.41%), but its macro F1 was lower.

![Balanced logistic regression confusion matrix](visualizations/binary_balanced_logistic.png)

The balanced model correctly classified 1,039 of 1,215 negative holdout reviews and 6,111 of 6,593 positive holdout reviews. This illustrates how evaluating performance across both classes provides a more useful picture than relying exclusively on overall accuracy.

### Five-class rating prediction

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Majority baseline | 64.00% | 20.00% | 15.61% |
| TF-IDF Naive Bayes | 64.86% | 21.77% | 18.98% |
| Balanced logistic regression | 66.79% | 51.64% | 49.39% |

![Five-class rating prediction comparison](visualizations/ratings_comparison.png)

Predicting an exact rating is more difficult than classifying positive versus negative sentiment. Balanced logistic regression yielded the highest macro F1 of the three rating configurations (49.39%), highlighting the challenges of differentiating neighboring star ratings using review text alone.

All values are from the completed stratified holdout run. See [complete results](docs/results.json), [model card](docs/model_card.md), and [training environment](docs/environment.md). Results are comparative observations on this holdout, not estimates from an independently validated model-selection process.

## Reproduce locally

Use Python 3.11 or newer. Create or activate a project virtual environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the supplied CSV in `data/reviews.csv`, or supply a path explicitly:

```bash
python train.py
# Alternative:
# python train.py --data "/path/to/Reviews_downsampled_25MB.csv"
```

The training script saves metrics to `docs/results.json`, charts to `visualizations/`, and the demo model to `models/sentiment.joblib`.

Run the preprocessing and solver tests:

```bash
python -m unittest discover -s tests -v
```

Then launch the interactive demonstration:

```bash
python -m streamlit run app.py
```

Enter a review and select **Predict sentiment**. The interface displays a binary rating-derived label and model score. The score is not a calibrated probability.

A trained model may be included in the private project package for convenience; it is ignored in Git, so repository clones must train locally with the dataset. Only load joblib artifacts created by the trusted training workflow. Retrain if the saved model is incompatible with your installed version of scikit-learn.

## Repository structure

```
amazon-food-review-sentiment-analysis/
├── train.py                   # Data preparation, training, and evaluation
├── app.py                     # Local Streamlit demonstration
├── requirements.txt
├── data/README.md             # Dataset placement and access considerations
├── docs/
│   ├── data_dictionary.md
│   ├── environment.md
│   ├── model_card.md
│   └── results.json
├── models/                     # Generated model (ignored in Git)
├── tests/test_train.py
└── visualizations/             # Model comparisons and confusion matrices
```

## Limitations and future work

- Star ratings are proxy labels, not human-annotated sentiment; review text and ratings can disagree.
- Exact normalized duplicates are removed before splitting, but reviewer, product, and near-duplicate overlap can remain.
- A single stratified split is used, without cross-validation, hyperparameter tuning, calibration, or a separate final validation dataset.
- Class weighting improves representation of minority labels but can change decision thresholds and score interpretation.
- The original coursework's Word2Vec experiment is not reproduced in this follow-on implementation.
- A future extension could explore grouped splits by reviewer or product, more robust evaluation of ordinal rating errors, probability calibration, and contemporary language models.

## Author

**Reese (Reezy) Hudson** · Data and Analytics
