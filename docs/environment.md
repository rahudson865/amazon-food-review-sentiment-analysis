# Verified Training Environment

Both experiments completed in the following environment. Six preprocessing and solver-selection tests passed.

| Component | Version |
|---|---|
| Python | 3.12.16 |
| scikit-learn | 1.8.0 |
| pandas | 2.2.3 |
| NumPy | 2.3.5 |
| matplotlib | 3.10.8 |
| joblib | 1.5.3 |

The binary classifiers retain the original liblinear configuration; the five-class logistic regression uses lbfgs to support multinomial classification. A fixed train/test split seed of 42 is used. Numerical results can vary slightly between library versions and platforms.

The local Streamlit source was syntax-checked; the runtime UI was not launched in this environment because Streamlit was unavailable. The fitted model was separately loaded and exercised with synthetic examples.
