# Diabetes Risk Prediction - Leakage-Free Model Comparison

Predicting diabetes from 8 routine clinical measurements using the Pima Indians Diabetes Dataset, with a reproducible evaluation that compares six classifiers and tunes the model for medical screening.

## Highlights

- **Correct handling of missing data:** physiologically impossible zeros (blood pressure = 0, BMI = 0, etc.) are treated as missing, then imputed *inside* a scikit-learn `Pipeline`, so no information from the test set leaks into training.
- **Rigorous evaluation:** stratified train/test split, stratified 5-fold cross-validation, fixed random seed, and ROC-AUC computed from predicted probabilities.
- **Six models compared:** Logistic Regression, SVM (RBF), Naive Bayes, Random Forest, Gradient Boosting and XGBoost.
- **Screening-oriented:** decision threshold tuned to raise recall (catching more diabetic patients) instead of optimising accuracy alone.
- **Explainability:** permutation feature importance shows which measurements drive the predictions.

## Results

5-fold cross-validation on the training set (mean ROC-AUC ± std):

| Model | CV ROC-AUC | Test ROC-AUC | Test Recall |
|---|---|---|---|
| Logistic Regression | 0.831 ± 0.023 | 0.824 | 0.51 |
| XGBoost | 0.821 ± 0.024 | 0.824 | 0.61 |
| Gradient Boosting | 0.821 ± 0.020 | 0.823 | 0.52 |
| SVM (RBF) | 0.819 ± 0.007 | 0.795 | 0.55 |
| Random Forest | 0.818 ± 0.014 | 0.811 | 0.55 |
| Naive Bayes | 0.815 ± 0.022 | 0.780 | 0.63 |

**Key findings**

- A simple, scaled Logistic Regression matches the boosted tree models, so extra model complexity does not pay off on this small tabular dataset.
- Lowering the decision threshold from 0.50 to 0.35 raises recall for diabetic patients from **0.51 to 0.69**, a better trade-off for screening.
- **Glucose** is by far the most important feature, followed by **BMI** and **number of pregnancies**.

## Dataset

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) - 768 female patients aged 21+, 8 features, binary outcome (35% positive). Included in this repo as `diabetes.csv`.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (2-hour oral glucose tolerance test) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin-fold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes likelihood based on family history |
| Age | Age in years |

## Method

```
diabetes.csv
   -> replace impossible zeros with NaN
   -> stratified 75/25 train/test split (seed 42)
   -> Pipeline: median imputation -> standard scaling -> classifier
   -> stratified 5-fold CV on train  -> model comparison
   -> fit on full train, evaluate on held-out test
   -> threshold tuning + permutation importance on the best model
```

## How to run

```bash
git clone https://github.com/TPVardhan/ml.git
cd ml
pip install -r requirements.txt
jupyter notebook ml_diabetes.ipynb
```

Or open the notebook directly in Google Colab and upload `diabetes.csv`.

## Limitations and next steps

- Small dataset from a single population; results may not generalise to other groups.
- Insulin is missing for about half the patients; model-based imputation (`IterativeImputer`) is worth testing.
- Next steps: probability calibration, SHAP explanations, and validation on an external dataset.

*This model is a learning and decision-support baseline, not a diagnostic tool.*
