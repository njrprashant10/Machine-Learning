# Machine Learning Projects

A collection of practical machine-learning notebooks covering classification, regression, data preparation, and exploratory analysis. Each project includes a focused README with its dataset, workflow, findings, and conclusion.

> **Important:** These projects are educational demonstrations. The heart-disease prediction app is not a medical device and must not be used for diagnosis or treatment decisions.

## Project overview

| Project | Task | Data | Result |
|---|---|---:|---|
| [Heart disease prediction](./Heart%20Disease%20Prediction/README.md) | Classification and Streamlit demo | 918 records | KNN reached **88.59% accuracy** and **0.8986 F1** on the saved test split |
| [Insurance cost analysis](./Foundation/README.md#medical-insurance-cost-analysis) | Regression and feature analysis | 1,338 records | Linear regression reached **0.7688 R²** |
| [Titanic survival](./Foundation/Titanic%20Survival%20Prediction/README.md) | Classification | 889 cleaned rows | Logistic regression and SVM each reached **80.34% accuracy** |
| [Ford used-car prices](./Foundation/FordCarPrediction/README.md) | Regression | 17,966 listings | One-hot encoded linear regression reached **0.8397 R²** |

## Project gallery

### Heart disease prediction

The notebook compares five classifiers and saves the selected KNN model, scaler, and expected column order for a Streamlit app. KNN reached **88.59% accuracy** and **0.8986 F1** on the saved stratified test split.

![Heart disease model comparison and app workflow](./images/heart-disease-app.svg)

**Heart Disease Prediction App**

![Heart disease prediction app](./images/heart-disease-ui.svg)

See the [Heart Disease Prediction README](./Heart%20Disease%20Prediction/README.md) for model results, findings, limitations, and instructions to run the app.

### Medical insurance cost analysis

The notebook explores medical charges, engineers features, measures feature relationships, and evaluates a linear-regression baseline. Its holdout score was **R² = 0.7688**.

![Insurance cost analysis chart](./images/insurance-costs.svg)

See the [insurance project notes](./Foundation/README.md#medical-insurance-cost-analysis) and [notebook](./Foundation/insurance.ipynb).

### Titanic survival classification

The notebook cleans and encodes the passenger data, then compares five classifiers. Logistic Regression and SVM tied at **80.34% test accuracy**.

![Titanic classifier comparison](./images/titanic-survival.svg)

See the [Titanic project README](./Foundation/Titanic%20Survival%20Prediction/README.md) and [notebook](./Foundation/Titanic%20Survival%20Prediction/titanicmodels.ipynb).

### Ford used-car price prediction

The notebook predicts listing prices with linear regression. One-hot encoding reached **0.8397 R²**, compared with **0.7310 R²** using label encoding.

![Ford used-car price regression comparison](./images/ford-price.svg)

See the [Ford project README](./Foundation/FordCarPrediction/README.md) and [notebook](./Foundation/FordCarPrediction/ford.ipynb.ipynb).

## Key insights across projects

- **Preprocessing shapes model outcomes.** Encoding choices matter: one-hot encoding substantially outperformed label encoding in the Ford comparison.
- **Evaluate classification beyond accuracy.** The heart project also reports F1, while the Titanic notebook includes class-level precision, recall, and F1; these metrics help reveal error patterns hidden by a single accuracy score.
- **Feature relationships are dataset-specific.** Smoking status had the strongest inspected linear correlation with insurance charges, while encoded ST-slope and exercise-angina features were associated with heart-disease outcomes. These relationships are not causal evidence.
- **Data quality should be checked before training.** The heart data includes zero-valued measurements addressed in preprocessing, and the Ford dataset contains a year value of 2060 that warrants review.
- **Reported scores are not directly comparable across projects.** The projects use different datasets, targets, split sizes, and evaluation metrics; each score describes its own experiment rather than a universal model ranking.
- **A holdout score is a starting point.** Cross-validation, error analysis, external validation, and testing on representative data would provide stronger evidence of generalization.

## Running the heart-risk demo

Install the app dependencies and launch it from its project folder so the saved model files resolve:

```bash
python -m pip install streamlit pandas joblib scikit-learn
cd "Heart Disease Prediction"
streamlit run app.py
```

Open the local URL printed by Streamlit. The notebooks may also require Jupyter, NumPy, Matplotlib, Seaborn, and SciPy. The Titanic notebook loads its dataset using Seaborn and may need network access the first time.

## Repository structure

```text
.
├── README.md
├── images/
├── Foundation/
│   ├── README.md
│   ├── FordCarPrediction/
│   │   ├── README.md
│   │   ├── ford.csv
│   │   └── ford.ipynb.ipynb
│   ├── Titanic Survival Prediction/
│   │   ├── README.md
│   │   └── titanicmodels.ipynb
│   ├── insurance.csv
│   └── insurance.ipynb
└── Heart Disease Prediction/
    ├── README.md
    ├── HeartDiseasePrediction.ipynb
    ├── app.py
    ├── heart.csv
    ├── KNN_heart.pkl
    ├── columns.pkl
    └── scaler.pkl
```

## Overall conclusion

Together, these projects show how data inspection, cleaning, feature representation, and metric selection influence machine-learning results. They provide useful educational baselines, not production or clinical guarantees. The next steps are to validate suspicious data, use robust cross-validation, analyze model errors, and test generalization on independent, representative datasets. In particular, the heart-disease demo must not be used to guide medical decisions.
