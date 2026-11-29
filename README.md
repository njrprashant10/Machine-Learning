# Machine Learning Projects

A collection of practical machine-learning notebooks covering regression, classification, feature preparation, and exploratory analysis. Each project includes its dataset, notebook, and findings.

## Project overview

| Project | Task | Data | Result |
|---|---|---:|---|
| [Medical insurance cost analysis](./Foundation/README.md#medical-insurance-cost-analysis) | Regression and feature analysis | 1,338 records | Linear regression reached **0.7688 R²** |
| [Titanic survival](./Foundation/Titanic%20Survival%20Prediction/README.md) | Classification | 889 cleaned rows | Logistic regression and SVM each reached **80.34% accuracy** |
| [Ford used-car prices](./Foundation/FordCarPrediction/README.md) | Regression | 17,966 listings | One-hot encoded linear regression reached **0.8397 R²** |

## Project gallery

### Medical insurance cost analysis

The notebook explores medical charges, engineers features, measures feature relationships, and evaluates a linear-regression baseline. Its holdout score was **R² = 0.7688**.

![Insurance cost analysis chart](./images/insurance-costs.png)

See the [insurance project notes](./Foundation/README.md#medical-insurance-cost-analysis), [notebook](./Foundation/insurance.ipynb), and [dataset](./Foundation/insurance.csv).

### Titanic survival classification

The notebook cleans and encodes the passenger data, then compares five classifiers. Logistic Regression and SVM tied at **80.34% test accuracy**.

![Titanic classifier comparison](./images/titanic-survival.png)

See the [Titanic project README](./Foundation/Titanic%20Survival%20Prediction/README.md) and [notebook](./Foundation/Titanic%20Survival%20Prediction/titanicmodels.ipynb).

### Ford used-car price prediction

The notebook predicts listing prices with linear regression. One-hot encoding reached **0.8397 R²**, compared with **0.7310 R²** using label encoding.

![Ford used-car price regression comparison](./images/ford-price.png)

See the [Ford project README](./Foundation/FordCarPrediction/README.md), [notebook](./Foundation/FordCarPrediction/ford.ipynb.ipynb), and [dataset](./Foundation/FordCarPrediction/ford.csv).

## Key insights

- **Preprocessing shapes model outcomes.** Encoding choices matter: one-hot encoding substantially outperformed label encoding in the Ford comparison.
- **Feature relationships are dataset-specific.** Smoking status had the strongest inspected linear correlation with insurance charges. Correlation is not evidence of causation.
- **Data quality should be checked before training.** The Ford dataset contains a year value of 2060 that warrants review.
- **Reported scores are not directly comparable across projects.** The projects use different datasets, targets, split sizes, and evaluation metrics; each score describes its own experiment.
- **A holdout score is a starting point.** Cross-validation, error analysis, and testing on representative data would provide stronger evidence of generalization.

## Running the notebooks

Install the libraries required by the notebook you want to run, then launch Jupyter:

```bash
python -m pip install jupyter pandas numpy scikit-learn seaborn matplotlib
jupyter notebook
```

The Titanic notebook loads its dataset using Seaborn and may need network access the first time. The Ford notebook contains a Kaggle-specific CSV path; for local use, change it to `ford.csv` or run from the project folder with an appropriate relative path.

## Overall conclusion

Together, these projects show how data inspection, cleaning, feature representation, and metric selection influence machine-learning results. They provide educational baselines, not production guarantees. Further work includes validating suspicious data, using robust cross-validation, analyzing model errors, and testing generalization on independent, representative datasets.
