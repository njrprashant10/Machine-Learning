# Foundation Machine Learning Projects

This folder contains foundational supervised-learning projects in vehicle-price regression, insurance-cost analysis, and passenger-survival classification. Each project has its own notebook and focused README.

## Projects

| Project | Task | Dataset | Notebook / guide |
|---|---|---:|---|
| Ford car price prediction | Regression | 17,966 vehicle listings | [FordCarPrediction/README.md](./FordCarPrediction/README.md) · [notebook](./FordCarPrediction/ford.ipynb.ipynb) |
| Medical insurance costs | Regression and feature analysis | 1,338 policyholders | [Notebook](./insurance.ipynb) · [dataset](./insurance.csv) |
| Titanic survival | Classification | 889 cleaned rows | [Titanic project README](./Titanic%20Survival%20Prediction/README.md) · [notebook](./Titanic%20Survival%20Prediction/titanicmodels.ipynb) |

## Ford car price prediction

The Ford project compares two ways to encode categorical vehicle features for a linear-regression price model.

![Ford used-car price regression comparison](../images/ford-price.png)

The one-hot encoded model achieved **0.8397 R²** on its 33% test split, versus **0.7310 R²** for the label-encoded version. The dataset includes a model year of 2060, so unusual records should be reviewed before training.

See the dedicated [Ford project README](./FordCarPrediction/README.md) for details, setup, key findings, and conclusion.

## Medical insurance cost analysis

The notebook explores medical charges, performs feature engineering and encoding, analyzes feature relationships, and evaluates a linear-regression baseline.

![Insurance cost analysis chart](../images/insurance-costs.png)

**Key finding:** Smoker status had the largest inspected Pearson correlation with charges (**+0.787**). The linear-regression baseline reached **0.7688 R²** on an 80/20 holdout split. Correlation should not be interpreted as causation.

See the [insurance notebook](./insurance.ipynb) and [dataset](./insurance.csv).

## General notes

- The notebooks use common Python data-science libraries; see each notebook for its imports and exact workflow.
- Titanic data is loaded through `seaborn.load_dataset("titanic")`, which may require network access.
- The Ford notebook was originally authored for Kaggle and contains a Kaggle-specific CSV path. For local use, change the read path to the sibling file `ford.csv` or run from the project folder with an appropriate relative path.
