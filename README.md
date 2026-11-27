# Machine Learning Projects

A collection of exploratory data analysis, feature engineering, and supervised machine-learning projects. The notebooks work through real datasets, compare models, and—in the heart disease project—package the selected model behind a small Streamlit interface.

> **Scope:** These projects are educational demonstrations. The heart-disease prediction app is not a medical device and must not be used for diagnosis or treatment decisions.

## Contents

- [Project overview](#project-overview)
- [Projects](#projects)
  - [Heart disease: exploratory analysis](#1-heart-disease-exploratory-analysis)
  - [Heart disease: model and Streamlit app](#2-heart-disease-model-and-streamlit-app)
  - [Medical insurance cost analysis](#3-medical-insurance-cost-analysis)
  - [Titanic survival classification](#4-titanic-survival-classification)
  - [Ford used-car price prediction](#5-ford-used-car-price-prediction)
- [Setup and running the app](#setup-and-running-the-app)
- [Repository structure](#repository-structure)
- [Overall conclusion](#overall-conclusion)

## Project overview

| Project | Problem type | Data | Main result |
|---|---|---:|---|
| Heart-disease EDA | Exploration and feature analysis | 918 records | ST-slope and exercise-angina indicators show the strongest positive linear associations with the target among the encoded features |
| Heart-disease predictor | Binary classification | 918 records | K-nearest neighbors (KNN) reached **88.59% accuracy** and **0.8986 F1** on the notebook's held-out set |
| Insurance costs | Regression and statistical analysis | 1,338 records | Linear regression reached **0.7688 R²**; smoker status had the largest inspected Pearson correlation with charges |
| Titanic survival | Binary classification | 889 rows after cleaning | Logistic regression and SVM each reached **80.34% accuracy** on the notebook's test split |
| Ford car prices | Regression | 17,966 records | One-hot encoded linear regression reached **0.8397 R²**, outperforming the label-encoded version |

The figures below are stored locally in [`images/`](./images/) and are linked from each project section.

## Projects

### 1. Heart disease exploratory analysis

**Notebook:** [Foundation/heart.ipynb](./Foundation/heart.ipynb)  
**Dataset:** [Foundation/heart.csv](./Foundation/heart.csv)

![Heart disease exploratory analysis chart](./images/heart-disease-eda.svg)

This notebook explores the 918-row heart disease dataset, checks completeness and duplicate records, examines distributions and categorical relationships, handles zero-valued cholesterol and resting blood-pressure readings, and applies one-hot encoding and feature analysis.

**Key findings**

- The data has **918 rows**, **12 columns**, no missing values, and no exact duplicate rows.
- The target contains **508 positive** and **410 negative** cases (about 55.3% positive).
- There are **172 zero cholesterol values** and one zero resting blood-pressure value. The notebook replaces these with the corresponding non-zero-column mean.
- Among encoded features, `ST_Slope_Up` has the strongest negative Pearson correlation with the target (**-0.622**); `ST_Slope_Flat` (**+0.554**) and exercise-induced angina (**+0.494**) have the strongest positive correlations.
- These are associations in this dataset, not evidence that any feature causes heart disease.

**Conclusion:** The exploratory work identifies plausible predictive signals and important data-quality issues. Imputation and categorical encoding make the data usable for modeling, but feature associations should be interpreted cautiously and validated on independent clinical data before any real-world use.

### 2. Heart disease model and Streamlit app

**Notebook:** [Heart Disease Prediction/HeartDiseasePrediction.ipynb](./Heart%20Disease%20Prediction/HeartDiseasePrediction.ipynb)  
**App:** [Heart Disease Prediction/app.py](./Heart%20Disease%20Prediction/app.py)  
**Model artifacts:** [`Heart Disease Prediction/`](./Heart%20Disease%20Prediction/) (`KNN_heart.pkl`, `scaler.pkl`, and `columns.pkl`)  
**Dataset:** [Heart Disease Prediction/heart.csv](./Heart%20Disease%20Prediction/heart.csv)

![Heart disease model comparison and app workflow](./images/heart-disease-app.svg)

The notebook prepares the categorical and numeric features, scales the inputs, compares five classifiers on a stratified 80/20 split, and saves the KNN model, scaler, and expected feature-column order. The Streamlit app collects the corresponding inputs and uses those saved artifacts to return a model prediction.

| Classifier | Accuracy | F1 score |
|---|---:|---:|
| Logistic regression | 0.8750 | 0.8878 |
| **KNN (selected)** | **0.8859** | **0.8986** |
| Naive Bayes | 0.8696 | 0.8788 |
| Decision tree | 0.7663 | 0.7795 |
| SVM (RBF kernel) | 0.8641 | 0.8804 |

**Key findings**

- KNN has the strongest reported accuracy and F1 score among the tested models on this split.
- The class distribution is moderately imbalanced (508 positive versus 410 negative), so the F1 score is useful alongside accuracy.
- The app relies on the saved scaler and exact training feature order; these artifacts need to remain alongside `app.py`.

**Conclusion:** The notebook-to-app workflow demonstrates a complete small classification project, from preprocessing through model comparison and interactive inference. The reported test scores are a baseline—not clinical validation—and can vary with data, split, and model settings.

### 3. Medical insurance cost analysis

**Notebook:** [Foundation/insurance.ipynb](./Foundation/insurance.ipynb)  
**Dataset:** [Foundation/insurance.csv](./Foundation/insurance.csv)

![Insurance cost analysis chart](./images/insurance-costs.svg)

This project explores medical insurance charges, cleans and encodes categorical variables, engineers BMI categories, examines feature relationships, and fits a linear-regression baseline.

**Key findings**

- The dataset contains **1,338 records**. Mean charges are approximately **$13,270**, while the median is approximately **$9,382**.
- Smoker status has the strongest inspected Pearson correlation with charges (**+0.787**), followed by age (**+0.298**) and BMI (**+0.196**).
- The linear-regression model reports **R² = 0.7688** on an 80/20 holdout split.
- Correlation is descriptive and does not establish causation; the model score does not guarantee accurate estimates for other populations.

**Conclusion:** Smoking status, age, and BMI are notable signals in this dataset, and the baseline explains a substantial portion of the held-out charge variation. More rigorous validation, residual analysis, and model comparisons would be appropriate before using predictions operationally.

### 4. Titanic survival classification

**Notebook:** [Foundation/titanicmodels.ipynb](./Foundation/titanicmodels.ipynb)

![Titanic model comparison chart](./images/titanic-survival.svg)

The notebook loads the Titanic dataset through Seaborn, removes redundant columns, imputes missing ages, drops the two rows without embarkation data, encodes categories, and compares several classifiers. The main logistic-regression evaluation uses an 80/20 split with `random_state=42`.

| Classifier | Test accuracy |
|---|---:|
| Logistic regression | **0.8034** |
| K-nearest neighbors | 0.7809 |
| Gaussian Naive Bayes | 0.7753 |
| Decision tree | 0.7697 |
| SVM | **0.8034** |

**Key findings**

- The cleaned dataset has **889 rows**; age values are mean-imputed and rows missing embarkation information are removed.
- Logistic regression and SVM tie for the highest saved test accuracy at **80.34%**.
- The notebook also reports class-level precision, recall, and F1 metrics; overall accuracy alone does not capture the different error costs between survivor and non-survivor predictions.

**Conclusion:** The notebook provides a useful baseline comparison and shows that a simple linear classifier can match the SVM result on this particular split. The result is a classroom benchmark, not a guarantee of generalization to different data.

### 5. Ford used-car price prediction

**Notebook:** [Foundation/FordCarPrediction/ford.ipynb.ipynb](./Foundation/FordCarPrediction/ford.ipynb.ipynb)  
**Dataset:** [Foundation/FordCarPrediction/ford.csv](./Foundation/FordCarPrediction/ford.csv)

![Ford used-car price regression comparison](./images/ford-price.svg)

This notebook predicts Ford listing prices from vehicle attributes such as model, year, transmission, mileage, fuel type, tax, fuel economy, and engine size. It compares linear regression using one-hot encoding with a version using label-encoded categories.

| Encoding approach | Test R² | Adjusted R² |
|---|---:|---:|
| **One-hot encoding** | **0.8397** | **0.8387** |
| Label encoding | 0.7310 | 0.7307 |

**Key findings**

- The dataset contains **17,966 listings** across **24 model labels**.
- One-hot encoding improves test R² by about **0.109** over label encoding in the saved experiment.
- The CSV includes a model year of **2060**. Treat this as a data-quality warning and validate unusual values before retraining or interpreting predictions.

**Conclusion:** One-hot encoding produced the stronger of the two tested linear-regression baselines. The result suggests that arbitrary integer labels can be a poor representation for nominal categories; additional cleaning, robust validation, and nonlinear models could be explored next.

## Setup and running the app

The notebooks use common Python data-science packages. A minimal environment for the Streamlit app can be installed with:

```bash
python -m pip install streamlit pandas joblib scikit-learn
```

Run the app from its project directory so its relative model-artifact paths resolve:

```bash
cd "Heart Disease Prediction"
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. The notebook experiments may additionally need Jupyter, NumPy, Matplotlib, Seaborn, and SciPy. The Titanic notebook loads its dataset using `seaborn.load_dataset("titanic")`, which may require network access the first time.

## Repository structure

```text
.
├── README.md
├── images/
│   ├── ford-price.svg
│   ├── heart-disease-app.svg
│   ├── heart-disease-eda.svg
│   ├── insurance-costs.svg
│   └── titanic-survival.svg
├── Foundation/
│   ├── FordCarPrediction/
│   │   ├── ford.csv
│   │   └── ford.ipynb.ipynb
│   ├── heart.csv
│   ├── heart.ipynb
│   ├── insurance.csv
│   ├── insurance.ipynb
│   └── titanicmodels.ipynb
└── Heart Disease Prediction/
    ├── HeartDiseasePrediction.ipynb
    ├── app.py
    ├── heart.csv
    ├── KNN_heart.pkl
    ├── columns.pkl
    └── scaler.pkl
```

## Overall conclusion

Together, these projects demonstrate a practical workflow: inspect and clean data, encode and scale features where appropriate, compare baseline models, and evaluate predictions on held-out data. The results are dataset- and split-specific. The most useful next steps are to improve validation (for example, cross-validation), investigate data quality and leakage, examine error patterns, and avoid treating exploratory associations or model predictions as causal or professional advice.
