# Heart Disease Prediction

This project trains a binary classifier on a heart-disease dataset and provides an interactive Streamlit app for running predictions from user-entered health attributes.

> **Medical disclaimer:** This is an educational demonstration, not a validated clinical tool. Do not use its predictions for diagnosis, treatment, or care decisions.

## Project files

- [Modeling and EDA notebook](./HeartDiseasePrediction.ipynb)
- [Streamlit app](./app.py)
- [Dataset](./heart.csv)
- Saved artifacts: `KNN_heart.pkl`, `scaler.pkl`, and `columns.pkl`
- [Model comparison and app workflow figure](../images/heart-disease-app.svg)
- [Feature association figure](../images/heart-disease-eda.svg)
- [App UI design image](../images/heart-disease-ui.svg)

![Heart disease model comparison and app workflow](../images/heart-disease-app.svg)

### Heart Disease Prediction App

The following image is a visual mockup of the current Streamlit form and input controls; it is a design illustration, not a screenshot of a running app.

![Heart disease prediction app UI design](../images/heart-disease-ui.svg)

## Workflow and model results

The notebook prepares categorical and numeric features, scales them, and compares five classifiers using a stratified 80/20 train-test split (`random_state=42`). The selected KNN model, scaler, and expected input-column order are saved for use by the app.

| Classifier | Accuracy | F1 score |
|---|---:|---:|
| Logistic Regression | 0.8750 | 0.8878 |
| **KNN (selected)** | **0.8859** | **0.8986** |
| Naive Bayes | 0.8696 | 0.8788 |
| Decision Tree | 0.7663 | 0.7795 |
| SVM (RBF kernel) | 0.8641 | 0.8804 |

## Key findings

- KNN has the best saved accuracy and F1 score among the tested classifiers on this split.
- The dataset has **918 rows** and a moderately imbalanced target: **508 positive** and **410 negative** examples.
- In the notebook's encoded-feature analysis, ST slope and exercise-induced angina show notable associations with the target. These are dataset correlations, not causal relationships.
- The app requires the model, scaler, and saved feature-column list to match the notebook's training artifacts.

## Conclusion and limitations

The project demonstrates a complete educational workflow from data preparation and model comparison to interactive inference. A single held-out split does not establish that the model generalizes to other populations. Clinical validation, careful assessment of false positives and false negatives, and appropriate governance would be required before any healthcare use; this repository does not provide those.

## Run the Streamlit app

From the repository root, install the app dependencies and start Streamlit from this project directory:

```bash
python -m pip install streamlit pandas joblib scikit-learn
cd "Heart Disease Prediction"
streamlit run app.py
```

Then open the local address displayed by Streamlit. The app loads its `.pkl` artifacts using paths relative to its working directory, so run it from this folder.
