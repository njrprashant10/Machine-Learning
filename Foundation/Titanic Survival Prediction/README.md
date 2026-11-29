# Titanic Survival Classification

This notebook explores the Titanic passenger dataset and compares multiple classifiers for predicting survival.

## Project files

- [Notebook](./titanicmodels.ipynb)
- [Model comparison figure](../../images/titanic-survival.png)

![Titanic classifier comparison](../../images/titanic-survival.png)

## Workflow

The notebook obtains the data with `seaborn.load_dataset("titanic")`, removes redundant columns, fills missing ages with the age mean, drops the two rows without embarkation data, encodes categorical variables, and compares Logistic Regression, K-Nearest Neighbors, Gaussian Naive Bayes, Decision Tree, and SVM.

The saved Logistic Regression evaluation uses an 80/20 train-test split with `random_state=42`.

| Classifier | Test accuracy |
|---|---:|
| Logistic Regression | **80.34%** |
| K-Nearest Neighbors | 78.09% |
| Gaussian Naive Bayes | 77.53% |
| Decision Tree | 76.97% |
| SVM | **80.34%** |

## Key findings

- Cleaning leaves **889 passenger records** for modeling.
- Logistic Regression and SVM tie for the highest saved test accuracy (**0.8034**).
- The notebook also computes precision, recall, and F1 scores; these are important complements to accuracy when interpreting classification errors.

## Conclusion

The project shows that relatively simple classifiers can achieve a useful baseline on this dataset, with Logistic Regression matching SVM on the reported split. This is a dataset-specific classroom result and should not be treated as a general estimate of real-world survival outcomes.

## Running the notebook

Install the needed libraries and start Jupyter:

```bash
python -m pip install jupyter pandas numpy scikit-learn seaborn matplotlib
jupyter notebook
```

The Titanic data is loaded from Seaborn and may need internet access on first use.
