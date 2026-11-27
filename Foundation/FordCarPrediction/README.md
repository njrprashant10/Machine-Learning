# Ford Used-Car Price Prediction

This project uses vehicle listing attributes to estimate used Ford car prices. The notebook compares linear regression with one-hot encoding and label encoding for categorical features.

## Project files

- [Notebook](./ford.ipynb.ipynb)
- [Dataset](./ford.csv)
- [Project illustration](../../images/ford-price.svg)

![Ford used-car price regression comparison](../../images/ford-price.svg)

## Dataset and workflow

The CSV contains **17,966 listings** with nine columns: model, year, price, transmission, mileage, fuel type, tax, miles per gallon, and engine size. `price` is the prediction target.

The notebook prepares categorical and numeric features, scales the inputs, then trains linear regression models with two categorical-encoding approaches. Both evaluations use a 33% test split with `random_state=42`.

| Categorical encoding | Test R² | Adjusted R² |
|---|---:|---:|
| **One-hot encoding** | **0.8397** | **0.8387** |
| Label encoding | 0.7310 | 0.7307 |

## Key findings

- The one-hot encoded model explains about **84% of the test-set price variation** and performs better than the label-encoded alternative.
- Label encoding assigns numeric order to categories such as car model; that can imply a false ordering. One-hot encoding avoids that particular assumption.
- Prices range from **£495 to £54,995** in the CSV.
- A recorded year of **2060** is an apparent data-quality anomaly and should be checked before interpreting results or retraining.

## Conclusion

One-hot encoding is the stronger of the two tested approaches for this dataset and model. The score is a single holdout result, not a guarantee of prediction accuracy. Further work could validate the data, use cross-validation, inspect residuals, and compare nonlinear regressors.

## Running locally

Install the notebook dependencies if they are not already available:

```bash
python -m pip install jupyter pandas numpy scikit-learn
```

Open the notebook from this directory. The first data-loading cell contains a Kaggle-specific path; when running locally, point it to the included file, for example:

```python
df = pd.read_csv("ford.csv")
```
