# Credit Card Fraud Detection

Trains three models (logistic regression, decision tree, random forest) to flag fraudulent card transactions.

## Results

- **Precision**: of the transactions the model flagged, how many were really fraud.
- **Recall**: of all the real fraud, how much the model caught.

### On the script's own test set

738 transactions, 148 of them fraud (20%).

| Model | Precision | Recall | Fraud caught | False alarms |
|---|---|---|---|---|
| Logistic regression | 90.6% | 84.5% | 125 of 148 | 13 |
| Decision tree | 91.9% | 84.5% | 125 of 148 | 11 |
| Random forest | **98.4%** | **81.8%** | 121 of 148 | 2 |

### At a realistic fraud rate

The test set above is 20% fraud because the script keeps only 4 legitimate transactions per fraud. In the full dataset, fraud is 0.17%. This table scores the same trained models on every transaction not used for training: 283,085 transactions, 148 of them fraud (0.05%, lower than the full dataset because most of the fraud went into training).

| Model | Precision | Recall | Fraud caught | False alarms |
|---|---|---|---|---|
| Logistic regression | 3.6% | 84.5% | 125 of 148 | 3,312 |
| Decision tree | 2.9% | 84.5% | 125 of 148 | 4,173 |
| Random forest | **17.3%** | **81.8%** | 121 of 148 | 577 |

Recall is unchanged, but precision falls sharply because there are far more legitimate transactions to flag by mistake. The script does not print this second table; it came from a separate check using the script's trained models.

Measured with Python 3.13, scikit-learn 1.10.0, pandas 3.1.2 and numpy 2.6.0. Other versions may give slightly different numbers.

## Running it

The dataset is not in this repository. Download it (about 150 MB) into the project folder:

```bash
curl -O https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

```bash
python credit_card_fraud_detection.py
```
