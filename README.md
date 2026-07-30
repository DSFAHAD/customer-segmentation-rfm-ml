# Customer Intelligence Platform

An end-to-end customer analytics project built on the UCI Online Retail dataset. It combines RFM analysis, dimensionality reduction, clustering, and predictive modeling to turn raw transaction data into customer segments, churn predictions, and spend forecasts.

## Overview

This notebook walks through a complete customer intelligence pipeline: cleaning raw e-commerce transactions, engineering behavioral features, reducing dimensionality with PCA, segmenting customers with K-Means, and building both classification and regression models on top of the resulting customer profiles.

## Dataset

**Source:** [Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (UCI Machine Learning Repository), also available on Kaggle as the [E-Commerce Data](https://www.kaggle.com/datasets/carrie1/ecommerce-data) dataset.

- 541,909 rows, 8 columns
- Transactions from a UK-based online retailer, covering December 2010 to December 2011
- Columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`

## Data Cleaning

- Dropped rows with missing `CustomerID` (135,080 rows)
- Removed cancelled orders (invoice numbers starting with "C")
- Filtered out non-positive `Quantity` and `UnitPrice` values
- Converted `InvoiceDate` to datetime and `CustomerID` to integer
- Engineered `TotalPrice` as `Quantity * UnitPrice`
- Final dataset: 397,884 clean transaction rows

## Feature Engineering (RFM + Extras)

Transactions were aggregated per customer into a feature table of 4,338 customers using:

- **Recency**: days since the customer's last purchase
- **Frequency**: number of unique invoices
- **Monetary**: total amount spent
- **TotalQuantity**: total items purchased
- **UniqueProducts**: number of distinct products bought
- **AvgOrderValue**: average spend per transaction

## Dimensionality Reduction & Clustering

- Standardized features with `StandardScaler`
- Applied PCA to reduce 6 features to 2 components (~70% variance explained on the full set, ~72% after outlier removal)
- Used the elbow method to select **k = 4** for K-Means
- Removed extreme outliers (top 1% by Monetary and Frequency) before final clustering, leaving 4,275 customers

### Customer Segments

| Segment | Description | Count |
|---|---|---|
| Regular | Core, stable customer base | 2,717 |
| Lost/Inactive | High recency, re-engagement opportunity | 1,082 |
| Loyal/High-Value | Frequent, high-spend customers | 470 |
| Big One-Time Spenders | Rare but very high-value purchases | 6 |

## Predictive Modeling

### Churn Classification
Customers with recency over 90 days were labeled as churned (33.8% churn rate).

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.72 | 0.773 |
| Random Forest | 0.68 | 0.733 |

Top churn predictors (Random Forest feature importance): `TotalQuantity`, `Monetary`, `AvgOrderValue`.

### Spend Regression
Predicting `Monetary` value from behavioral features:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 403.80 | 865.25 | 0.851 |
| Random Forest Regressor | 259.27 | 638.04 | 0.919 |

## Key Business Insights

- The majority of customers fall into the "Regular" segment, forming a stable core base
- A significant portion of customers are inactive, representing a re-engagement opportunity
- Loyal/high-value customers are the smallest group but the most profitable, worth prioritizing for retention
- Churn risk is driven more by purchase quantity and spend than by purchase frequency
- Customer spend can be predicted with high accuracy (R² = 0.919) using basic behavioral signals, enabling proactive, CLV-based marketing decisions

## Tech Stack

- **Data processing:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Machine learning:** scikit-learn (StandardScaler, PCA, KMeans, LogisticRegression, RandomForestClassifier, LinearRegression, RandomForestRegressor)

## How to Run

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/carrie1/ecommerce-data) or the [UCI repository](https://archive.ics.uci.edu/dataset/352/online+retail) and update the file path in the notebook
4. Run the notebook cells in order

## Project Structure

```
.
├── uci-dataset.ipynb   # Full analysis: cleaning, RFM, PCA, clustering, classification, regression
└── README.md
```

## Author

Fahad
- GitHub: [@DSFAHAD](https://github.com/DSFAHAD)
- LinkedIn: [fahad-hameed](https://linkedin.com/in/fahad-hameed-7501b5333)
