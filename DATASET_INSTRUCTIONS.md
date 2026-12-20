# Dataset Download Instructions

- **Dataset Name:** Credit Risk Dataset
- **Kaggle Link:** https://www.kaggle.com/datasets/laotse/credit-risk-dataset
- **License:** CC BY-SA 4.0
- **Filename:** `credit_risk_dataset.csv`
- **Size:** 1.8 MB (32,581 rows x 12 columns)

## Option 1: Manual Download from Kaggle
1. Visit https://www.kaggle.com/datasets/laotse/credit-risk-dataset
2. Click **Download** to get `archive.zip`.
3. Extract `credit_risk_dataset.csv` into this `data/` folder.

## Option 2: Kaggle CLI
```bash
pip install kaggle
kaggle datasets download -d laotse/credit-risk-dataset -p data/ --unzip
```
