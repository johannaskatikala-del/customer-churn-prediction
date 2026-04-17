# Customer Churn Prediction — E-Commerce

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.3-green)
![AUC--ROC](https://img.shields.io/badge/AUC--ROC-0.92-brightgreen)
![Records](https://img.shields.io/badge/Records-1M%2B-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

End-to-end machine learning pipeline to predict customer churn on a 1M+ record e-commerce dataset.  
Reduced feature space from 80 → 22 using mutual information and recursive feature elimination (RFE).  
Final LightGBM classifier achieved **AUC-ROC 0.92** on held-out test set.

---

## Results

| Metric | Score |
|---|---|
| AUC-ROC | 0.92 |
| Features (original) | 80 |
| Features (selected) | 22 |
| Training records | 800,000 |
| Test records | 200,000 |

---

## Project Structure

```
customer_churn_prediction/
├── data/
│   ├── raw/              # Generated dataset (gitignored)
│   └── processed/        # Cleaned & encoded (gitignored)
├── notebooks/
│   └── churn_prediction.ipynb   # Full end-to-end notebook
├── src/
│   ├── data_generator.py        # Synthetic 1M+ dataset generator
│   ├── feature_selection.py     # MI + RFE pipeline
│   └── model.py                 # LightGBM training & evaluation
├── models/                      # Saved model artifacts (gitignored)
├── reports/
│   └── figures/                 # ROC curve, SHAP plots, etc.
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate dataset
python src/data_generator.py

# 5. Open notebook
jupyter notebook notebooks/churn_prediction.ipynb
```

---

## Key Techniques

- **Synthetic data generation** — 80 realistic e-commerce features across RFM, browsing, engagement, payment, and support dimensions
- **Mutual information scoring** — ranked all 80 features for relevance to churn signal
- **Recursive Feature Elimination (RFE)** — cross-validated selection to final 22 features
- **LightGBM** with early stopping and stratified k-fold cross-validation
- **SHAP** for model interpretability and feature impact visualization
- **Class imbalance handling** via `scale_pos_weight`

---

## Author

**Johannas Meela Katikala**  
M.S. Data Science — University of North Texas (GPA 4.0)  
[LinkedIn](https://linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_USERNAME)
