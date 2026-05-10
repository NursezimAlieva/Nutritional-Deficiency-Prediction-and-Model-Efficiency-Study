# Nutritional Deficiency Prediction in Children
**Design and Analysis of Algorithms Project | Ala-Too International University**

## Overview
This project focuses on predicting nutritional deficiency risks (specifically **edema**) in children using advanced machine learning techniques. By analyzing socio-economic and dietary data, we developed a diagnostic tool that balances high predictive accuracy with computational efficiency.

**Authors:** Alieva Nursezim, Manasova Gulum  
**Instructor:** Dr. Mekia Shigute GASO  

---

## Methodology
We implemented a robust data science pipeline, moving beyond basic preprocessing to ensure clinical reliability:

### 1. Advanced Data Cleaning
* **KNN Imputation (k=5):** Used to handle missing values by preserving multivariate correlations, which is critical for medical biometric data.
* **Outlier Detection:** Implemented **Isolation Forest** (5% contamination) to remove anomalous records and ensure the model learns from representative clinical cases.

### 2. Feature Engineering
We engineered domain-specific features to improve model sensitivity:
* **Weight-to-Age Ratio:** A key pediatric metric capturing physical development relative to chronological age.
* **Feed-Diversity Score:** A non-linear interaction feature combining feeding frequency and food composition quality.
* **MUAC Analysis:** Integration of Mid-Upper Arm Circumference as a significant physiological predictor.

### 3. Model Efficiency & Trade-off Analysis
We compared two state-of-the-art gradient boosting frameworks: **XGBoost** and **LightGBM**.

---

## Experimental Results

| Model | Accuracy | ROC-AUC | Training Time (s) | Inference Time (s) |
| :--- | :--- | :--- | :--- | :--- |
| **LightGBM** | **78.26%** | **0.8104** | **0.0319s** | 0.0010s |
| XGBoost | 76.81% | 0.8065 | 0.1148s | 0.0010s |

### Key Findings:
* **LightGBM** was selected as the superior model for clinical deployment.
* It demonstrated a **72% increase in training efficiency** while achieving higher accuracy.
* High **ROC-AUC (0.81)** scores confirm the model's ability to discriminate between healthy and malnourished states effectively.

---

## Interpretability (SHAP Analysis)
To ensure the "black-box" model is transparent for medical professionals, we used **SHAP (SHapley Additive exPlanations)**.

![SHAP Summary Plot](shap_summary.png)
*Figure 1: SHAP analysis revealing that Weight-to-Age ratio and MUAC are the primary drivers of prediction.*

---

## Clinical Deployment Insight
For real-world use in resource-constrained environments (e.g., rural clinics), **LightGBM** is the most practical choice. Its leaf-wise tree growth strategy allows it to run efficiently on low-power mobile devices without sacrificing the precision needed for early medical intervention.

---

## Project Structure
* `Nutritional_Deficiency_Research.sav`: Original SPSS dataset.
* `main.ipynb`: Python notebook with data cleaning, FE, and model training.
* `shap_summary.png`: Visualized feature importance.
* `Nutritional_Deficiency_Prediction_report.pdf`: Formal academic report.

---

## Requirements
```bash
pip install pandas numpy pyreadstat scikit-learn xgboost lightgbm shap matplotlib
