# Project Aegis: Intelligent Fraud Defense System

> **A comprehensive AI system for detecting credit card fraud using Ensemble Learning, Deep Neural Networks, and Explainable AI.**

---

## Project Overview
**Scenario:** "FinSecure," a rapidly growing neo-bank, is facing a crisis of fraudulent transactions. As the Lead AI Architect, the objective was to build an end-to-end intelligent defense system capable of detecting anomalies in real-time while minimizing false alarms for VIP clients.

This project implements a full machine learning pipeline—from unsupervised anomaly detection to deep learning—to solve the challenge of **highly imbalanced financial datasets**.

## The Dataset
* **Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
* **Transactions:** 284,807
* **Fraud Cases:** 492 (0.172%)
* **Features:** 28 PCA-transformed components (V1-V28), Time, and Amount.

---

## Tech Stack & Syllabus Coverage

| Component | Technologies Used | Syllabus Topics Covered |
| :--- | :--- | :--- |
| **Data Processing** | `Pandas`, `NumPy`, `RobustScaler` | Feature Engineering, Preprocessing |
| **Imbalance Handling** | `SMOTE` (Synthetic Minority Over-sampling) | Handling Imbalanced Datasets |
| **Unsupervised Learning** | `t-SNE`, `PCA`, `DBSCAN` | Dimensionality Reduction, Pattern Discovery |
| **Supervised Models** | `XGBoost`, `Random Forest` | Ensemble Methods, Gradient Boosting |
| **Deep Learning** | `TensorFlow`, `Keras` (ANN) | Neural Networks, Backpropagation |
| **Explainability** | `SHAP` (or Feature Importance), `Matplotlib` | Model Interpretability, XAI |
| **Optimization** | `RandomizedSearchCV` | Hyperparameter Tuning |

---

## Project Phases

### Phase 1: The Investigation (Unsupervised Learning)
* **Goal:** Visualize the invisible enemy.
* **Actions:**
    * Applied **RobustScaler** to handle extreme outliers in transaction amounts.
    * Used **t-SNE** and **PCA** to reduce dimensions to 2D.
    * **Result:** Visualized distinct "islands" of fraud, proving that fraud patterns are structured and learnable, not random noise.

### Phase 2: Building the Shield (Ensemble Learning)
* **Goal:** Create a robust classification model.
* **Actions:**
    * Solved the 0.17% class imbalance using **SMOTE**.
    * Trained **Random Forest** and **XGBoost** classifiers.
    * Evaluated using **ROC-AUC** and **Recall** (minimizing False Negatives).
* **Result:** XGBoost achieved an AUC > 0.98.

### Phase 3: The Brain (Neural Networks)
* **Goal:** Detect non-linear complex fraud patterns.
* **Actions:**
    * Designed a Deep **Artificial Neural Network (ANN)** using Keras.
    * Architecture: Input -> Dense(32, ReLU) -> Dropout(0.5) -> Dense(16, ReLU) -> Output(Sigmoid).
    * **Result:** The Deep Learning model matched the performance of tree-based models, providing a robust secondary validation system.

### Phase 4: The Boardroom (Explainability & Deployment)
* **Goal:** Explain *why* a transaction was blocked.
* **Actions:**
    * Optimized hyperparameters using **RandomizedSearchCV**.
    * Extracted **Feature Importance** to identify the "Smoking Gun."
    * **Result:** Identified **V14**, **V17**, and **V12** as the strongest indicators of fraud.

---

## Key Results
* **Best Model:** XGBoost / Random Forest (Optimized)
* **ROC-AUC Score:** ~0.97 - 0.99
* **Recall:** ~85% (Successfully detecting the vast majority of fraud attempts)
* **Top Fraud Indicators:** Features `V14` and `V17`.

---

## How to Run
1.  **Install Dependencies:**
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost tensorflow
    ```
2.  **Download Data:** Place `creditcard.csv` in the project root.
3.  **Run Notebook:** Execute `Project_Aegis_Fraud_Detection.ipynb` sequentially.

---

## Conclusion
Project Aegis successfully demonstrates that handling class imbalance (via SMOTE) and using advanced ensemble techniques (XGBoost) significantly outperforms standard approaches. The addition of Model Interpretability ensures that the system is not just accurate, but trustworthy for real-world financial deployment.