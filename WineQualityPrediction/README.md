# 🍷 Wine Quality Prediction
**Using KNN and Machine Learning Techniques**

> Predict whether a wine is **Good** (quality ≥ 7) or **Bad** (quality < 7)  
> based on 11 chemical properties.

---

## Dataset
- **Source:** [Kaggle — Wine Quality Dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset)
- **File:** `dataset/winequality.csv`
- **Samples:** 1,143 red wines
- **Features:** 11 chemical properties (alcohol, pH, acidity, sulphates, etc.)
- **Target:** Binary — Good Wine (1) or Bad Wine (0)

---

## Project Structure

```
WineQualityPrediction/
│
├── dataset/
│   └── winequality.csv          ← Kaggle dataset
│
├── notebooks/
│   └── analysis.ipynb           ← Step-by-step Jupyter notebook
│
├── outputs/                     ← Auto-generated charts & results
│   ├── 01_exploratory_analysis.png
│   ├── 02_confusion_matrix.png
│   ├── 03_k_tuning.png
│   ├── 04_pca.png
│   ├── 05_algorithm_comparison.png
│   ├── 06_feature_importance.png
│   └── results.json
│
├── dashboard.html               ← Interactive results dashboard
├── main.py                      ← Full pipeline script
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python main.py
```

### 3. Open the dashboard
Open `dashboard.html` in any browser — no server needed.

### 4. Run the notebook
```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## ML Pipeline Steps

| Step | Description |
|------|-------------|
| 1    | Import libraries |
| 2    | Load dataset |
| 3    | Exploratory data analysis |
| 4    | Data visualization |
| 5    | Convert to classification (Good/Bad) |
| 6    | Split features and labels |
| 7    | Feature scaling (StandardScaler) |
| 8    | Train-test split (80/20 stratified) |
| 9    | Train KNN model |
| 10   | Make predictions |
| 11   | Evaluate (accuracy, confusion matrix, F1, precision, recall) |
| 12   | Hyperparameter tuning — find best K |
| 13   | 5-fold cross validation |
| 14   | PCA dimensionality reduction + visualization |
| 15   | Algorithm comparison (KNN vs LR vs Random Forest) |

---

## Results Summary

| Metric | Value |
|--------|-------|
| KNN (k=5) Accuracy | 87.3% |
| Best K | 2 |
| Best KNN Accuracy | 88.7% |
| CV Mean (5-fold) | 85.8% ± 1.9% |
| Logistic Regression | 86.5% |
| **Random Forest** | **92.1%** |

### Key Findings
- **Alcohol** has the highest positive correlation with quality (+0.49)
- **Volatile Acidity** has the highest negative correlation (−0.41)
- PCA's first 2 components explain 45.8% of variance
- Dataset is imbalanced: 984 bad wines vs 159 good wines

---

## Course Topics Covered
- ✅ KNN Classification
- ✅ Data Preprocessing & StandardScaler
- ✅ Evaluation Metrics (Precision, Recall, F1, Confusion Matrix)
- ✅ PCA (Dimensionality Reduction)
- ✅ Cross Validation
- ✅ Hyperparameter Tuning
- ✅ Algorithm Comparison
