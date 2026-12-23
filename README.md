# 🌸 Iris Flower Classification — CodeAlpha Internship Task 1

A machine learning project that classifies Iris flower species (**Setosa**, **Versicolor**, **Virginica**) based on sepal and petal measurements using multiple classification algorithms.

---

## 📋 Project Overview

| Item | Details |
|---|---|
| **Dataset** | UCI Iris Dataset (via Scikit-learn) |
| **Samples** | 150 |
| **Features** | 4 (sepal length, sepal width, petal length, petal width) |
| **Classes** | 3 (Setosa, Versicolor, Virginica) |
| **Task Type** | Multi-class Classification |

---

## 🗂️ Project Structure

```
CodeAlpha_iris flower classification/
│
├── iris_classification.py   # Main script — EDA, training, evaluation
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
└── (Generated after running)
    ├── feature_distributions.png
    ├── correlation_heatmap.png
    ├── petal_scatter.png
    ├── confusion_matrix.png
    ├── model_comparison.png
    └── feature_importance.png
```

---

## 🤖 Models Used

| Model | Description |
|---|---|
| Logistic Regression | Linear probabilistic classifier |
| K-Nearest Neighbors | Instance-based distance classifier |
| Decision Tree | Rule-based tree classifier |
| Random Forest | Ensemble of decision trees |
| Support Vector Machine | Maximum-margin hyperplane classifier |

All models are evaluated using **80/20 train-test split** and **5-fold cross-validation**. Features are scaled with `StandardScaler` before training.

---

## 📊 Visualizations Generated

- **Feature Distributions** — Histogram of each feature per species
- **Correlation Heatmap** — Pairwise feature correlations
- **Petal Scatter Plot** — Petal length vs width colored by species
- **Confusion Matrix** — True vs predicted labels for the best model
- **Model Comparison** — Accuracy bar chart across all classifiers
- **Feature Importance** — Random Forest feature importance scores

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/CodeAlpha_iris_flower_classification.git
cd CodeAlpha_iris_flower_classification
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Script
```bash
python iris_classification.py
```

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **Scikit-learn** — Dataset, preprocessing, models, metrics
- **Pandas** — Data manipulation
- **NumPy** — Numerical operations
- **Matplotlib / Seaborn** — Visualizations

---

## 📌 Key Findings

- **Petal length** and **petal width** are the most discriminating features
- **Setosa** is linearly separable from the other two species
- **Versicolor** and **Virginica** have some overlap in feature space
- Most classifiers achieve **95%+ accuracy** on this dataset

---

## 👤 Author

**CodeAlpha Data Science Internship**  
Task 1 — Iris Flower Classification  
[www.codealpha.tech](https://www.codealpha.tech)
