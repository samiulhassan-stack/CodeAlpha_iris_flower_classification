# =============================================================================
# CodeAlpha Internship — Task 1: Iris Flower Classification
# =============================================================================
# Dataset   : UCI Iris dataset (via Scikit-learn)
# Species   : Setosa, Versicolor, Virginica
# Features  : Sepal length, Sepal width, Petal length, Petal width
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import warnings
warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 1. Load Dataset
# -----------------------------------------------------------------------------
print("=" * 60)
print("       IRIS FLOWER CLASSIFICATION — CodeAlpha Task 1")
print("=" * 60)

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="species")

# Map numeric labels to species names
species_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
y_named = y.map(species_map)

df = X.copy()
df["species"] = y_named

print("\n📦 Dataset loaded successfully.")
print(f"   Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Classes: {list(species_map.values())}\n")

# -----------------------------------------------------------------------------
# 2. Exploratory Data Analysis (EDA)
# -----------------------------------------------------------------------------
print("-" * 60)
print("🔍 EXPLORATORY DATA ANALYSIS")
print("-" * 60)

print("\n📊 First 5 rows:")
print(df.head().to_string(index=False))

print("\n📈 Statistical Summary:")
print(df.describe().round(2).to_string())

print("\n🌸 Class Distribution:")
print(df["species"].value_counts().to_string())

print("\n✅ Missing Values:", df.isnull().sum().sum())

# --- Plot 1: Pair Plot ---
print("\n📉 Generating plots...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Feature Distributions by Species", fontsize=15, fontweight="bold")

colors = {"Setosa": "#e74c3c", "Versicolor": "#2ecc71", "Virginica": "#3498db"}
features = iris.feature_names

for ax, feature in zip(axes.flatten(), features):
    for species_name, group in df.groupby("species"):
        ax.hist(group[feature], alpha=0.6, label=species_name,
                color=colors[species_name], bins=15, edgecolor="white")
    ax.set_title(feature.replace(" (cm)", "").title(), fontsize=11)
    ax.set_xlabel("cm")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=120, bbox_inches="tight")
plt.show()
print("   ✅ Saved: feature_distributions.png")

# --- Plot 2: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(7, 5))
corr = X.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.show()
print("   ✅ Saved: correlation_heatmap.png")

# --- Plot 3: Petal Length vs Petal Width Scatter ---
fig, ax = plt.subplots(figsize=(8, 6))
for species_name, group in df.groupby("species"):
    ax.scatter(group["petal length (cm)"], group["petal width (cm)"],
               label=species_name, color=colors[species_name],
               s=70, alpha=0.8, edgecolors="white", linewidth=0.5)
ax.set_xlabel("Petal Length (cm)", fontsize=11)
ax.set_ylabel("Petal Width (cm)", fontsize=11)
ax.set_title("Petal Length vs Petal Width by Species", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("petal_scatter.png", dpi=120, bbox_inches="tight")
plt.show()
print("   ✅ Saved: petal_scatter.png")

# -----------------------------------------------------------------------------
# 3. Data Preprocessing
# -----------------------------------------------------------------------------
print("\n" + "-" * 60)
print("⚙️  DATA PREPROCESSING")
print("-" * 60)

X_array = iris.data
y_array = iris.target

# Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_array, y_array, test_size=0.2, random_state=42, stratify=y_array
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n   Training samples : {X_train.shape[0]}")
print(f"   Testing  samples : {X_test.shape[0]}")
print(f"   Features         : {X_train.shape[1]}")
print("   Scaling          : StandardScaler applied ✅")

# -----------------------------------------------------------------------------
# 4. Model Training & Comparison
# -----------------------------------------------------------------------------
print("\n" + "-" * 60)
print("🤖 MODEL TRAINING & COMPARISON")
print("-" * 60)

models = {
    "Logistic Regression" : LogisticRegression(max_iter=200, random_state=42),
    "K-Nearest Neighbors" : KNeighborsClassifier(n_neighbors=5),
    "Decision Tree"       : DecisionTreeClassifier(random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": SVC(kernel="rbf", random_state=42),
}

results = {}

print(f"\n{'Model':<28} {'Test Acc':>10} {'CV Mean':>10} {'CV Std':>8}")
print("-" * 60)

for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)
    # Test accuracy
    y_pred = model.predict(X_test_scaled)
    test_acc = accuracy_score(y_test, y_pred)
    # 5-fold cross-validation on full dataset
    cv_scores = cross_val_score(model, scaler.fit_transform(X_array), y_array,
                                cv=5, scoring="accuracy")
    results[name] = {
        "model"   : model,
        "test_acc": test_acc,
        "cv_mean" : cv_scores.mean(),
        "cv_std"  : cv_scores.std(),
        "y_pred"  : y_pred,
    }
    print(f"{name:<28} {test_acc:>10.4f} {cv_scores.mean():>10.4f} {cv_scores.std():>8.4f}")

# -----------------------------------------------------------------------------
# 5. Best Model — Detailed Evaluation
# -----------------------------------------------------------------------------
best_name = max(results, key=lambda k: results[k]["cv_mean"])
best      = results[best_name]

print("\n" + "-" * 60)
print(f"🏆 BEST MODEL: {best_name}")
print("-" * 60)

print(f"\n   Test Accuracy    : {best['test_acc'] * 100:.2f}%")
print(f"   CV Accuracy      : {best['cv_mean'] * 100:.2f}% ± {best['cv_std'] * 100:.2f}%")

print("\n📋 Classification Report:")
print(classification_report(y_test, best["y_pred"],
                             target_names=iris.target_names))

# --- Plot 4: Confusion Matrix ---
cm = confusion_matrix(y_test, best["y_pred"])
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names,
            linewidths=0.5, linecolor="gray",
            cbar=False, ax=ax)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("True Label", fontsize=11)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.show()
print("\n   ✅ Saved: confusion_matrix.png")

# --- Plot 5: Model Accuracy Comparison Bar Chart ---
names    = list(results.keys())
cv_means = [results[n]["cv_mean"] * 100 for n in names]
cv_stds  = [results[n]["cv_std"]  * 100 for n in names]
bar_colors = ["#3498db" if n != best_name else "#e74c3c" for n in names]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(names, cv_means, xerr=cv_stds, color=bar_colors,
               edgecolor="white", height=0.5, capsize=4)
ax.set_xlabel("Cross-Validation Accuracy (%)", fontsize=11)
ax.set_title("Model Accuracy Comparison (5-Fold CV)", fontsize=13, fontweight="bold")
ax.set_xlim(85, 102)
ax.axvline(x=100, color="gray", linestyle="--", linewidth=0.8)
for bar, val in zip(bars, cv_means):
    ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=120, bbox_inches="tight")
plt.show()
print("   ✅ Saved: model_comparison.png")

# --- Plot 6: Feature Importance (Random Forest) ---
rf_model = results["Random Forest"]["model"]
importances = rf_model.feature_importances_
feature_names = [f.replace(" (cm)", "") for f in iris.feature_names]
sorted_idx = np.argsort(importances)

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([feature_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color=["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"])
ax.set_xlabel("Importance Score", fontsize=11)
ax.set_title("Feature Importances — Random Forest", fontsize=13, fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120, bbox_inches="tight")
plt.show()
print("   ✅ Saved: feature_importance.png")

# -----------------------------------------------------------------------------
# 6. Sample Predictions
# -----------------------------------------------------------------------------
print("\n" + "-" * 60)
print("🔮 SAMPLE PREDICTIONS (first 10 test samples)")
print("-" * 60)

best_model = best["model"]
sample_preds = best_model.predict(X_test_scaled[:10])
print(f"\n{'#':<4} {'True Species':<18} {'Predicted':<18} {'Match'}")
print("-" * 48)
for i, (true, pred) in enumerate(zip(y_test[:10], sample_preds)):
    t_name = iris.target_names[true]
    p_name = iris.target_names[pred]
    match  = "✅" if true == pred else "❌"
    print(f"{i+1:<4} {t_name:<18} {p_name:<18} {match}")

# -----------------------------------------------------------------------------
# 7. Summary
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("📌 SUMMARY")
print("=" * 60)
print(f"\n  Dataset       : UCI Iris (150 samples, 4 features, 3 classes)")
print(f"  Best Model    : {best_name}")
print(f"  Test Accuracy : {best['test_acc'] * 100:.2f}%")
print(f"  CV Accuracy   : {best['cv_mean'] * 100:.2f}% ± {best['cv_std'] * 100:.2f}%")
print(f"\n  Plots saved   : feature_distributions.png")
print(f"                  correlation_heatmap.png")
print(f"                  petal_scatter.png")
print(f"                  confusion_matrix.png")
print(f"                  model_comparison.png")
print(f"                  feature_importance.png")
print("\n  CodeAlpha Internship — Task 1 Complete ✅")
print("=" * 60)
