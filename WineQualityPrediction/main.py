# =============================================================
#  Wine Quality Prediction — Full ML Pipeline
#  Dataset: Kaggle Wine Quality (WineQT.csv)
#  Author: Wine Quality Prediction Project
# =============================================================

# ── STEP 1: Import Libraries ──────────────────────────────────
import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

# ─────────────────────────────────────────────────────────────
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RESULTS = {}          # collect all metrics for dashboard export

# ── STEP 2: Load Dataset ──────────────────────────────────────
print("=" * 60)
print("  WINE QUALITY PREDICTION — ML PIPELINE")
print("=" * 60)

df = pd.read_csv("dataset/winequality.csv")

# Drop the Id column if present (not a feature)
if "Id" in df.columns:
    df.drop(columns=["Id"], inplace=True)

print(f"\n[1] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ── STEP 3: Explore Dataset ───────────────────────────────────
print("\n[2] First 5 rows:")
print(df.head())
print("\n[3] Dataset info:")
print(df.dtypes)
print("\n[4] Missing values:", df.isnull().sum().sum(), "(none expected)")
print("\n[5] Quality distribution:")
print(df["quality"].value_counts().sort_index())

RESULTS["quality_distribution"] = df["quality"].value_counts().sort_index().to_dict()
RESULTS["dataset_shape"] = list(df.shape)
RESULTS["feature_names"] = list(df.drop(columns=["quality"]).columns)

# ── STEP 4: Data Visualisation ────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Wine Quality — Exploratory Analysis", fontsize=15, fontweight="bold")

# 4a — Quality distribution
counts = df["quality"].value_counts().sort_index()
axes[0].bar(counts.index, counts.values,
            color=["#c0392b","#e74c3c","#e67e22","#f39c12","#27ae60","#2ecc71"],
            edgecolor="white", linewidth=0.8)
axes[0].set_title("Quality Score Distribution")
axes[0].set_xlabel("Quality Score")
axes[0].set_ylabel("Count")

# 4b — Alcohol vs Quality
axes[1].scatter(df["quality"], df["alcohol"], alpha=0.35,
                c=df["quality"], cmap="RdYlGn", edgecolors="none", s=20)
axes[1].set_title("Alcohol Content vs Quality")
axes[1].set_xlabel("Quality Score")
axes[1].set_ylabel("Alcohol (%)")

# 4c — Correlation heatmap
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=axes[2], cmap="coolwarm",
            annot=True, fmt=".2f", annot_kws={"size": 6},
            linewidths=0.5, cbar_kws={"shrink": 0.6})
axes[2].set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_exploratory_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[Chart saved] 01_exploratory_analysis.png")

# Store correlation with quality for dashboard
corr_quality = corr["quality"].drop("quality").sort_values(ascending=False)
RESULTS["feature_quality_correlation"] = corr_quality.round(3).to_dict()

# ── STEP 5: Convert to Binary Classification ──────────────────
df["quality"] = df["quality"].apply(lambda x: 1 if x >= 7 else 0)
good  = df["quality"].sum()
bad   = len(df) - good
print(f"\n[6] Binary labels — Good (>=7): {good} | Bad (<7): {bad}")
RESULTS["class_balance"] = {"Good Wine (1)": int(good), "Bad Wine (0)": int(bad)}

# ── STEP 6: Features & Labels ─────────────────────────────────
X = df.drop("quality", axis=1)
y = df["quality"]
feature_names = list(X.columns)

# ── STEP 7: Feature Scaling ───────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\n[7] Features scaled with StandardScaler")

# ── STEP 8: Train-Test Split ──────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"[8] Train size: {len(X_train)} | Test size: {len(X_test)}")

# ── STEP 9 & 10: Train KNN & Predict ─────────────────────────
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
print("\n[9] KNN (k=5) trained and predictions made.")

# ── STEP 11: Evaluate Model ───────────────────────────────────
acc = accuracy_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred)
cr  = classification_report(y_test, y_pred, target_names=["Bad Wine","Good Wine"], output_dict=True)

print(f"\n[10] Accuracy (k=5): {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Bad Wine","Good Wine"]))

RESULTS["knn_k5_accuracy"] = round(acc, 4)
RESULTS["classification_report"] = cr

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["Bad Wine","Good Wine"]).plot(
    ax=ax, colorbar=False, cmap="Blues"
)
ax.set_title("Confusion Matrix — KNN (k=5)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/02_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Chart saved] 02_confusion_matrix.png")

# ── STEP 12: Hyperparameter Tuning (Best K) ───────────────────
k_range    = range(1, 21)
accuracies = []

for k in k_range:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train, y_train)
    accuracies.append(accuracy_score(y_test, knn_k.predict(X_test)))

best_k   = k_range[accuracies.index(max(accuracies))]
best_acc = max(accuracies)
print(f"\n[11] Best K = {best_k}  |  Best Accuracy = {best_acc:.4f}")

RESULTS["k_values"]   = list(k_range)
RESULTS["k_accuracies"] = [round(a, 4) for a in accuracies]
RESULTS["best_k"]     = best_k
RESULTS["best_k_accuracy"] = round(best_acc, 4)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(k_range, accuracies, marker="o", color="#2980b9",
        linewidth=2, markersize=6, label="Test Accuracy")
ax.axvline(best_k, color="#e74c3c", linestyle="--", linewidth=1.5,
           label=f"Best k={best_k} ({best_acc:.3f})")
ax.set_title("KNN — Accuracy vs K Value", fontsize=12, fontweight="bold")
ax.set_xlabel("K Value")
ax.set_ylabel("Accuracy")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/03_k_tuning.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Chart saved] 03_k_tuning.png")

# ── STEP 13: Cross Validation ─────────────────────────────────
knn_best = KNeighborsClassifier(n_neighbors=best_k)
cv_scores = cross_val_score(knn_best, X_scaled, y, cv=5, scoring="accuracy")
print(f"\n[12] Cross-Validation (5-fold) — Scores: {cv_scores.round(4)}")
print(f"     Mean: {cv_scores.mean():.4f}  |  Std: {cv_scores.std():.4f}")

RESULTS["cv_scores"] = [round(s, 4) for s in cv_scores]
RESULTS["cv_mean"]   = round(cv_scores.mean(), 4)
RESULTS["cv_std"]    = round(cv_scores.std(), 4)

# ── STEP 14: PCA Visualization ────────────────────────────────
pca    = PCA(n_components=2)
X_pca  = pca.fit_transform(X_scaled)
ev     = pca.explained_variance_ratio_

fig, ax = plt.subplots(figsize=(7, 5))
colors = {0: "#e74c3c", 1: "#27ae60"}
labels = {0: "Bad Wine", 1: "Good Wine"}
for cls in [0, 1]:
    mask = y == cls
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=colors[cls], label=labels[cls],
               alpha=0.55, s=20, edgecolors="none")
ax.set_title(f"PCA Projection (2D)\nExplained variance: PC1={ev[0]:.1%}, PC2={ev[1]:.1%}",
             fontsize=11, fontweight="bold")
ax.set_xlabel(f"PC1 ({ev[0]:.1%})")
ax.set_ylabel(f"PC2 ({ev[1]:.1%})")
ax.legend()
ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/04_pca.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Chart saved] 04_pca.png")

RESULTS["pca_variance"] = [round(float(ev[0]), 4), round(float(ev[1]), 4)]

# ── STEP 15: Algorithm Comparison ────────────────────────────
models = {
    "KNN (best k)":        KNeighborsClassifier(n_neighbors=best_k),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

comparison = {}
print("\n[13] Algorithm Comparison:")
print(f"  {'Algorithm':<25} {'Accuracy':>10}")
print("  " + "-" * 36)

for name, model in models.items():
    model.fit(X_train, y_train)
    a = accuracy_score(y_test, model.predict(X_test))
    comparison[name] = round(a, 4)
    print(f"  {name:<25} {a:>10.4f}")

RESULTS["algorithm_comparison"] = comparison

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(list(comparison.keys()), list(comparison.values()),
               color=["#3498db","#e67e22","#2ecc71"], edgecolor="white")
for bar, val in zip(bars, comparison.values()):
    ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
            f"{val:.1%}", va="center", fontsize=10, fontweight="bold")
ax.set_xlim(0, 1.05)
ax.set_xlabel("Accuracy")
ax.set_title("Algorithm Comparison", fontsize=12, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/05_algorithm_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Chart saved] 05_algorithm_comparison.png")

# Feature importance from Random Forest
rf = models["Random Forest"]
fi = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
RESULTS["feature_importance"] = fi.round(4).to_dict()

fig, ax = plt.subplots(figsize=(8, 4))
fi.plot(kind="bar", ax=ax, color="#8e44ad", edgecolor="white")
ax.set_title("Feature Importance — Random Forest", fontsize=12, fontweight="bold")
ax.set_xlabel("")
ax.set_ylabel("Importance")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/06_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("[Chart saved] 06_feature_importance.png")

# ── Export Results JSON for Dashboard ────────────────────────
with open(f"{OUTPUT_DIR}/results.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
print("\n[Results saved] outputs/results.json")

print("\n" + "=" * 60)
print("  PIPELINE COMPLETE — all charts saved to /outputs/")
print("=" * 60)
