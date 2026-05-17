import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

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

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide",
)

# ── CUSTOM CSS ───────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: #1e1e2e;
    border: 1px solid #313155;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
  }
  .metric-card .val { font-size: 28px; font-weight: 700; color: #fff; }
  .metric-card .lbl { font-size: 12px; color: #888; margin-top: 4px; }
  .step-header {
    background: linear-gradient(90deg, #c0392b22, transparent);
    border-left: 3px solid #c0392b;
    padding: 8px 14px;
    border-radius: 0 8px 8px 0;
    margin: 24px 0 12px;
    font-weight: 600;
  }
</style>
""", unsafe_allow_html=True)

# ── HEADER ───────────────────────────────────────────────────
st.markdown("# 🍷 Wine Quality Prediction")
st.markdown("**KNN Classification** with PCA, Cross-Validation & Hyperparameter Tuning")
st.divider()

# ── SIDEBAR ──────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    uploaded = st.file_uploader("Upload winequality.csv", type=["csv"])
    st.divider()
    st.subheader("Model Settings")
    test_size   = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    quality_threshold = st.slider("Good Wine Threshold (≥)", 6, 8, 7)
    k_max       = st.slider("Max K to Tune", 5, 30, 20)
    cv_folds    = st.slider("CV Folds", 3, 10, 5)
    st.divider()
    run_btn = st.button("🚀 Run Pipeline", use_container_width=True, type="primary")

# ── LOAD DATA ────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    if "Id" in df.columns:
        df.drop(columns=["Id"], inplace=True)
    return df

if uploaded is None:
    st.info("👈 Upload **winequality.csv** in the sidebar to get started.")
    st.markdown("""
    **What this app does:**
    - Loads and explores the Wine Quality dataset
    - Converts quality scores → Good / Bad labels
    - Trains a **KNN classifier** with feature scaling
    - Tunes hyperparameter **K** (1 to N)
    - Runs **k-fold cross validation**
    - Visualizes **PCA** projection
    - Compares KNN vs Logistic Regression vs Random Forest
    """)
    st.stop()

df_raw = load_data(uploaded)

# ── STEPS 1-3: OVERVIEW ──────────────────────────────────────
st.markdown('<div class="step-header">📊 Steps 1–3 — Dataset Overview</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Samples", f"{len(df_raw):,}")
c2.metric("Features", df_raw.shape[1] - 1)
c3.metric("Missing Values", df_raw.isnull().sum().sum())
c4.metric("Quality Range", f"{df_raw['quality'].min()}–{df_raw['quality'].max()}")

with st.expander("📋 Raw Data Preview"):
    st.dataframe(df_raw.head(10), use_container_width=True)
    st.caption(f"Shape: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

with st.expander("📈 Descriptive Statistics"):
    st.dataframe(df_raw.describe(), use_container_width=True)

# ── STEP 4: EDA ───────────────────────────────────────────────
st.markdown('<div class="step-header">🔍 Step 4 — Exploratory Data Analysis</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    counts = df_raw["quality"].value_counts().sort_index()
    colors = ["#922b21","#c0392b","#e67e22","#f39c12","#27ae60","#1abc9c"]
    ax.bar(counts.index, counts.values,
           color=colors[:len(counts)], edgecolor="white", linewidth=0.8)
    ax.set_title("Quality Score Distribution", fontweight="bold")
    ax.set_xlabel("Quality Score"); ax.set_ylabel("Count")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.scatter(df_raw["quality"], df_raw["alcohol"],
               alpha=0.3, c=df_raw["quality"], cmap="RdYlGn", s=15)
    ax.set_title("Alcohol vs Quality", fontweight="bold")
    ax.set_xlabel("Quality Score"); ax.set_ylabel("Alcohol (%)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(10, 4))
corr = df_raw.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap="coolwarm",
            annot=True, fmt=".2f", annot_kws={"size": 8},
            linewidths=0.5, cbar_kws={"shrink": 0.6})
ax.set_title("Feature Correlation Heatmap", fontweight="bold")
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close()

# ── PIPELINE ─────────────────────────────────────────────────
if not run_btn:
    st.info("👈 Click **Run Pipeline** in the sidebar to train the model.")
    st.stop()

# ── STEP 5: BINARIZE ─────────────────────────────────────────
st.markdown('<div class="step-header">🏷️ Step 5 — Binary Classification Labels</div>', unsafe_allow_html=True)

df = df_raw.copy()
df["quality"] = df["quality"].apply(lambda x: 1 if x >= quality_threshold else 0)

good = int(df["quality"].sum())
bad  = len(df) - good

col1, col2, col3 = st.columns(3)
col1.metric("Good Wine (≥ threshold)", good, help=f"Quality ≥ {quality_threshold}")
col2.metric("Bad Wine (< threshold)", bad,  help=f"Quality < {quality_threshold}")
col3.metric("Class Ratio (Good:Bad)", f"1 : {bad//max(good,1)}")

fig, ax = plt.subplots(figsize=(3.5, 3.5))
ax.pie([bad, good], labels=["Bad Wine", "Good Wine"],
       colors=["#c0392b", "#27ae60"], autopct="%1.1f%%",
       startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
ax.set_title("Class Balance", fontweight="bold")
fig.tight_layout()
st.pyplot(fig, use_container_width=False)
plt.close()

# ── STEPS 6–8: PREP ──────────────────────────────────────────
st.markdown('<div class="step-header">⚙️ Steps 6–8 — Scaling & Train-Test Split</div>', unsafe_allow_html=True)

X = df.drop("quality", axis=1)
y = df["quality"]

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=42, stratify=y
)

col1, col2, col3 = st.columns(3)
col1.metric("Train Samples", len(X_train))
col2.metric("Test Samples",  len(X_test))
col3.metric("Features Scaled", X.shape[1])
st.caption("✅ StandardScaler applied — essential for KNN (distance-based algorithm)")

# ── STEPS 9–11: KNN ──────────────────────────────────────────
st.markdown('<div class="step-header">🤖 Steps 9–11 — Train KNN & Evaluate</div>', unsafe_allow_html=True)

with st.spinner("Training KNN (k=5)..."):
    knn5 = KNeighborsClassifier(n_neighbors=5)
    knn5.fit(X_train, y_train)
    y_pred = knn5.predict(X_test)
    acc5   = accuracy_score(y_test, y_pred)

col1, col2, col3, col4 = st.columns(4)
col1.metric("KNN Accuracy (k=5)", f"{acc5:.1%}")

cr = classification_report(y_test, y_pred, target_names=["Bad Wine","Good Wine"], output_dict=True)
col2.metric("Precision (Bad)",  f"{cr['Bad Wine']['precision']:.3f}")
col3.metric("Recall (Bad)",     f"{cr['Bad Wine']['recall']:.3f}")
col4.metric("F1-Score (Bad)",   f"{cr['Bad Wine']['f1-score']:.3f}")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Classification Report")
    cr_df = pd.DataFrame(cr).T.round(3)
    st.dataframe(cr_df, use_container_width=True)

with col2:
    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                           display_labels=["Bad Wine","Good Wine"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("KNN (k=5)", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ── STEP 12: K TUNING ────────────────────────────────────────
st.markdown('<div class="step-header">🔧 Step 12 — Hyperparameter Tuning (Best K)</div>', unsafe_allow_html=True)

with st.spinner(f"Tuning K from 1 to {k_max}..."):
    k_range = range(1, k_max + 1)
    accs = []
    for k in k_range:
        knn_k = KNeighborsClassifier(n_neighbors=k)
        knn_k.fit(X_train, y_train)
        accs.append(accuracy_score(y_test, knn_k.predict(X_test)))

best_k   = list(k_range)[accs.index(max(accs))]
best_acc = max(accs)

col1, col2 = st.columns([3, 1])
with col1:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(k_range, accs, marker="o", color="#2980b9", linewidth=2, markersize=5)
    ax.axvline(best_k, color="#c0392b", linestyle="--", linewidth=1.5,
               label=f"Best k={best_k} ({best_acc:.3f})")
    ax.set_title("Accuracy vs K Value", fontweight="bold")
    ax.set_xlabel("K Value"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    st.metric("Best K", best_k)
    st.metric("Best Accuracy", f"{best_acc:.1%}")

# ── STEP 13: CROSS VALIDATION ────────────────────────────────
st.markdown(f'<div class="step-header">📐 Step 13 — {cv_folds}-Fold Cross Validation</div>', unsafe_allow_html=True)

with st.spinner("Running cross validation..."):
    knn_best   = KNeighborsClassifier(n_neighbors=best_k)
    cv_scores  = cross_val_score(knn_best, X_scaled, y, cv=cv_folds, scoring="accuracy")

cols = st.columns(cv_folds + 2)
for i, score in enumerate(cv_scores):
    cols[i].metric(f"Fold {i+1}", f"{score:.1%}")
cols[-2].metric("Mean", f"{cv_scores.mean():.1%}")
cols[-1].metric("Std Dev", f"±{cv_scores.std():.1%}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.bar([f"Fold {i+1}" for i in range(cv_folds)], cv_scores,
       color="#27ae60", edgecolor="white", alpha=0.85)
ax.axhline(cv_scores.mean(), color="#c0392b", linestyle="--",
           linewidth=1.5, label=f"Mean = {cv_scores.mean():.3f}")
ax.set_ylim(0.7, 1.0); ax.set_ylabel("Accuracy")
ax.set_title(f"{cv_folds}-Fold CV Scores", fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close()

# ── STEP 14: PCA ─────────────────────────────────────────────
st.markdown('<div class="step-header">🔭 Step 14 — PCA Visualization</div>', unsafe_allow_html=True)

pca   = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
ev    = pca.explained_variance_ratio_

col1, col2 = st.columns([2, 1])
with col1:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for cls, label, color in [(0,"Bad Wine","#c0392b"), (1,"Good Wine","#27ae60")]:
        mask = y == cls
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color, label=label, alpha=0.45, s=18, edgecolors="none")
    ax.set_title(f"PCA 2D — {ev[0]:.1%} + {ev[1]:.1%} variance explained",
                 fontweight="bold")
    ax.set_xlabel(f"PC1 ({ev[0]:.1%})")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%})")
    ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    st.metric("PC1 Variance", f"{ev[0]:.1%}")
    st.metric("PC2 Variance", f"{ev[1]:.1%}")
    st.metric("Total Explained", f"{sum(ev):.1%}")
    st.caption("PCA reduces 11 features to 2D for visualization, showing class separability.")

# ── STEP 15: ALGORITHM COMPARISON ────────────────────────────
st.markdown('<div class="step-header">🏆 Step 15 — Algorithm Comparison</div>', unsafe_allow_html=True)

with st.spinner("Training all models..."):
    models = {
        f"KNN (k={best_k})":     KNeighborsClassifier(n_neighbors=best_k),
        "Logistic Regression":   LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":         RandomForestClassifier(n_estimators=100, random_state=42),
    }
    comp = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        comp[name] = round(accuracy_score(y_test, mdl.predict(X_test)), 4)

best_model = max(comp, key=comp.get)
cols = st.columns(len(comp))
for i, (name, acc) in enumerate(comp.items()):
    delta = "🏆 Best" if name == best_model else None
    cols[i].metric(name, f"{acc:.1%}", delta)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    colors_alg = ["#2980b9","#e67e22","#27ae60"]
    bars = ax.barh(list(comp.keys()), list(comp.values()),
                   color=colors_alg, edgecolor="white")
    for bar, val in zip(bars, comp.values()):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.1%}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0.75, 1.0)
    ax.set_xlabel("Accuracy")
    ax.set_title("Algorithm Comparison", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    rf_model = models["Random Forest"]
    fi = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fi.plot(kind="bar", ax=ax, color="#8e44ad", edgecolor="white")
    ax.set_title("Feature Importance (Random Forest)", fontweight="bold")
    ax.set_ylabel("Importance")
    plt.xticks(rotation=35, ha="right", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ── PREDICT YOUR OWN WINE ─────────────────────────────────────
st.divider()
st.markdown("## 🧪 Predict Your Own Wine")
st.caption("Enter chemical properties to classify a wine as Good or Bad")

feature_names = list(X.columns)
defaults = dict(zip(feature_names, df_raw[feature_names].mean().round(2)))

cols = st.columns(4)
user_vals = {}
for i, feat in enumerate(feature_names):
    mn = float(df_raw[feat].min())
    mx = float(df_raw[feat].max())
    user_vals[feat] = cols[i % 4].number_input(
        feat, min_value=mn, max_value=mx, value=float(defaults[feat]), step=0.01
    )

if st.button("🍷 Predict Quality", type="primary"):
    inp = np.array([[user_vals[f] for f in feature_names]])
    inp_scaled = scaler.transform(inp)

    knn_best.fit(X_train, y_train)   # already fitted but ensure
    pred  = knn_best.predict(inp_scaled)[0]
    proba = knn_best.predict_proba(inp_scaled)[0]

    if pred == 1:
        st.success(f"✅ **Good Wine** — Model confidence: {proba[1]:.1%}")
    else:
        st.error(f"❌ **Bad Wine** — Model confidence: {proba[0]:.1%}")

# ── SUMMARY TABLE ────────────────────────────────────────────
st.divider()
st.markdown("## 📋 Results Summary")

summary = {
    "Metric": ["KNN (k=5) Accuracy", f"Best K", f"Best KNN Accuracy",
               f"CV Mean ({cv_folds}-fold)", "CV Std Dev",
               "PCA Variance (PC1+PC2)"] + [f"{n} Accuracy" for n in comp],
    "Value":  [f"{acc5:.1%}", str(best_k), f"{best_acc:.1%}",
               f"{cv_scores.mean():.1%}", f"±{cv_scores.std():.1%}",
               f"{sum(ev):.1%}"] + [f"{v:.1%}" for v in comp.values()]
}
st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

st.caption("🍷 Wine Quality Prediction — KNN, PCA, Cross-Validation | Dataset: Kaggle WineQT")
