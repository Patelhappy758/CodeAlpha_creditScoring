"""
Credit Scoring Model
====================
Predicts an individual's creditworthiness using past financial data.

Algorithms: Logistic Regression, Decision Tree, Random Forest
Evaluation: Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix

Author : CodeAlpha Internship Project
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── 1. DATASET GENERATION ────────────────────────────────────────────────────
# Generate a realistic synthetic credit-scoring dataset
# (Replace this section with pd.read_csv("your_dataset.csv") for real data)

def generate_credit_dataset(n_samples: int = 5000) -> pd.DataFrame:
    """
    Create a synthetic credit dataset with realistic feature distributions.

    Features generated:
        - age                : Applicant age (21-70)
        - annual_income      : Yearly income in USD
        - monthly_expenses   : Monthly living expenses
        - total_debt         : Outstanding debt balance
        - num_credit_cards   : Number of active credit cards
        - num_loans          : Number of active loans
        - credit_history_yrs : Length of credit history in years
        - late_payments      : Count of late payments in last 2 years
        - missed_payments    : Count of missed payments in last 2 years
        - credit_utilization : Ratio of used credit to available credit (0-1)
        - employment_status  : Employed / Self-employed / Unemployed
        - home_ownership     : Own / Rent / Mortgage
        - loan_amount        : Requested loan amount
        - loan_purpose       : Purpose of current loan application
        - creditworthy       : Target (1 = Good, 0 = Bad)
    """
    n = n_samples

    age = np.random.randint(21, 71, size=n)
    annual_income = np.random.lognormal(mean=10.8, sigma=0.5, size=n).astype(int)
    monthly_expenses = (annual_income / 12 * np.random.uniform(0.3, 0.85, size=n)).astype(int)
    total_debt = (annual_income * np.random.uniform(0.0, 2.5, size=n)).astype(int)
    num_credit_cards = np.random.poisson(lam=3, size=n)
    num_loans = np.random.poisson(lam=1.5, size=n)
    credit_history_yrs = np.clip(age - 18 - np.random.randint(0, 10, size=n), 0, 50)
    late_payments = np.random.poisson(lam=1.2, size=n)
    missed_payments = np.random.poisson(lam=0.5, size=n)
    credit_utilization = np.clip(np.random.beta(2, 5, size=n) + missed_payments * 0.05, 0, 1)

    employment_status = np.random.choice(
        ["Employed", "Self-employed", "Unemployed"], size=n, p=[0.65, 0.25, 0.10]
    )
    home_ownership = np.random.choice(
        ["Own", "Rent", "Mortgage"], size=n, p=[0.30, 0.40, 0.30]
    )
    loan_amount = (annual_income * np.random.uniform(0.1, 1.5, size=n)).astype(int)
    loan_purpose = np.random.choice(
        ["Education", "Home", "Auto", "Personal", "Business"], size=n
    )

    # ── Target variable (creditworthy) ──
    # Higher income, longer history, fewer missed payments -> more creditworthy
    score = (
        0.25 * (annual_income / annual_income.max())
        + 0.20 * (credit_history_yrs / max(credit_history_yrs.max(), 1))
        - 0.20 * (total_debt / max(total_debt.max(), 1))
        - 0.15 * (missed_payments / max(missed_payments.max(), 1))
        - 0.10 * (late_payments / max(late_payments.max(), 1))
        - 0.10 * credit_utilization
    )
    # Add noise and convert to binary
    score += np.random.normal(0, 0.1, size=n)
    threshold = np.percentile(score, 35)  # ~35% default rate
    creditworthy = (score > threshold).astype(int)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "monthly_expenses": monthly_expenses,
        "total_debt": total_debt,
        "num_credit_cards": num_credit_cards,
        "num_loans": num_loans,
        "credit_history_yrs": credit_history_yrs,
        "late_payments": late_payments,
        "missed_payments": missed_payments,
        "credit_utilization": credit_utilization,
        "employment_status": employment_status,
        "home_ownership": home_ownership,
        "loan_amount": loan_amount,
        "loan_purpose": loan_purpose,
        "creditworthy": creditworthy,
    })
    return df


print("=" * 70)
print("       CREDIT SCORING MODEL - CREDITWORTHINESS PREDICTION")
print("=" * 70)

df = generate_credit_dataset(5000)
print(f"\n[OK] Dataset generated: {df.shape[0]} samples, {df.shape[1]} features")
print(f"\nClass distribution:\n{df['creditworthy'].value_counts().rename({1: 'Good (1)', 0: 'Bad (0)'})}")

# ── 2. EXPLORATORY DATA ANALYSIS ─────────────────────────────────────────────
print("\n" + "-" * 70)
print("  EXPLORATORY DATA ANALYSIS")
print("-" * 70)

print("\n[DATA] Dataset Info:")
print(df.describe().round(2).to_string())

print("\n[DATA] First 5 rows:")
print(df.head().to_string())

# ── Correlation heatmap ──
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
plt.figure(figsize=(12, 8))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
    center=0, square=True, linewidths=0.5,
    cbar_kws={"shrink": 0.8, "label": "Correlation"},
)
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[PLOT] Correlation heatmap saved -> correlation_heatmap.png")

# ── Target distribution ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df["creditworthy"].value_counts().plot.pie(
    ax=axes[0], autopct="%1.1f%%", colors=["#e74c3c", "#2ecc71"],
    labels=["Bad (0)", "Good (1)"], startangle=90, explode=(0.05, 0),
)
axes[0].set_title("Creditworthiness Distribution", fontweight="bold")
axes[0].set_ylabel("")

sns.histplot(data=df, x="annual_income", hue="creditworthy", kde=True,
             ax=axes[1], palette={0: "#e74c3c", 1: "#2ecc71"}, bins=40)
axes[1].set_title("Income Distribution by Creditworthiness", fontweight="bold")
axes[1].set_xlabel("Annual Income (USD)")
plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT] Distribution plots saved  -> eda_distributions.png")


# ── 3. FEATURE ENGINEERING ────────────────────────────────────────────────────
print("\n" + "-" * 70)
print("  FEATURE ENGINEERING")
print("-" * 70)

# Debt-to-Income ratio
df["debt_to_income"] = df["total_debt"] / (df["annual_income"] + 1)

# Monthly savings rate
df["monthly_savings"] = (df["annual_income"] / 12) - df["monthly_expenses"]
df["savings_rate"] = df["monthly_savings"] / (df["annual_income"] / 12 + 1)

# Loan-to-income ratio
df["loan_to_income"] = df["loan_amount"] / (df["annual_income"] + 1)

# Total delinquencies
df["total_delinquencies"] = df["late_payments"] + df["missed_payments"]

# Credit cards per loan
df["cards_per_loan"] = df["num_credit_cards"] / (df["num_loans"] + 1)

# Expense-to-income ratio
df["expense_to_income"] = df["monthly_expenses"] / (df["annual_income"] / 12 + 1)

# Is young borrower (age < 25)
df["is_young"] = (df["age"] < 25).astype(int)

# Has long credit history (> 10 years)
df["long_credit_history"] = (df["credit_history_yrs"] > 10).astype(int)

engineered_features = [
    "debt_to_income", "monthly_savings", "savings_rate",
    "loan_to_income", "total_delinquencies", "cards_per_loan",
    "expense_to_income", "is_young", "long_credit_history",
]
print(f"\n[OK] {len(engineered_features)} new features created:")
for feat in engineered_features:
    print(f"   - {feat}")


# ── 4. DATA PREPROCESSING ────────────────────────────────────────────────────
print("\n" + "-" * 70)
print("  DATA PREPROCESSING")
print("-" * 70)

# Encode categorical variables
label_encoders = {}
categorical_cols = ["employment_status", "home_ownership", "loan_purpose"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col + "_encoded"] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"   [ENC] Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Define feature set (drop original categorical + target)
drop_cols = categorical_cols + ["creditworthy", "monthly_savings"]
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].values
y = df["creditworthy"].values

# Train / Test split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n[OK] Train set: {X_train.shape[0]} samples")
print(f"[OK] Test  set: {X_test.shape[0]} samples")
print(f"[OK] Features : {X_train.shape[1]}")


# ── 5. MODEL TRAINING & EVALUATION ───────────────────────────────────────────
print("\n" + "-" * 70)
print("  MODEL TRAINING & EVALUATION")
print("-" * 70)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, solver="lbfgs", random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8, min_samples_split=10, min_samples_leaf=5, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5,
        min_samples_leaf=3, random_state=42, n_jobs=-1
    ),
}

results = {}

for name, model in models.items():
    print(f"\n{'=' * 50}")
    print(f"  >> {name}")
    print(f"{'=' * 50}")

    # Use scaled data for Logistic Regression, raw for tree-based
    if name == "Logistic Regression":
        X_tr, X_te = X_train_scaled, X_test_scaled
    else:
        X_tr, X_te = X_train, X_test

    # Fit
    model.fit(X_tr, y_train)

    # Predict
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, X_tr, y_train, cv=cv, scoring="roc_auc"
    )

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }

    print(f"\n  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc:.4f}")
    print(f"  CV AUC    : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Bad (0)", "Good (1)"]))


# ── 6. MODEL COMPARISON ──────────────────────────────────────────────────────
print("\n" + "-" * 70)
print("  MODEL COMPARISON SUMMARY")
print("-" * 70)

comparison_df = pd.DataFrame({
    name: {
        "Accuracy": r["accuracy"],
        "Precision": r["precision"],
        "Recall": r["recall"],
        "F1-Score": r["f1"],
        "ROC-AUC": r["roc_auc"],
        "CV AUC (mean)": r["cv_mean"],
    }
    for name, r in results.items()
}).T

print("\n" + comparison_df.round(4).to_string())

best_model_name = comparison_df["ROC-AUC"].idxmax()
print(f"\n** Best Model (by ROC-AUC): {best_model_name} "
      f"(AUC = {comparison_df.loc[best_model_name, 'ROC-AUC']:.4f})")


# ── 7. VISUALIZATIONS ────────────────────────────────────────────────────────
print("\n" + "-" * 70)
print("  GENERATING VISUALIZATIONS")
print("-" * 70)

# ── 7a. ROC Curves ──
fig, ax = plt.subplots(figsize=(9, 7))
colors = {"Logistic Regression": "#3498db", "Decision Tree": "#e67e22", "Random Forest": "#2ecc71"}

for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
    ax.plot(fpr, tpr, label=f"{name} (AUC = {r['roc_auc']:.3f})",
            color=colors[name], linewidth=2.5)

ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Classifier")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves - Model Comparison", fontsize=14, fontweight="bold")
ax.legend(fontsize=11, loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT] ROC curves saved         -> roc_curves.png")

# ── 7b. Confusion Matrices ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (name, r) in enumerate(results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
        xticklabels=["Bad", "Good"], yticklabels=["Bad", "Good"],
        cbar=False, annot_kws={"size": 14},
    )
    axes[idx].set_title(f"{name}", fontsize=12, fontweight="bold")
    axes[idx].set_xlabel("Predicted")
    axes[idx].set_ylabel("Actual")

plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT] Confusion matrices saved -> confusion_matrices.png")

# ── 7c. Feature Importance (Random Forest) ──
rf_model = results["Random Forest"]["model"]
importances = rf_model.feature_importances_
feat_imp_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": importances,
}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(feat_imp_df["Feature"], feat_imp_df["Importance"], color="#2ecc71", edgecolor="white")
ax.set_xlabel("Importance", fontsize=12)
ax.set_title("Feature Importance - Random Forest", fontsize=14, fontweight="bold")
ax.grid(axis="x", alpha=0.3)

# Highlight top 5 features
top5 = feat_imp_df.tail(5)["Feature"].tolist()
for bar, feat in zip(bars, feat_imp_df["Feature"]):
    if feat in top5:
        bar.set_color("#27ae60")
        bar.set_edgecolor("#1e8449")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT] Feature importance saved  -> feature_importance.png")

# ── 7d. Metrics Comparison Bar Chart ──
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
x = np.arange(len(metrics_to_plot))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
for i, (name, color) in enumerate(colors.items()):
    values = [comparison_df.loc[name, m] for m in metrics_to_plot]
    ax.bar(x + i * width, values, width, label=name, color=color, edgecolor="white", linewidth=0.8)

ax.set_xticks(x + width)
ax.set_xticklabels(metrics_to_plot, fontsize=11)
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)

# Add value labels
for i, (name, color) in enumerate(colors.items()):
    values = [comparison_df.loc[name, m] for m in metrics_to_plot]
    for j, v in enumerate(values):
        ax.text(j + i * width, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[PLOT] Metrics comparison saved  -> metrics_comparison.png")


# ── 8. FINAL SUMMARY ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  FINAL SUMMARY")
print("=" * 70)
print(f"""
  Dataset          : 5,000 synthetic credit records
  Features Used    : {len(feature_cols)} (including {len(engineered_features)} engineered)
  Train / Test     : 80% / 20% (stratified)
  Best Model       : {best_model_name}
  Best ROC-AUC     : {comparison_df.loc[best_model_name, 'ROC-AUC']:.4f}
  Best F1-Score    : {comparison_df.loc[best_model_name, 'F1-Score']:.4f}

  Output Files:
     - correlation_heatmap.png
     - eda_distributions.png
     - roc_curves.png
     - confusion_matrices.png
     - feature_importance.png
     - metrics_comparison.png
""")
print("=" * 70)
print("  [DONE] Credit Scoring Model - Complete!")
print("=" * 70)
