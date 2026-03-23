# =============================================================================
# CREDIT RISK MODELLING — FINAL (XGBOOST + TESTING)
# =============================================================================

import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)


# =============================================================================
# 1. LOAD & CLEAN DATA
# =============================================================================

df = pd.read_csv("credit_risk_dataset.csv")

LEAKERS = [
    "loan_status_final", "repayment_flag", "last_payment_status",
    "random_score_1", "random_score_2", "duplicate_feature",
    "monthly_income"
]

df.drop(columns=LEAKERS, inplace=True)
df = df[df["person_age"] <= 80].copy()

df["employment_type"] = (
    df["employment_type"]
    .str.lower()
    .str.replace("-", "_")
    .str.replace(" ", "_")
    .replace({"self_emp": "self_employed"})
)

df["residence_type"] = df["residence_type"].str.lower()


# =============================================================================
# 2. FEATURES
# =============================================================================

TARGET = "target_flag"

ORDINAL_FEATURES = ["loan_grade"]
LOAN_GRADE_ORDER = [["A", "B", "C", "D", "E", "F", "G"]]

NOMINAL_FEATURES = [
    "home_ownership", "loan_intent",
    "employment_type", "residence_type"
]

NUMERIC_FEATURES = [
    "person_age", "annual_inc", "employment_length",
    "loan_amt", "interest_rate", "income_ratio", "credit_score"
]

ALL_FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES

X = df[ALL_FEATURES]
y = df[TARGET]


# =============================================================================
# 3. TRAIN / TEST SPLIT
# =============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# =============================================================================
# 4. PREPROCESSING
# =============================================================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

ordinal_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=LOAN_GRADE_ORDER,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )),
])

nominal_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, NUMERIC_FEATURES),
    ("ord", ordinal_transformer, ORDINAL_FEATURES),
    ("nom", nominal_transformer, NOMINAL_FEATURES),
])


# =============================================================================
# 5. CROSS VALIDATION
# =============================================================================

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Handle imbalance
pos_weight = int((y_train == 0).sum() / (y_train == 1).sum())


# =============================================================================
# 6. MODEL + GRID SEARCH (TRAINING PHASE)
# =============================================================================

pipe = Pipeline([
    ("pre", preprocessor),
    ("clf", XGBClassifier(
        eval_metric="logloss",
        scale_pos_weight=pos_weight,
        random_state=42,
        n_jobs=-1
    ))
])

param_grid = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [3, 5],
    "clf__learning_rate": [0.05, 0.1],
    "clf__subsample": [0.7, 1.0],
    "clf__colsample_bytree": [0.6, 1.0],
}

grid = GridSearchCV(
    pipe,
    param_grid,
    cv=CV,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

print("\nTraining XGBoost Model...\n")
grid.fit(X_train, y_train)

best_model = grid.best_estimator_


# =============================================================================
# 7. FINAL TESTING (UNSEEN DATA)
# =============================================================================

print("\n================ FINAL TEST PERFORMANCE ================\n")

y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

# Core metrics
roc = roc_auc_score(y_test, y_proba)
pr = average_precision_score(y_test, y_proba)

# Business metrics
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Best Parameters:")
print(grid.best_params_)

print("\nEvaluation on TEST DATA (Unseen):")
print(f"ROC-AUC  : {roc:.4f}")
print(f"PR-AUC   : {pr:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# =============================================================================
# 8. VISUAL TEST EVALUATION
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["No Default", "Default"]).plot(ax=axes[0])
axes[0].set_title("Confusion Matrix (Test Data)")

# ROC Curve
RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_title(f"ROC Curve (AUC = {roc:.3f})")

# PR Curve
PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=axes[2])
axes[2].set_title(f"PR Curve (AUC = {pr:.3f})")

plt.tight_layout()
plt.savefig("final_xgboost_test_results.png", dpi=150)
print("\nPlot saved → final_xgboost_test_results.png")


# =============================================================================
# DONE
# =============================================================================

print("\n✅ FINAL MODEL TRAINED + TESTED SUCCESSFULLY")