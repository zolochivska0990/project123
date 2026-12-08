import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit_applications.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
TARGET = "default"

def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(int)
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    candidates = {
        "DecisionTree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=12,
                                                class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=250, max_depth=8,
                                                min_samples_leaf=5, class_weight="balanced",
                                                random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=180, learning_rate=0.07,
                                                                max_leaf_nodes=15, l2_regularization=1.0,
                                                                random_state=42)
    }
    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pred
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist()
        }
        fitted[name] = pipe

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best = fitted[best_name]
    joblib.dump(best, MODELS / "credit_scoring_pipeline.joblib")
    payload = {
        "dataset": {"rows": int(len(df)), "features": int(X.shape[1]),
                    "target": TARGET, "target_rate": float(y.mean()),
                    "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
                    "synthetic": True},
        "models": results, "selected_model": best_name,
        "threshold": 0.5, "random_state": 42
    }
    (MODELS / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Confusion matrix for selected model
    pred = best.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow(cm)
    ax.set_title(f"Confusion matrix — {best_name}")
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_xticks([0,1], ["No default", "Default"])
    ax.set_yticks([0,1], ["No default", "Default"])
    for (i,j), v in np.ndenumerate(cm): ax.text(j, i, str(v), ha="center", va="center")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    # Permutation importance is calculated on the untouched test split for explanation only.
    perm = permutation_importance(best, X_test, y_test, n_repeats=8,
                                  random_state=42, scoring="roc_auc")
    imp = pd.DataFrame({"feature": X.columns, "importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(REPORTS / "permutation_importance.csv", index=False)
    print(json.dumps(payload, indent=2))
    print("\nClassification report:\n", classification_report(y_test, pred, zero_division=0))

if __name__ == "__main__":
    main()
