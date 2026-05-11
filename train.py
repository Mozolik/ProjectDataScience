import json
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

DATA_PATH = os.getenv("DATA_PATH", "data/internet_service_churn.csv")
MODEL_PATH = os.getenv("MODEL_PATH", "models/churn_model.pkl")
METRICS_PATH = os.getenv("METRICS_PATH", "outputs/metrics.json")
TARGET = "churn"
DROP_COLUMNS = ["id"]


def make_eda(df):
    os.makedirs("outputs", exist_ok=True)
    plt.figure(figsize=(6, 4))
    df[TARGET].value_counts().sort_index().plot(kind="bar")
    plt.xlabel("churn")
    plt.ylabel("count")
    plt.title("Churn distribution")
    plt.tight_layout()
    plt.savefig("outputs/churn_distribution.png")
    plt.close()

    plt.figure(figsize=(10, 7))
    corr = df.drop(columns=["id"], errors="ignore").corr(numeric_only=True)
    plt.imshow(corr, aspect="auto")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.colorbar()
    plt.title("Feature correlation heatmap")
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    make_eda(df)

    X = df.drop(columns=[TARGET] + DROP_COLUMNS, errors="ignore")
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=300, class_weight="balanced", random_state=42, solver="liblinear"))
        ]),
        "DecisionTree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=42))
        ]),
    }
    results = []
    best_name, best_model, best_f1 = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)
        if metrics["f1"] > best_f1:
            best_name, best_model, best_f1 = name, model, metrics["f1"]

    grid = GridSearchCV(
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(class_weight="balanced", random_state=42))
        ]),
        param_grid={"model__max_depth": [4, 6, 8, 10], "model__min_samples_leaf": [20, 50, 100]},
        scoring="f1",
        cv=3,
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    tuned_metrics = evaluate_model("TunedDecisionTree", grid.best_estimator_, X_test, y_test)
    tuned_metrics["best_params"] = grid.best_params_
    results.append(tuned_metrics)
    if tuned_metrics["f1"] > best_f1:
        best_name, best_model = "TunedDecisionTree", grid.best_estimator_

    joblib.dump({"model": best_model, "features": X.columns.tolist(), "target": TARGET}, MODEL_PATH)
    summary = {
        "dataset_shape": list(df.shape),
        "missing_values": df.isna().sum().to_dict(),
        "target_rate_churn_1": float(df[TARGET].mean()),
        "best_model": best_name,
        "results": results,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
