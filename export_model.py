"""Run from credit_wise.ipynb AFTER all the final model training cells:
%run -i creditwise-streamlit/export_model.py
"""
from pathlib import Path
from importlib.metadata import version
import sys
import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

required = ("df", "ohe", "le", "scaler", "log_model", "nb_model", "knn_model",
            "X_train", "X_test", "y_train", "y_test", "X_train_scaled", "X_test_scaled")
missing = [n for n in required if n not in globals()]
if missing:
    raise RuntimeError("Run the final Feature Engineering and three model training cells in credit_wise.ipynb first. Missing: " + ", ".join(missing))

def export_creditwise(namespace, dest):
    df = namespace["df"]
    ohe = namespace["ohe"]
    le = namespace["le"]
    scaler = namespace["scaler"]
    X_train, X_test = namespace["X_train"], namespace["X_test"]
    y_train, y_test = namespace["y_train"], namespace["y_test"]
    models = {"Logistic Regression": namespace["log_model"],
              "Naive Bayes": namespace["nb_model"],
              "K-Nearest Neighbors": namespace["knn_model"]}
    check_is_fitted(ohe)
    check_is_fitted(scaler)
    features = list(X_train.columns)
    if not {"Credit_Score_sq", "DTI_Ratio_sq"}.issubset(features):
        raise ValueError("Run the notebook's final Feature Engineering section before exporting.")
    if {"Credit_Score", "DTI_Ratio", "Loan_Approved", "Applicant_ID"} & set(features):
        raise ValueError("Unexpected input feature columns. Check the final feature-engineering cell.")
    if list(scaler.feature_names_in_) != features or list(X_test.columns) != features:
        raise ValueError("Feature order does not match the fitted scaler.")
    if list(le.classes_) != ["No", "Yes"]:
        raise ValueError("Unexpected target label encoding; expected No=0 and Yes=1.")
    scaled_train = scaler.transform(X_train)
    scaled_test = scaler.transform(X_test)
    if not np.allclose(scaled_train, namespace["X_train_scaled"]) or not np.allclose(scaled_test, namespace["X_test_scaled"]):
        raise ValueError("The scaled arrays do not match the scaler. Run the final training cells again.")
    cat_cols = list(ohe.feature_names_in_)
    expected_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
    if cat_cols != expected_cols:
        raise ValueError("Unexpected categorical feature order. Check the notebook encoder.")
    categories = {}
    dummy_cols = set(ohe.get_feature_names_out(cat_cols))
    if not dummy_cols.issubset(features):
        raise ValueError("Encoded columns do not match the model features.")
    # Recover each category's common value from dummy columns, including the omitted reference category.
    for col, options, dropped in zip(cat_cols, ohe.categories_, ohe.drop_idx_):
        options = [str(x) for x in options]
        counts = {opt: float(X_train[f"{col}_{opt}"].sum())
                  for i, opt in enumerate(options) if i != int(dropped)}
        counts[options[int(dropped)]] = len(X_train) - sum(counts.values())
        categories[col] = {"options": options, "default": max(counts, key=counts.get)}
    categories["Education_Level"] = {
        "options": ["Graduate", "Not Graduate"],
        "default": "Graduate" if X_train["Education_Level"].mean() <= 0.5 else "Not Graduate"
    }
    numbers = {}
    raw_fields = []
    for name in features:
        if name in dummy_cols or name == "Education_Level":
            continue
        name = {"Credit_Score_sq": "Credit_Score", "DTI_Ratio_sq": "DTI_Ratio"}.get(name, name)
        if name not in raw_fields:
            raw_fields.append(name)
    whole = {"Age", "Dependents", "Existing_Loans", "Credit_Score", "Loan_Term"}
    for col in raw_fields:
        values = df.loc[X_train.index, col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Unexpected missing or infinite value in " + col)
        integer = col in whole
        low, high, median = float(np.min(values)), float(np.max(values)), float(np.median(values))
        if integer:
            low, high = int(np.ceil(low)), int(np.floor(high))
            median = min(max(int(round(median)), low), high)
        numbers[col] = {"min": low, "max": high, "default": median, "integer": integer}
    metrics = {}
    stored = {}
    for name, model in models.items():
        check_is_fitted(model)
        if model.n_features_in_ != len(features) or list(model.classes_) != [0, 1]:
            raise ValueError(f"{name} does not match the final trained feature schema.")
        pred = model.predict(scaled_test)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
            "report": classification_report(y_test, pred, labels=[0, 1],
                                            target_names=["Not approved", "Approved"],
                                            output_dict=True, zero_division=0)
        }
        # KNN retains training records, so only export its aggregate evaluation.
        if name != "K-Nearest Neighbors":
            stored[name] = Pipeline([("scaler", scaler), ("classifier", model)])
            if not np.array_equal(stored[name].predict(X_test), pred):
                raise ValueError(f"Prediction check failed for {name}.")
    bundle = {"schema_version": 2, "models": stored, "metrics": metrics,
              "encoder": ohe, "categorical_columns": cat_cols, "categories": categories,
              "numbers": numbers, "features": features,
              "train_size": len(y_train), "test_size": len(y_test)}
    joblib.dump(bundle, dest / "creditwise_model.joblib", compress=3)
    packages = ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl")
    deps = ["streamlit>=1.40,<2"] + [f"{p}=={version(p)}" for p in packages]
    (dest / "requirements.txt").write_text("\n".join(deps) + "\n", encoding="utf-8")
    print("SUCCESS: exported creditwise_model.joblib and requirements.txt")
    print("Folder:", dest)
    print("Python:", sys.version.split()[0])
    for name, m in metrics.items():
        print(f"{name}: accuracy {m['accuracy']:.2%}")
    print("No raw training records or fitted KNN model were included.")

export_creditwise(globals(), Path(__file__).resolve().parent)
