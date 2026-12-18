from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from model_utils import encode_inputs, class_name

st.set_page_config(page_title="CreditWise | ML Lab", page_icon="◈", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).resolve().parent / "creditwise_model.joblib")

st.title("CreditWise")
st.caption("Loan approval classification · Machine learning portfolio demo")

try:
    bundle = load_bundle()
    if bundle.get("schema_version") != 2:
        raise ValueError("Outdated model bundle")
except FileNotFoundError:
    st.error("Model file not found. Run the CreditWise notebook export cell first.")
    st.stop()
except Exception as exc:
    st.error(f"Cannot load the model ({type(exc).__name__}). Check the export and dependency versions.")
    st.stop()

st.info("Educational simulation only. Use hypothetical data, not real personal or financial details. Do not use this demo for actual lending decisions.")

with st.sidebar:
    st.header("Model")
    algorithm = st.radio("Classifier", list(bundle["models"]), index=0)
    st.caption("KNN is included in the comparison but not deployed because a fitted KNN stores training records.")
    st.divider()
    st.write(f"Training records: **{bundle['train_size']}**")
    st.write(f"Test records: **{bundle['test_size']}**")
    st.caption("Original notebook evaluation; not independently validated.")

metrics = bundle["metrics"][algorithm]
a, b, c, d = st.columns(4)
a.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
b.metric("Precision", f"{metrics['precision']:.1%}")
c.metric("Recall", f"{metrics['recall']:.1%}")
d.metric("F1 score", f"{metrics['f1']:.1%}")

def label(name):
    return {"DTI_Ratio": "Debt-to-income ratio (0–1)",
            "Credit_Score": "Credit score", "Loan_Term": "Loan term (dataset units)"}.get(name, name.replace("_", " "))

demo, comparison, methods = st.tabs(["Try a prediction", "Compare models", "Method & limitations"])

with demo:
    st.subheader("Hypothetical application")
    st.caption("Defaults and ranges reflect the training data. Monetary values use the original dataset's unspecified units.")
    values = {}
    with st.form("inputs"):
        left, right = st.columns(2)
        for i, (name, spec) in enumerate(bundle["numbers"].items()):
            with (left if i % 2 == 0 else right):
                cast = int if spec["integer"] else float
                if spec["min"] == spec["max"]:
                    st.caption(f"{label(name)}: {spec['default']:g} (fixed)")
                    values[name] = spec["default"]
                else:
                    values[name] = st.number_input(label(name), min_value=cast(spec["min"]),
                        max_value=cast(spec["max"]), value=cast(spec["default"]),
                        step=1 if spec["integer"] else 0.01, key="number_" + name)
        st.divider()
        st.caption("Demographic fields were retained to reproduce the original coursework model, not as a recommendation for real lending.")
        left, right = st.columns(2)
        for i, (name, spec) in enumerate(bundle["categories"].items()):
            with (left if i % 2 == 0 else right):
                values[name] = st.selectbox(label(name), spec["options"],
                                           index=spec["options"].index(spec["default"]),
                                           key="category_" + name)
        submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)
    if submitted:
        model = bundle["models"][algorithm]
        encoded = encode_inputs(values, bundle)
        predicted = int(model.predict(encoded)[0])
        proba = model.predict_proba(encoded)[0]
        st.subheader("Predicted historical label")
        (st.success if predicted == 1 else st.warning)(class_name(predicted))
        st.bar_chart(pd.Series(proba, index=[class_name(c) for c in model.classes_], name="Model estimate"))
        st.caption("These are model estimates, not verified real-world approval probabilities.")

with comparison:
    st.subheader("Held-out test comparison")
    table = pd.DataFrame({name: {k.capitalize(): val[k] for k in ("accuracy", "precision", "recall", "f1")}
                          for name, val in bundle["metrics"].items()}).T
    st.dataframe(table.style.format("{:.2%}"), use_container_width=True)
    st.bar_chart(table[["Accuracy", "F1"]])
    st.subheader(f"Confusion matrix — {algorithm}")
    classes = ["Not approved", "Approved"]
    st.dataframe(pd.DataFrame(metrics["confusion"], index=["Actual: " + c for c in classes],
                              columns=["Predicted: " + c for c in classes]), use_container_width=True)
    st.subheader("Classification report")
    report = pd.DataFrame(metrics["report"]).T.drop(index=["accuracy"], errors="ignore")
    st.dataframe(report.round(3), use_container_width=True)

with methods:
    st.subheader("Notebook workflow")
    st.markdown("1. Mean and mode imputation.\n2. Label encoding and one-hot encoding with a dropped reference category.\n3. Squared credit score and debt-to-income ratio.\n4. Standard scaling fitted on the training split.\n5. Logistic Regression, KNN and Gaussian Naive Bayes comparison.")
    st.subheader("Evaluation limitations")
    st.write("The original notebook imputes values and fits the categorical encoder before splitting the dataset, and it assigns the most-frequent label to missing targets. These choices can bias the reported test metrics. A cleaner evaluation would drop rows with missing targets, split first and fit all preprocessing inside a training-only pipeline. The exported estimators preserve the original notebook's behavior instead of silently retraining.")
    st.write("Model choice using the same test set can also make results optimistic. This data and model have not been validated for fairness, calibration, or actual lending. Age, gender and marital status are included in the coursework model.")
