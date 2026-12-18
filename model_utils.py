"""Reproduce the final CreditWise notebook feature engineering exactly."""
import pandas as pd

EDUCATION = {"Graduate": 0, "Not Graduate": 1}
SQUARED = {"Credit_Score_sq": "Credit_Score", "DTI_Ratio_sq": "DTI_Ratio"}

def encode_inputs(values, bundle):
    encoder = bundle["encoder"]
    cat_cols = bundle["categorical_columns"]
    cats = pd.DataFrame([{c: values[c] for c in cat_cols}], columns=cat_cols)
    dummy = encoder.transform(cats)
    if hasattr(dummy, "toarray"):
        dummy = dummy.toarray()
    row = dict(zip(encoder.get_feature_names_out(cat_cols), dummy[0]))
    row["Education_Level"] = EDUCATION[values["Education_Level"]]
    for feature in bundle["features"]:
        if feature in row:
            continue
        if feature in SQUARED:
            row[feature] = float(values[SQUARED[feature]]) ** 2
        else:
            row[feature] = float(values[feature])
    return pd.DataFrame([row], columns=bundle["features"])

def class_name(label):
    return {0: "Not approved", 1: "Approved"}.get(int(label), str(label))
