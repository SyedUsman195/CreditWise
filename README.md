# CreditWise — Loan Approval Classification

Educational ML portfolio demo using the final trained models from `credit_wise.ipynb`.

## Setup

1. Extract this ZIP into the same folder as `credit_wise.ipynb`. The notebook and `creditwise-streamlit` folder must be siblings.
2. In JupyterLab, run the notebook through the **final** Feature Engineering and Logistic Regression, KNN, and Naive Bayes training cells. Ignore/delete the old export command.
3. Replace the old export command with:

   ```python
   %run -i creditwise-streamlit/export_model.py
   ```

   This exports `creditwise_model.joblib` and version-matched `requirements.txt` into the app folder. The model file is not in the ZIP because a saved notebook does not include the trained objects.
4. Open a terminal in the app folder and run:

   ```cmd
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

## Models

The saved notebook's final evaluation reports:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 87.5% | 79.03% | 80.33% | 79.67% |
| Gaussian Naive Bayes | 86.5% | 78.33% | 77.05% | 77.69% |
| KNN (K=5) | 75.5% | 62.00% | 50.82% | 55.86% |

The default is Logistic Regression, which led all four metrics in the notebook. Naive Bayes is also available. KNN appears in the aggregate comparison only; a fitted KNN would include training records. The app uses your fitted scaler, one-hot encoder, and final engineered feature order. The education labels are Graduate=0, Not Graduate=1, as produced by the original LabelEncoder. Credit score and DTI are squared before inference.

## Public deployment

Create a GitHub repository and upload the files inside `creditwise-streamlit` (including the locally generated `creditwise_model.joblib`, not the raw CSV). Set the Streamlit Community Cloud entrypoint to `app.py` and choose the Python version from the export output if supported. Use only a trusted model file.

Do not publish private applicant data or a notebook with sensitive outputs. Confirm dataset/model sharing rights. The app does not intentionally retain entered values outside its Streamlit session; avoid entering real personal or financial information.

## Important evaluation limitations

The original notebook fitted imputation and one-hot encoding on the whole dataset before splitting, including most-frequent imputation of missing target labels. Results may be optimistic or biased. For a rigorous project, remove records with missing labels, split first, and fit preprocessing in a pipeline using training data only; use cross-validation on training data to select models and reserve a final test set. The demo preserves the original model instead of changing it. Accuracy does not establish real-world validity, probability calibration, or fairness. This is not an actual credit-underwriting tool and must not be used for lending decisions.
