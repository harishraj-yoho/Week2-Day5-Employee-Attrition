import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)



data = pd.read_csv("employee_attrition.csv")

data.columns = data.columns.str.strip()
data = data.dropna(subset=["Attrition"]).copy()

if "EmployeeNumber" in data.columns:
    data = data.drop(columns=["EmployeeNumber"])


y = data["Attrition"].astype(str).str.strip().str.lower()
y = y.map({
    "yes": 1,
    "no": 0
})


if y.isna().any():
    raise ValueError("Attrition must contain only Yes and No.")

X = data.drop(columns=["Attrition"])

constant_cols = [
    col for col in X.columns if X[col].nunique(dropna=False) <= 1
]

X = X.drop(columns=constant_cols)


model = joblib.load("best_attrition_model.joblib")
with open("model_settings.json", "r") as file:
    settings = json.load(file)

threshold = settings["threshold"]
print("Selected model:", settings["best_model_name"])
print("Selected threshold:", round(threshold, 4))


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


probabilities = model.predict_proba(X_test)[:, 1]
predictions = (
    probabilities >= threshold
).astype(int)


roc_auc = roc_auc_score(
    y_test,
    probabilities
)

f1 = f1_score(
    y_test,
    predictions
)
print("\nFinal Test Results")
print("ROC-AUC:", round(roc_auc, 4))
print("F1 Score:", round(f1, 4))


cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)
print("\nConfusion Matrix")
print(cm)


display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Attrition", "Attrition"]
)
display.plot(cmap="Blues")
plt.title("Final Test Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "outputs/final_confusion_matrix.png",
    dpi=300
)
plt.show()


print("\nClassification Report")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["No Attrition", "Attrition"],
        zero_division=0
    )
)

results = pd.DataFrame({
    "Metric": ["ROC-AUC", "F1 Score"],
    "Score": [roc_auc, f1]
})

results.to_csv(
    "outputs/final_evaluation.csv",
    index=False
)