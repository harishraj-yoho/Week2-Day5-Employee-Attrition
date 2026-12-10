import json
import joblib
import pandas as pd



model = joblib.load("best_attrition_model.joblib")

with open("model_settings.json", "r") as file:
    settings = json.load(file)


new_data = pd.read_csv("new_employees.csv")
new_data.columns = new_data.columns.str.strip()
if "EmployeeNumber" in new_data.columns:
    new_data = new_data.drop(columns=["EmployeeNumber"])


feature_columns = settings["feature_columns"]
new_data = new_data.reindex(
    columns=feature_columns
)


probabilities = model.predict_proba(new_data)[:, 1]
threshold = settings["threshold"]
predictions = (
    probabilities >= threshold
).astype(int)


results = pd.DataFrame()
results["Employee_ID"] = range(1, len(new_data) + 1)

results["Attrition_Prediction"] = [
    "Yes" if value == 1 else "No"
    for value in predictions
]
results["Attrition_Probability"] = probabilities.round(4)

results.to_csv(
    "predictions.csv",
    index=False
)
print("\nNew employee predictions completed!")
print(results.head())