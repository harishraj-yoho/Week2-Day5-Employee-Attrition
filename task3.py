import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import randint, uniform
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    roc_curve,
    precision_recall_curve
)
from sklearn.inspection import permutation_importance


data = pd.read_csv("employee_attrition.csv")
data.columns = data.columns.str.strip()
print("Dataset loaded successfully")
print("Dataset shape:", data.shape)

data = data.dropna(subset=["Attrition"]).copy()
if "EmployeeNumber" in data.columns:
    data = data.drop(columns=["EmployeeNumber"])

y = data["Attrition"].astype(str).str.strip().str.lower()
y = y.map({
    "yes": 1,
    "no": 0
})
if y.isna().any():
    raise ValueError("Attrition must contain only Yes and No values.")


X = data.drop(columns=["Attrition"])

constant_cols = [
    col for col in X.columns if X[col].nunique(dropna=False) <= 1
]

X = X.drop(columns=constant_cols)
print("Features:", X.shape[1])
print("Attrition distribution:")
print(y.value_counts())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)
print("\nTraining rows:", len(X_fit))
print("Validation rows:", len(X_val))
print("Final test rows:", len(X_test))


numeric_cols = X_fit.select_dtypes(
    include=["int64", "float64", "number"]
).columns.tolist()


categorical_cols = X_fit.select_dtypes(
    exclude=["int64", "float64", "number"]
).columns.tolist()


numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])


positive_count = int((y_fit == 1).sum())
negative_count = int((y_fit == 0).sum())

scale_weight = negative_count / positive_count

print("\nScale positive weight:", round(scale_weight, 2))


logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])
random_forest = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    ))
])
xgb_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])


models = {
    "Logistic Regression": logistic_model,
    "Random Forest": random_forest,
    "XGBoost": xgb_model
}


initial_scores = {}
for name, model in models.items():
    model.fit(X_fit, y_fit)
    probabilities = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, probabilities)
    initial_scores[name] = auc
    print(name, "ROC-AUC:", round(auc, 4))


best_two = sorted(
    initial_scores,
    key=initial_scores.get,
    reverse=True
)[:2]
print("\nModels selected for tuning:")
print(best_two)


random_parameters = {
    "classifier__n_estimators": randint(100, 350),
    "classifier__max_depth": randint(3, 12),
    "classifier__min_samples_split": randint(2, 12),
    "classifier__min_samples_leaf": randint(1, 6)
}

xgb_parameters = {
    "classifier__n_estimators": randint(100, 350),
    "classifier__max_depth": randint(2, 7),
    "classifier__learning_rate": uniform(0.02, 0.18),
    "classifier__subsample": uniform(0.7, 0.3),
    "classifier__colsample_bytree": uniform(0.7, 0.3),
    "classifier__scale_pos_weight": uniform(
        max(1.0, scale_weight * 0.5),
        max(0.1, scale_weight)
    )
}

parameter_options = {
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100]
    },
    "Random Forest": random_parameters,
    "XGBoost": xgb_parameters
}


final_models = {}
for name in models:
    if name in best_two:
        print("\nTuning:", name)
        search = RandomizedSearchCV(
            estimator=models[name],
            param_distributions=parameter_options[name],
            n_iter=8,
            scoring="roc_auc",
            cv=3,
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        search.fit(X_fit, y_fit)
        final_models[name] = search.best_estimator_
        print("Best ROC-AUC CV score:",
              round(search.best_score_, 4))
        print("Best parameters:")
        print(search.best_params_)
    else:
        final_models[name] = models[name]


comparison = []
validation_probabilities = {}
for name, model in final_models.items():
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    auc = roc_auc_score(y_val, probabilities)
    f1 = f1_score(y_val, predictions)
    validation_probabilities[name] = probabilities
    comparison.append({
        "Model": name,
        "ROC_AUC": round(auc, 4),
        "F1_Score": round(f1, 4)
    })


comparison_df = pd.DataFrame(comparison)

comparison_df = comparison_df.sort_values(
    by="ROC_AUC",
    ascending=False
)
print("\nFinal Model Comparison")
print(comparison_df.to_string(index=False))

os.makedirs("outputs", exist_ok=True)


comparison_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


plt.figure(figsize=(8, 6))
for name, probabilities in validation_probabilities.items():
    fpr, tpr, thresholds = roc_curve(
        y_val,
        probabilities
    )
    auc = roc_auc_score(y_val, probabilities)
    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - Employee Attrition")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/roc_curve.png",
    dpi=300
)

plt.show()


best_name = comparison_df.iloc[0]["Model"]
best_model = final_models[best_name]
best_probabilities = validation_probabilities[best_name]
print("\nBest model:", best_name)


precision, recall, thresholds = precision_recall_curve(
    y_val,
    best_probabilities
)
target_recall = 0.75
valid_positions = np.where(
    recall[:-1] >= target_recall
)[0]

if len(valid_positions) > 0:
    selected_position = valid_positions[
        np.argmax(thresholds[valid_positions])
    ]
    best_threshold = float(thresholds[selected_position])
else:
    best_threshold = float(
        thresholds[np.argmin(np.abs(recall[:-1] - target_recall))]
    )
print("\nSelected threshold:", round(best_threshold, 4))


val_predictions = (
    best_probabilities >= best_threshold
).astype(int)

actual_recall = np.sum(
    (val_predictions == 1) & (y_val.to_numpy() == 1)
) / max(1, np.sum(y_val == 1))
print("Validation recall:", round(actual_recall, 4))
print("Validation F1:",
      round(f1_score(y_val, val_predictions), 4))


importance_result = permutation_importance(
    best_model,
    X_val,
    y_val,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)
importance_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": importance_result.importances_mean
})
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)


top_features = importance_df.head(15)
print("\nTop 5 Important Features")
print(top_features.head(5).to_string(index=False))

plt.figure(figsize=(9, 6))
plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)
plt.xlabel("Permutation Importance")
plt.ylabel("Features")
plt.title("Top Feature Importance - Attrition")
plt.tight_layout()
plt.savefig(
    "outputs/feature_importance.png",
    dpi=300
)
plt.show()


importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)


joblib.dump(
    best_model,
    "best_attrition_model.joblib"
)

settings = {
    "best_model_name": best_name,
    "threshold": best_threshold,
    "target_column": "Attrition",
    "positive_class": "Yes",
    "negative_class": "No",
    "feature_columns": X.columns.tolist(),
    "test_size": 0.20,
    "random_state": 42,
    "target_recall": target_recall
}
with open("model_settings.json", "w") as file:
    json.dump(settings, file, indent=4)