import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)

from sklearn.model_selection import train_test_split

from config import (
    DATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET
)

from feature_engineering import feature_engineering

df = pd.read_csv(DATA_PATH)
df = feature_engineering(df)
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=RANDOM_STATE
)

pipeline = joblib.load(MODEL_PATH)
print(pipeline.named_steps)

y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:,1]

print(classification_report(
    y_test,
    y_pred
))

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print(
    "ROC AUC:",
    roc_auc_score(y_test, y_prob)
)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("Heart_Disease/reports/confusion_matrix.png")
plt.show()
plt.close()

RocCurveDisplay.from_predictions(
    y_test,
    y_prob
)

plt.title("ROC Curve")
plt.tight_layout()
plt.savefig("Heart_Disease/reports/roc_curve.png")
plt.show()
plt.close()

model = pipeline.named_steps["model"]
importance = model.feature_importances_

feature_names = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

importance_df = pd.DataFrame({

    "Feature": feature_names,
    "Importance": importance

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10,8))
sns.barplot(
    data=importance_df.head(20),
    x="Importance",
    y="Feature"
)

plt.title("Top 20 Feature Importances")
plt.tight_layout()
plt.savefig("Heart_Disease/reports/feature_importance.png")
plt.show()
plt.close()

importance_df.to_csv(
    "Heart_Disease/reports/feature_importance.csv",
    index=False
)