import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from pipeline import (
    build_pipeline,
    get_param_grid
)

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    roc_auc_score
)

from config import (
    DATA_PATH,
    MODEL_PATH,
    TARGET,
    RANDOM_STATE
)

from feature_engineering import feature_engineering

df = pd.read_csv(DATA_PATH)
df = feature_engineering(df)

df = pd.read_csv(DATA_PATH)
df = feature_engineering(df)

X = df.drop(TARGET, axis=1)
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=RANDOM_STATE
)

categorical_features = X_train.select_dtypes(
    include="object"
).columns.tolist()

numeric_features = X_train.select_dtypes(
    exclude=["object", "category"]
).columns.tolist()

print(categorical_features)
print(numeric_features)

pipeline = build_pipeline(
    categorical_features,
    numeric_features
)

search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=get_param_grid(),

    n_iter=20,

    cv=5,

    scoring="roc_auc",

    random_state=RANDOM_STATE,

    n_jobs=-1

)

search.fit(
    X_train,
    y_train
)

best_model = search.best_estimator_
print(search.best_params_)

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:,1]

print(classification_report(
    y_test,
    y_pred
))
print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred
    )
)
print(
    "ROC AUC:",
    roc_auc_score(
        y_test,
        y_prob
    )
)

joblib.dump(
    best_model,
    MODEL_PATH
)
print("Pipeline Saved!")