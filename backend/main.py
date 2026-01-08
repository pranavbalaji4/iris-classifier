from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# --- Startup: load data and train model once ---
iris = load_iris()
X = iris.data  # shape (n_samples, 4)
y = iris.target
feature_names = iris.feature_names  # e.g. "sepal length (cm)"
target_names = iris.target_names  # ['setosa', 'versicolor', 'virginica']

# Train model once at import/startup (not per request)
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Baseline used for linear approximation of contributions (feature means)
baseline = X.mean(axis=0)

app = FastAPI(title="Iris interpretability demo")

# Allow requests from local frontends during development.
# For local testing it's convenient to allow localhost origins; in
# production replace this with a strict allowlist.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev-only: permit all origins on local machine
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model matches the spec
class PredictRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


def probs_to_dict(probs: np.ndarray):
    return {str(target_names[idx]): float(probs[idx]) for idx in range(len(target_names))}


@app.post("/predict")
def predict(req: PredictRequest):
    """
    Accepts 4 floats and returns predicted class, probabilities, and per-feature contributions.

    Interpretability: we return a linear approximation of each feature's influence on
    the chosen class's logit: contribution_i = coef[class,i] * (x_i - baseline_i).
    This is fast, deterministic, and easy to inspect. If you want exact SHAP values
    we can add a SHAP explainer at startup instead (requires `shap` dependency).
    """
    # Build feature vector in the same order as iris.data
    x = np.array([
        req.sepal_length,
        req.sepal_width,
        req.petal_length,
        req.petal_width,
    ], dtype=float).reshape(1, -1)

    proba = model.predict_proba(x)[0]  # shape (3,)
    pred_idx = int(np.argmax(proba))
    predicted_class = str(target_names[pred_idx])

    # Linear approximation of contributions (in logit space for the predicted class)
    coefs = model.coef_[pred_idx]  # shape (4,)
    contributions = (coefs * (x.flatten() - baseline)).tolist()

    feature_contributions = {feature_names[i]: float(contributions[i]) for i in range(len(feature_names))}

    return {
        "predicted_class": predicted_class,
        "probabilities": probs_to_dict(proba),
        "feature_contributions": feature_contributions,
    }
