"""Model loading + inference wrapper.

Swap this out for a real trained model (joblib.load a .pkl, or load a torch/
onnx model) — the API layer above doesn't need to change, only this file.

Ships with a tiny sklearn model trained on the Iris dataset so the API is
runnable out of the box for demos and portfolio screenshots.
"""
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = Path(__file__).parent / "artifacts" / "model.joblib"
MODEL_VERSION = "iris-demo-v1"


def train_and_save_demo_model() -> None:
    X, y = load_iris(return_X_y=True)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)


class ModelService:
    def __init__(self) -> None:
        if not MODEL_PATH.exists():
            train_and_save_demo_model()
        self.model = joblib.load(MODEL_PATH)

    def predict(self, features: list[float]) -> tuple[int, float]:
        pred = self.model.predict([features])[0]
        proba = self.model.predict_proba([features])[0]
        return int(pred), float(max(proba))


model_service = ModelService()
