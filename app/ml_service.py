import joblib
from app.config import settings

_model = None


def get_model():
    global _model
    if _model is None:
        if not settings.MODEL_PATH.exists():
            raise FileNotFoundError(f"Không tìm thấy file model tại {settings.MODEL_PATH}")
        _model = joblib.load(settings.MODEL_PATH)
    return _model


def predict_priority(description: str) -> tuple[str, dict[str, float]]:
    model = get_model()
    pred = str(model.predict([description])[0])
    probs = {}
    if hasattr(model, "predict_proba"):
        classes = model.classes_
        scores = model.predict_proba([description])[0]
        probs = {str(cls): round(float(score), 4) for cls, score in zip(classes, scores)}
    return pred, probs
