"""Load a country model and explain it: top 3 reasons."""
import joblib
from pathlib import Path

def load_model(country: str):
    path = Path(f"models/{country}_v1.pkl")
    return joblib.load(path)

def predict_with_reasons(model, feature_names, row_dict):
    """row_dict: {feature: value}. Returns (prob, score, top3)."""
    import pandas as pd
    from src.score import prob_to_score, score_band
    X = pd.DataFrame([row_dict])[feature_names]
    prob = float(model.predict_proba(X)[0][1])
    score = prob_to_score(prob)
    # Explainability: logistic regression coefficients * value
    reasons = []
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        contribs = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)
        for feat, coef in contribs[:3]:
            direction = "helps" if coef > 0 else "lowers"
            reasons.append(f"{feat.replace('_',' ')} {direction} your score")
    return {"probability": round(prob, 3), "score": score, "band": score_band(score), "top_3_reasons": reasons}
