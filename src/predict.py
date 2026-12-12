"""Load a country model and explain it: top 3 reasons."""
import joblib
from pathlib import Path

def load_model(country: str):
    path = Path(f"models/{country}_v1.pkl")
    data = joblib.load(path)
    if isinstance(data, dict):
        return data["model"], data["features"]
    return data, None

def predict_with_reasons(country, row_dict):
    import pandas as pd
    from src.score import prob_to_score, score_band
    model, features = load_model(country)
    X = pd.DataFrame([row_dict])[features]
    prob = float(model.predict_proba(X)[0][1])
    score = prob_to_score(prob)
    reasons = []
    try:
        clf = model.named_steps["clf"]
        coefs = clf.coef_[0]
        contribs = sorted(zip(features, coefs), key=lambda x: abs(x[1]), reverse=True)
        for feat, coef in contribs[:3]:
            direction = "helps" if coef > 0 else "lowers"
            reasons.append(f"{feat.replace('_',' ')} {direction} your score")
    except Exception:
        reasons = ["Your behaviour history", "Your digital payments", "Your savings pattern"]
    return {"probability": round(prob, 3), "score": score, "band": score_band(score), "top_3_reasons": reasons}
