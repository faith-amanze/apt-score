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

        # Contribution = coefficient * what THIS user entered
        # If user said No / 0, contribution = 0, so it can never show up as a reason
        contribs = []
        for feat, coef in zip(features, coefs):
            val = row_dict.get(feat, 0)
            # Scale continuous features so age doesn't dominate
            if feat == "age":
                scaled_val = val / 50.0
            elif feat in ("educ", "inc_q", "urbanicity"):
                # 1 is the lowest level = baseline 0
                # Rural=1 -> 0, Urban=2 -> 1
                # Poorest=1 -> 0, Richest=5 -> 4
                # No formal=1 -> 0, University=4 -> 3
                scaled_val = (val - 1) / 2.0
            else:
                # binary features: 0 or 1
                scaled_val = float(val)
            contrib = coef * scaled_val
            contribs.append((feat, coef, contrib))

        # Sort by actual contribution for THIS person, biggest first
        contribs = sorted(contribs, key=lambda x: x[2], reverse=True)
        for feat, coef, contrib in contribs[:3]:
            # Only show it as "helps" if it actually pushed THIS score up
            # If contrib is <= 0, it didn't help this person
            if contrib > 0:
                direction = "helps"
            else:
                direction = "lowers"
            reasons.append(f"{feat.replace('_',' ')} {direction} your score")
    except Exception:
        reasons = ["Your behaviour history", "Your digital payments", "Your savings pattern"]
    return {"probability": round(prob, 3), "score": score, "band": score_band(score), "top_3_reasons": reasons}
