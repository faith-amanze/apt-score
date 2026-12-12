"""Convert model probability -> 300-850 AptScore + band."""
def prob_to_score(prob: float) -> int:
    prob = max(0.0, min(1.0, float(prob)))
    return int(round(300 + prob * 550))

def score_band(score: int) -> str:
    if score >= 700:
        return "Low risk — eligible for up to ₦80,000"
    if score >= 600:
        return "Medium risk — eligible for up to ₦40,000"
    if score >= 500:
        return "Higher risk — eligible for up to ₦20,000 with guarantor"
    return "Build history first — small starter loan / savings plan"
