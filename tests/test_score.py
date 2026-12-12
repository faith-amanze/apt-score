from src.score import prob_to_score, score_band
def test_range():
    assert prob_to_score(0) == 300
    assert prob_to_score(1) == 850
    assert "₦80,000" in score_band(720)
