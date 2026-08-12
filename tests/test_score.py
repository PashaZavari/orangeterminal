from orange_score.score import label_for_score


def test_score_labels():
    assert label_for_score(5) == "Critical"
    assert label_for_score(30) == "Weak"
    assert label_for_score(50) == "Mixed"
    assert label_for_score(70) == "Healthy"
    assert label_for_score(90) == "Strong"
