from src.evaluate import evaluate


def test_perfect_ranking_scores_one():
    y_true = [0] * 98 + [1, 1]
    scores = [0.1] * 98 + [0.9, 0.8]

    metrics = evaluate(y_true, scores)

    assert metrics["pr_auc"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["frauds_in_top_1pct"] == 1