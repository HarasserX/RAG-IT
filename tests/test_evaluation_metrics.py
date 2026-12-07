
import pytest

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)


def test_precision_at_k():

    retrieved = ["A", "C", "B"]
    relevant = ["A", "B"]

    result = precision_at_k(retrieved, relevant, 3)

    assert result == pytest.approx(2 / 3)


def test_recall_at_k():

    retrieved = ["A", "C", "B"]
    relevant = ["A", "B"]

    result = recall_at_k(retrieved, relevant, 3)

    assert result == 1.0


def test_reciprocal_rank():

    retrieved = ["C", "B", "A"]
    relevant = ["A", "B"]

    result = reciprocal_rank(retrieved, relevant)

    assert result == 0.5


def test_reciprocal_rank_no_relevant_result():

    retrieved = ["C", "D", "E"]
    relevant = ["A", "B"]

    result = reciprocal_rank(retrieved, relevant)

    assert result == 0.0


def test_mean_reciprocal_rank():

    results = [1.0, 0.5, 0.0]

    result = mean_reciprocal_rank(results)

    assert result == pytest.approx(0.5)


def test_precision_invalid_k():

    with pytest.raises(ValueError):
        precision_at_k(["A"], ["A"], 0)


def test_recall_empty_relevant_ids():

    with pytest.raises(ValueError):
        recall_at_k(["A"], [], 3)


def test_mrr_empty_results():

    with pytest.raises(ValueError):
        mean_reciprocal_rank([])
