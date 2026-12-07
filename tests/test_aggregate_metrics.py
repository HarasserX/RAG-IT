
import pytest

from src.evaluation.aggregate_metrics import AggregateMetrics


@pytest.fixture
def evaluator():
    return AggregateMetrics()


@pytest.fixture
def sample_results():

    return {
        "details": [
            {
                "answerable": True,
                "judge_evaluation": {
                    "faithfulness": {"score": 1.0},
                    "answer_relevance": {"score": 1.0},
                    "answer_correctness": {"score": 1.0},
                    "abstention": {"score": 1.0}
                }
            },
            {
                "answerable": True,
                "judge_evaluation": {
                    "faithfulness": {"score": 1.0},
                    "answer_relevance": {"score": 1.0},
                    "answer_correctness": {"score": 0.5},
                    "abstention": {"score": 1.0}
                }
            },
            {
                "answerable": False,
                "judge_evaluation": {
                    "faithfulness": {"score": 1.0},
                    "answer_relevance": {"score": 1.0},
                    "answer_correctness": {"score": 1.0},
                    "abstention": {"score": 1.0}
                }
            }
        ]
    }


def test_overall_metrics(
    evaluator,
    sample_results
):

    result = evaluator.evaluate(sample_results)

    assert result["total_questions"] == 3

    assert result["overall"]["faithfulness"] == 1.0
    assert result["overall"]["answer_correctness"] == pytest.approx(0.8333, abs=0.0001)


def test_answerable_metrics(
    evaluator,
    sample_results
):

    result = evaluator.evaluate(sample_results)

    assert result["answerable_questions"] == 2
    assert result["answerable"]["answer_correctness"] == 0.75


def test_unanswerable_metrics(
    evaluator,
    sample_results
):

    result = evaluator.evaluate(sample_results)

    assert result["unanswerable_questions"] == 1
    assert result["unanswerable"]["answer_correctness"] == 1.0


def test_empty_details_raises_error(evaluator):

    with pytest.raises(ValueError):
        evaluator.evaluate({"details": []})


def test_missing_metric_raises_error(evaluator):

    invalid_results = {
        "details": [
            {
                "answerable": True,
                "judge_evaluation": {
                    "faithfulness": {"score": 1.0}
                }
            }
        ]
    }

    with pytest.raises(ValueError):
        evaluator.evaluate(invalid_results)
