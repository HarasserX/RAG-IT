
import pytest

from src.evaluation.evaluator import RetrievalEvaluator



class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve(
        self,
        query,
        top_k,
        min_similarity=None
    ):
        chunks = self.results.get(query, [])

        if min_similarity is not None:
            chunks = [
                chunk for chunk in chunks
                if chunk.get("similarity", 0) >= min_similarity
            ]

        return chunks[:top_k]



@pytest.fixture
def evaluator():
    results = {
        "Question 1": [
            {
                "chunk_id": "chunk_1",
                "similarity": 0.92
            },
            {
                "chunk_id": "chunk_2",
                "similarity": 0.85
            }
        ],

        "Question 2": [
            {
                "chunk_id": "chunk_3",
                "similarity": 0.90
            },
            {
                "chunk_id": "chunk_2",
                "similarity": 0.85
            }
        ],

        "Question 3": [
            {
                "chunk_id": "chunk_3",
                "similarity": 0.88
            }
        ],
    }

    retriever = FakeRetriever(results)

    return RetrievalEvaluator(retriever)


def test_evaluate_mixed_questions(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 1",
            "relevant_chunk_ids": ["chunk_1"],
            "answerable": True
        },
        {
            "id": "Q002",
            "question": "Question 2",
            "relevant_chunk_ids": ["chunk_2"],
            "answerable": True
        },
        {
            "id": "Q003",
            "question": "Question 3",
            "relevant_chunk_ids": [],
            "answerable": False
        },
        {
            "id": "Q004",
            "question": "Question 4",
            "relevant_chunk_ids": [],
            "answerable": False
        }
    ]

    result = evaluator.evaluate(dataset, top_k=2)

    assert result["total_questions"] == 4
    assert result["answerable_questions"] == 2
    assert result["unanswerable_questions"] == 2

    assert result["precision_at_k"] == pytest.approx(0.5)
    assert result["recall_at_k"] == pytest.approx(1.0)
    assert result["mrr"] == pytest.approx(0.75)

    assert result["unanswerable_retrieval_rate"] == pytest.approx(0.5)


def test_unanswerable_question_details(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 3",
            "relevant_chunk_ids": [],
            "answerable": False
        }
    ]

    result = evaluator.evaluate(dataset, top_k=3)

    detail = result["details"][0]

    assert detail["answerable"] is False
    assert detail["precision_at_k"] is None
    assert detail["recall_at_k"] is None
    assert detail["reciprocal_rank"] is None
    assert detail["retrieved_ids"] == ["chunk_3"]


def test_all_answerable_questions(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 1",
            "relevant_chunk_ids": ["chunk_1"],
            "answerable": True
        }
    ]

    result = evaluator.evaluate(dataset, top_k=2)

    assert result["answerable_questions"] == 1
    assert result["unanswerable_questions"] == 0
    assert result["unanswerable_retrieval_rate"] is None


def test_answerable_question_requires_relevant_ids(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 1",
            "relevant_chunk_ids": [],
            "answerable": True
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(dataset)


def test_unanswerable_question_must_not_have_relevant_ids(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 1",
            "relevant_chunk_ids": ["chunk_1"],
            "answerable": False
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(dataset)


def test_evaluate_empty_dataset(evaluator):

    with pytest.raises(ValueError):
        evaluator.evaluate([])


def test_evaluate_invalid_top_k(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 1",
            "relevant_chunk_ids": ["chunk_1"],
            "answerable": True
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(dataset, top_k=0)


def test_evaluate_boolean_top_k(evaluator):

    dataset = [
        {
            "id": "Q001",
            "question": "Question 1",
            "relevant_chunk_ids": ["chunk_1"],
            "answerable": True
        }
    ]

    with pytest.raises(ValueError):
        evaluator.evaluate(dataset, top_k=True)
