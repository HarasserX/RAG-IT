
import json
import pytest

from src.evaluation.llm_judge import LLMJudge


class FakeLLMClient:

    def __init__(self, response):
        self.response = response
        self.last_request = None

    def generate(
        self,
        system_prompt,
        user_prompt,
        max_output_tokens=500
    ):
        self.last_request = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_output_tokens": max_output_tokens
        }

        return self.response


def sample_judge_result():
    return {
        "faithfulness": {
            "score": 1.0,
            "reason": "Claims are supported."
        },
        "answer_relevance": {
            "score": 1.0,
            "reason": "Directly answers the question."
        },
        "answer_correctness": {
            "score": 1.0,
            "reason": "Matches expected facts."
        },
        "abstention": {
            "score": 1.0,
            "reason": "Appropriate response."
        },
        "unsupported_claims": [],
        "missing_facts": []
    }


def test_judge_returns_evaluation():

    fake_client = FakeLLMClient(
        json.dumps(sample_judge_result())
    )

    judge = LLMJudge(fake_client)

    result = judge.evaluate(
        question="What is a firewall?",
        context="A firewall filters network traffic.",
        answer="A firewall controls network traffic.",
        expected_facts=["A firewall filters network traffic."],
        answerable=True
    )

    assert result["faithfulness"]["score"] == 1.0
    assert result["answer_relevance"]["score"] == 1.0
    assert result["answer_correctness"]["score"] == 1.0


def test_judge_sends_input_to_llm():

    fake_client = FakeLLMClient(
        json.dumps(sample_judge_result())
    )

    judge = LLMJudge(fake_client)

    judge.evaluate(
        question="What is a firewall?",
        context="Firewall context",
        answer="Firewall answer",
        expected_facts=["Firewall fact"],
        answerable=True
    )

    request = fake_client.last_request

    payload = json.loads(request["user_prompt"])

    assert payload["question"] == "What is a firewall?"
    assert payload["context"] == "Firewall context"
    assert payload["generated_answer"] == "Firewall answer"
    assert payload["answerable"] is True


def test_judge_rejects_invalid_json():

    fake_client = FakeLLMClient("This is not JSON")

    judge = LLMJudge(fake_client)

    with pytest.raises(ValueError):
        judge.evaluate(
            question="What is a firewall?",
            context="Context",
            answer="Answer",
            expected_facts=[],
            answerable=True
        )


def test_judge_rejects_score_above_one():

    result = sample_judge_result()
    result["faithfulness"]["score"] = 1.5

    fake_client = FakeLLMClient(json.dumps(result))
    judge = LLMJudge(fake_client)

    with pytest.raises(ValueError):
        judge.evaluate(
            question="What is a firewall?",
            context="Context",
            answer="Answer",
            expected_facts=[],
            answerable=True
        )


def test_judge_rejects_boolean_score():

    result = sample_judge_result()
    result["faithfulness"]["score"] = True

    fake_client = FakeLLMClient(json.dumps(result))
    judge = LLMJudge(fake_client)

    with pytest.raises(ValueError):
        judge.evaluate(
            question="What is a firewall?",
            context="Context",
            answer="Answer",
            expected_facts=[],
            answerable=True
        )


def test_judge_rejects_missing_keys():

    result = sample_judge_result()
    del result["faithfulness"]

    fake_client = FakeLLMClient(json.dumps(result))
    judge = LLMJudge(fake_client)

    with pytest.raises(ValueError):
        judge.evaluate(
            question="What is a firewall?",
            context="Context",
            answer="Answer",
            expected_facts=[],
            answerable=True
        )


def test_judge_rejects_invalid_claims_type():

    result = sample_judge_result()
    result["unsupported_claims"] = "No claims"

    fake_client = FakeLLMClient(json.dumps(result))
    judge = LLMJudge(fake_client)

    with pytest.raises(ValueError):
        judge.evaluate(
            question="What is a firewall?",
            context="Context",
            answer="Answer",
            expected_facts=[],
            answerable=True
        )
