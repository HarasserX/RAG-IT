
from src.evaluation.llm_judge import LLMJudge


class JudgeEvaluator:

    REQUIRED_FIELDS = [
        "id",
        "question",
        "answerable",
        "expected_facts",
        "answer",
        "context"
    ]

    def __init__(self, llm_judge: LLMJudge):

        if not isinstance(llm_judge, LLMJudge):
            raise TypeError(
                "llm_judge must be an LLMJudge instance."
            )

        self.llm_judge = llm_judge

    def _validate_item(self, item: dict) -> None:

        if not isinstance(item, dict):
            raise TypeError("Each evaluation item must be a dictionary.")

        missing_fields = [
            field
            for field in self.REQUIRED_FIELDS
            if field not in item
        ]

        if missing_fields:
            raise ValueError(
                f"Missing required fields: {missing_fields}"
            )

        if not isinstance(item["id"], str) or not item["id"].strip():
            raise ValueError("Question ID must be a non-empty string.")

        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError("Question must be a non-empty string.")

        if not isinstance(item["answer"], str):
            raise TypeError("Answer must be a string.")

        if not isinstance(item["context"], str):
            raise TypeError("Context must be a string.")

        if not isinstance(item["answerable"], bool):
            raise TypeError("Answerable must be a boolean.")

        if not isinstance(item["expected_facts"], list):
            raise TypeError("Expected facts must be a list.")

        if not all(
            isinstance(fact, str)
            for fact in item["expected_facts"]
        ):
            raise TypeError(
                "Every expected fact must be a string."
            )

    def evaluate(self, generation_results: dict) -> dict:

        if not isinstance(generation_results, dict):
            raise TypeError(
                "Generation results must be a dictionary."
            )

        details = generation_results.get("details")

        if not isinstance(details, list):
            raise ValueError(
                "Generation results must contain a details list."
            )

        judge_details = []

        for index, item in enumerate(details, start=1):

            self._validate_item(item)

            print(
                f"Evaluating {index}/{len(details)}: {item['id']}"
            )

            judge_result = self.llm_judge.evaluate(
                question=item["question"],
                context=item["context"],
                answer=item["answer"],
                expected_facts=item["expected_facts"],
                answerable=item["answerable"]
            )

            judge_details.append({
                **item,
                "judge_evaluation": judge_result
            })

        return {
            "total_questions": len(judge_details),
            "top_k": generation_results.get("top_k"),
            "min_similarity": generation_results.get("min_similarity"),
            "details": judge_details
        }
