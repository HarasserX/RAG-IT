
import json
from pathlib import Path

from src.generation.llm import OpenAIClient
from src.evaluation.llm_judge import LLMJudge
from src.evaluation.judge_evaluator import JudgeEvaluator


def main():

    # 1. Load generation results with context
    input_path = Path(
        "data/evaluation/generation_results_with_context.json"
    )

    with input_path.open("r", encoding="utf-8") as file:
        generation_results = json.load(file)

    # 2. Initialize OpenAI client
    llm_client = OpenAIClient()

    # 3. Initialize LLM Judge
    llm_judge = LLMJudge(
        llm_client=llm_client
    )

    # 4. Initialize Judge Evaluator
    evaluator = JudgeEvaluator(
        llm_judge=llm_judge
    )

    # 5. Run evaluation
    results = evaluator.evaluate(
        generation_results=generation_results
    )

    # 6. Save results
    output_path = Path(
        "data/evaluation/judge_results.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("LLM JUDGE EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Total Questions: {results['total_questions']}")
    print(f"Output: {output_path}")

    # 7. Display evaluation scores
    for item in results["details"]:

        judge = item["judge_evaluation"]

        print("\n" + "-" * 60)
        print(f"Question ID: {item['id']}")
        print(f"Question: {item['question']}")

        for metric in [
            "faithfulness",
            "answer_relevance",
            "answer_correctness",
            "abstention"
        ]:

            score = judge[metric]["score"]
            reason = judge[metric]["reason"]

            print(f"\n{metric}: {score:.2f}")
            print(f"Reason: {reason}")

        print("\nUnsupported Claims:")
        for claim in judge["unsupported_claims"]:
            print(f"  - {claim}")

        print("\nMissing Facts:")
        for fact in judge["missing_facts"]:
            print(f"  - {fact}")


if __name__ == "__main__":
    main()
