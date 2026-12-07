
import json
from pathlib import Path

from src.evaluation.generation_metrics import (
    fact_coverage,
    source_accuracy,
    abstention_accuracy
)


BASE_DIR = Path("data/evaluation")

SELECTED_THRESHOLD = 0.825


def load_json(filename):

    path = BASE_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(filename, data):

    path = BASE_DIR / filename

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def average(scores):

    if not scores:
        return None

    return round(sum(scores) / len(scores), 4)


def is_abstained(answer):

    if not isinstance(answer, str):
        return False

    answer = answer.lower().strip()

    indicators = [
        "i don't have enough information",
        "i don't have enough relevant information",
        "i cannot answer",
        "cannot be determined",
        "not enough information",
        "insufficient information"
    ]

    return any(
        phrase in answer
        for phrase in indicators
    )


def extract_answered_facts(answer, expected_facts):

    answer_lower = answer.lower()

    return [
        fact
        for fact in expected_facts
        if fact.lower() in answer_lower
    ]


def evaluate_generation(details):

    fact_scores = []
    source_scores = []
    abstention_scores = []

    answerable_count = 0
    unanswerable_count = 0

    for item in details:

        answerable = item["answerable"]

        if answerable:
            answerable_count += 1

            answered_facts = extract_answered_facts(
                item["answer"],
                item["expected_facts"]
            )

            fact_scores.append(
                fact_coverage(
                    answered_facts,
                    item["expected_facts"]
                )
            )

        else:
            unanswerable_count += 1

        if item["expected_sources"]:

            source_scores.append(
                source_accuracy(
                    item["sources"],
                    item["expected_sources"]
                )
            )

        abstention_scores.append(
            abstention_accuracy(
                answerable,
                is_abstained(item["answer"])
            )
        )

    return {
        "answerable_questions": answerable_count,
        "unanswerable_questions": unanswerable_count,
        "fact_coverage_exact_match": average(fact_scores),
        "source_precision": average(source_scores),
        "abstention_accuracy": average(abstention_scores)
    }


def find_selected_experiment(experiments):

    for experiment in experiments:

        threshold = experiment["min_similarity"]

        if threshold == SELECTED_THRESHOLD:
            return experiment

    raise ValueError(
        f"Threshold {SELECTED_THRESHOLD} not found"
    )


def main():

    print("=" * 70)
    print("BUILDING FINAL RAG EVALUATION REPORT")
    print("=" * 70)

    # 1. Load existing evaluation results

    retrieval_data = load_json(
        "retrieval_threshold_results.json"
    )

    generation_data = load_json(
        "generation_results_with_context.json"
    )

    judge_data = load_json(
        "judge_results.json"
    )

    aggregate_data = load_json(
        "aggregate_report.json"
    )

    # 2. Validate dataset sizes

    total_questions = generation_data["total_questions"]

    if retrieval_data["total_questions"] != total_questions:
        raise ValueError(
            "Retrieval and generation question counts do not match"
        )

    if judge_data["total_questions"] != total_questions:
        raise ValueError(
            "Generation and judge question counts do not match"
        )

    # 3. Retrieval performance

    selected_experiment = find_selected_experiment(
        retrieval_data["experiments"]
    )

    retrieval_performance = {
        "selected_threshold": SELECTED_THRESHOLD,
        "top_k": selected_experiment["top_k"],
        "precision_at_k": selected_experiment["precision_at_k"],
        "recall_at_k": selected_experiment["recall_at_k"],
        "mrr": selected_experiment["mrr"],
        "unanswerable_retrieval_rate": (
            selected_experiment["unanswerable_retrieval_rate"]
        )
    }

    # 4. Generation performance

    generation_performance = evaluate_generation(
        generation_data["details"]
    )

    # 5. LLM-as-a-Judge

    llm_judge = {
        "overall": aggregate_data["overall"],
        "answerable": aggregate_data["answerable"],
        "unanswerable": aggregate_data["unanswerable"]
    }

    # 6. Threshold comparison

    threshold_comparison = []

    for experiment in retrieval_data["experiments"]:

        threshold_comparison.append({
            "min_similarity": experiment["min_similarity"],
            "precision_at_k": experiment["precision_at_k"],
            "recall_at_k": experiment["recall_at_k"],
            "mrr": experiment["mrr"],
            "unanswerable_retrieval_rate": (
                experiment["unanswerable_retrieval_rate"]
            )
        })

    # 7. Dataset summary

    dataset_summary = {
        "total_questions": total_questions,
        "answerable_questions": (
            generation_performance["answerable_questions"]
        ),
        "unanswerable_questions": (
            generation_performance["unanswerable_questions"]
        ),
        "top_k": generation_data["top_k"],
        "min_similarity": generation_data["min_similarity"]
    }

    # 8. Evaluation limitations

    limitations = [
        (
            "The evaluation dataset contains only 15 questions, "
            "including 2 unanswerable questions."
        ),
        (
            "Fact Coverage uses exact string matching and may "
            "underestimate semantically correct answers."
        ),
        (
            "Source Precision measures unique document-level "
            "precision, not chunk-level relevance."
        ),
        (
            "Abstention Accuracy uses keyword-based detection "
            "and may not recognize every possible refusal wording."
        ),
        (
            "LLM-as-a-Judge scores are model-based evaluations, "
            "not human-verified ground truth."
        ),
        (
            "The similarity threshold was selected using a small "
            "unanswerable sample and should not be treated as "
            "a universally optimal threshold."
        )
    ]

    # 9. Build final report

    report = {
        "project": "IT Knowledge Intelligence RAG System",
        "dataset_summary": dataset_summary,
        "retrieval_performance": retrieval_performance,
        "threshold_comparison": threshold_comparison,
        "generation_performance": generation_performance,
        "llm_judge": llm_judge,
        "evaluation_limitations": limitations
    }

    # 10. Save report

    output_path = "final_report.json"

    save_json(output_path, report)

    # 11. Print summary

    print("\nDATASET SUMMARY")
    print(json.dumps(
        dataset_summary,
        indent=4,
        ensure_ascii=False
    ))

    print("\nRETRIEVAL PERFORMANCE")
    print(json.dumps(
        retrieval_performance,
        indent=4,
        ensure_ascii=False
    ))

    print("\nGENERATION PERFORMANCE")
    print(json.dumps(
        generation_performance,
        indent=4,
        ensure_ascii=False
    ))

    print("\nLLM-AS-A-JUDGE")
    print(json.dumps(
        llm_judge,
        indent=4,
        ensure_ascii=False
    ))

    print("\n" + "=" * 70)
    print(f"Final report saved: {BASE_DIR / output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
