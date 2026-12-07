
import json
from pathlib import Path

from src.evaluation.aggregate_metrics import AggregateMetrics


def main():

    input_path = Path(
        "data/evaluation/judge_results.json"
    )

    with input_path.open("r", encoding="utf-8") as file:
        judge_results = json.load(file)

    evaluator = AggregateMetrics()

    report = evaluator.evaluate(judge_results)

    output_path = Path(
        "data/evaluation/aggregate_report.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 60)
    print("RAG EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total Questions: {report['total_questions']}")
    print(f"Answerable: {report['answerable_questions']}")
    print(f"Unanswerable: {report['unanswerable_questions']}")

    for group in ["overall", "answerable", "unanswerable"]:

        print(f"\n{group.upper()}")

        for metric, score in report[group].items():
            if score is not None:
                print(f"{metric}: {score:.4f}")

    print("\n" + "=" * 60)
    print(f"Report saved: {output_path}")


if __name__ == "__main__":
    main()
