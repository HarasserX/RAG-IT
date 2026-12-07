
import json
from pathlib import Path

from src.evaluation.generation_metrics import (
    fact_coverage,
    source_accuracy,
    abstention_accuracy
)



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


def main():

    path = Path(
        "data/evaluation/generation_results_with_context.json"
    )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    details = data["details"]
    
    print("\nSOURCE STRUCTURE INSPECTION")

    print("\nUNANSWERABLE ANSWER INSPECTION")

    for item in details:

        if item["answerable"]:
            continue

        print("\n" + "=" * 70)
        print(f"Question ID: {item['id']}")
        print(f"Question: {item['question']}")
        print(f"Answer: {item['answer']}")
        print(f"Context: {repr(item['context'])}")

    for item in details[:2]:

        print(f"\nQuestion ID: {item['id']}")

        print("Retrieved sources:")
        print(json.dumps(
            item["sources"],
            indent=4,
            ensure_ascii=False
        ))

        print("Expected sources:")
        print(json.dumps(
            item["expected_sources"],
            indent=4,
            ensure_ascii=False
        ))

    print("=" * 70)
    print("GENERATION METRICS INSPECTION")
    print("=" * 70)

    print(f"Total questions: {len(details)}")

    answerable_items = [
        item for item in details
        if item["answerable"] is True
    ]

    unanswerable_items = [
        item for item in details
        if item["answerable"] is False
    ]

    print(f"Answerable: {len(answerable_items)}")
    print(f"Unanswerable: {len(unanswerable_items)}")

    fact_scores = []
    source_scores = []
    abstention_scores = []

    for item in details:

        answered_facts = extract_answered_facts(
            item["answer"],
            item["expected_facts"]
        )

        retrieved_sources = item["sources"]

        expected_sources = item["expected_sources"]

        abstained = is_abstained(item["answer"])

        fact_score = (
            fact_coverage(
                answered_facts,
                item["expected_facts"]
            )
            if item["answerable"]
            else None
        )

        source_score = (
            source_accuracy(
                retrieved_sources,
                expected_sources
            )
            if expected_sources
            else None
        )

        abstention_score = abstention_accuracy(
            item["answerable"],
            abstained
        )

        if fact_score is not None:
            fact_scores.append(fact_score)

        if source_score is not None:
            source_scores.append(source_score)

        abstention_scores.append(abstention_score)

        print(
            f"\n{item['id']} | "
            f"Fact: {fact_score if fact_score is not None else 'N/A'} | "
            f"Source: {source_score if source_score is not None else 'N/A'} | "
            f"Abstention: {abstention_score}"
        )

    def average(scores):

        if not scores:
            return None

        return round(
            sum(scores) / len(scores),
            4
        )

    print("\n" + "=" * 70)
    print("GENERATION METRICS SUMMARY")
    print("=" * 70)

    print(f"Fact Coverage: {average(fact_scores)}")
    print(f"Source Accuracy: {average(source_scores)}")
    print(f"Abstention Accuracy: {average(abstention_scores)}")


if __name__ == "__main__":
    main()
