
import json
from pathlib import Path


def main():

    dataset_path = Path(
        "data/evaluation/retrieval_dataset.json"
    )

    with dataset_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    print(f"Total questions: {len(dataset)}")

    for item in dataset:

        assert "id" in item
        assert "question" in item
        assert "relevant_chunk_ids" in item
        assert "expected_answer" in item

        assert item["question"].strip()
        assert len(item["relevant_chunk_ids"]) > 0

        print(
            f"{item['id']}: "
            f"{item['question']}"
        )

    print("\nEvaluation dataset validation passed.")


if __name__ == "__main__":
    main()
