
import json
from pathlib import Path


def main():

    source_path = Path(
        "data/evaluation/retrieval_dataset.json"
    )

    output_path = Path(
        "data/evaluation/generation_dataset.json"
    )

    # 1. Load retrieval dataset
    with source_path.open("r", encoding="utf-8") as file:
        retrieval_dataset = json.load(file)

    generation_dataset = []

    # 2. Convert retrieval records to generation records
    for item in retrieval_dataset:

        generation_item = {
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "expected_facts": item["expected_answer"],
            "expected_sources": item["expected_sources"]
        }

        generation_dataset.append(generation_item)

    # 3. Save generation dataset
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            generation_dataset,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("=" * 55)
    print("GENERATION DATASET CREATED")
    print("=" * 55)
    print(f"Total questions: {len(generation_dataset)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
