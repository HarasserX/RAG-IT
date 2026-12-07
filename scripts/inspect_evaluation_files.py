
import json
from pathlib import Path


BASE_DIR = Path("data/evaluation")

FILES = [
    "retrieval_threshold_results.json",
    "generation_results.json",
    "generation_results_with_context.json",
    "judge_results.json",
    "aggregate_report.json"
]


def inspect_file(filename):

    path = BASE_DIR / filename

    print("\n" + "=" * 70)
    print(f"FILE: {filename}")
    print("=" * 70)

    if not path.exists():
        print("File not found.")
        return

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        print(f"Data type: {type(data).__name__}")
        return

    print("Top-level keys:", list(data.keys()))

    if "details" in data and data["details"]:
        first_item = data["details"][0]

        print("Number of details:", len(data["details"]))
        print("Detail keys:", list(first_item.keys()))

        if "judge_evaluation" in first_item:
            print(
                "Judge metric keys:",
                list(first_item["judge_evaluation"].keys())
            )

    if "experiments" in data:
        print("Number of experiments:", len(data["experiments"]))

        if data["experiments"]:
            print(
                "Experiment keys:",
                list(data["experiments"][0].keys())
            )

    if "overall" in data:
        print("Overall metrics:", data["overall"])

    if "answerable" in data:
        print("Answerable metrics:", data["answerable"])

    if "unanswerable" in data:
        print("Unanswerable metrics:", data["unanswerable"])


def main():

    for filename in FILES:
        inspect_file(filename)


if __name__ == "__main__":
    main()
