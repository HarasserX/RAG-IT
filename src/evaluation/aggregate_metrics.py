
from statistics import mean


class AggregateMetrics:

    METRIC_KEYS = [
        "faithfulness",
        "answer_relevance",
        "answer_correctness",
        "abstention"
    ]

    def evaluate(self, judge_results: dict) -> dict:

        if not isinstance(judge_results, dict):
            raise TypeError("Judge results must be a dictionary.")

        details = judge_results.get("details")

        if not isinstance(details, list) or not details:
            raise ValueError("Judge results must contain non-empty details.")

        for item in details:
            if "judge_evaluation" not in item:
                raise ValueError("Missing judge_evaluation.")

            for metric in self.METRIC_KEYS:
                if metric not in item["judge_evaluation"]:
                    raise ValueError(f"Missing metric: {metric}")

        answerable = [
            item for item in details
            if item["answerable"] is True
        ]

        unanswerable = [
            item for item in details
            if item["answerable"] is False
        ]

        def calculate_average(items, metric):

            if not items:
                return None

            scores = [
                item["judge_evaluation"][metric]["score"]
                for item in items
            ]

            return round(mean(scores), 4)

        overall_scores = {
            metric: calculate_average(details, metric)
            for metric in self.METRIC_KEYS
        }

        answerable_scores = {
            metric: calculate_average(answerable, metric)
            for metric in self.METRIC_KEYS
        }

        unanswerable_scores = {
            metric: calculate_average(unanswerable, metric)
            for metric in self.METRIC_KEYS
        }

        return {
            "total_questions": len(details),
            "answerable_questions": len(answerable),
            "unanswerable_questions": len(unanswerable),
            "overall": overall_scores,
            "answerable": answerable_scores,
            "unanswerable": unanswerable_scores
        }
