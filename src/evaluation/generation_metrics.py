
def fact_coverage(answered_facts, expected_facts):
    """
    Calculate the proportion of expected facts covered
    by the generated answer.

    This is a simple exact-match baseline.
    """

    if not expected_facts:
        raise ValueError("expected_facts must not be empty")

    if not isinstance(answered_facts, list):
        raise TypeError("answered_facts must be a list")

    if not isinstance(expected_facts, list):
        raise TypeError("expected_facts must be a list")

    answered_set = {
        fact.strip().lower()
        for fact in answered_facts
        if isinstance(fact, str)
    }

    expected_set = {
        fact.strip().lower()
        for fact in expected_facts
        if isinstance(fact, str)
    }

    if not expected_set:
        raise ValueError("expected_facts must contain valid strings")

    matched = answered_set & expected_set

    return len(matched) / len(expected_set)




def source_accuracy(retrieved_sources, expected_sources):

    if not isinstance(retrieved_sources, list):
        raise TypeError("retrieved_sources must be a list")

    if not isinstance(expected_sources, list):
        raise TypeError("expected_sources must be a list")

    if not expected_sources:
        raise ValueError("expected_sources must not be empty")

    # Support both dictionary and string formats
    retrieved_set = set()

    for item in retrieved_sources:

        if isinstance(item, dict):
            source = item.get("source")

        elif isinstance(item, str):
            source = item

        else:
            continue

        if isinstance(source, str) and source.strip():
            retrieved_set.add(source)

    expected_set = {
        source
        for source in expected_sources
        if isinstance(source, str) and source.strip()
    }

    if not expected_set:
        raise ValueError("expected_sources must contain valid strings")

    if not retrieved_set:
        return 0.0

    matched = retrieved_set & expected_set

    return len(matched) / len(retrieved_set)




def abstention_accuracy(answerable, abstained):
    """
    Evaluate whether the system correctly answers
    or abstains based on context availability.
    """

    if not isinstance(answerable, bool):
        raise TypeError("answerable must be a boolean")

    if not isinstance(abstained, bool):
        raise TypeError("abstained must be a boolean")

    # Answerable question should not be rejected.
    if answerable and not abstained:
        return 1.0

    # Unanswerable question should be rejected.
    if not answerable and abstained:
        return 1.0

    return 0.0
