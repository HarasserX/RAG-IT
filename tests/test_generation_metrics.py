
import pytest

from src.evaluation.generation_metrics import (
    fact_coverage,
    source_accuracy,
    abstention_accuracy
)


def test_fact_coverage_full_match():
    answered = ["DNS translates domain names into IP addresses"]
    expected = ["DNS translates domain names into IP addresses"]

    assert fact_coverage(answered, expected) == 1.0


def test_fact_coverage_partial_match():
    answered = ["fact_1", "fact_2"]
    expected = ["fact_1", "fact_2", "fact_3", "fact_4"]

    assert fact_coverage(answered, expected) == 0.5


def test_fact_coverage_no_match():
    answered = ["fact_x"]
    expected = ["fact_1", "fact_2"]

    assert fact_coverage(answered, expected) == 0.0


def test_fact_coverage_case_insensitive():
    answered = ["DNS"]
    expected = ["dns"]

    assert fact_coverage(answered, expected) == 1.0


def test_fact_coverage_empty_expected():
    with pytest.raises(ValueError):
        fact_coverage(["fact_1"], [])


def test_fact_coverage_invalid_type():
    with pytest.raises(TypeError):
        fact_coverage("fact_1", ["fact_1"])


def test_source_accuracy_full_match():
    retrieved = ["network_guide.txt"]
    expected = ["network_guide.txt"]

    assert source_accuracy(retrieved, expected) == 1.0


def test_source_accuracy_partial_match():
    retrieved = ["network_guide.txt", "linux_guide.txt"]
    expected = ["network_guide.txt"]

    assert source_accuracy(retrieved, expected) == 0.5


def test_source_accuracy_no_retrieved_sources():
    assert source_accuracy(
        [],
        ["network_guide.txt"]
    ) == 0.0


def test_source_accuracy_empty_expected():
    with pytest.raises(ValueError):
        source_accuracy(["network_guide.txt"], [])


def test_abstention_correct_answer():
    assert abstention_accuracy(True, False) == 1.0


def test_abstention_wrongly_rejected():
    assert abstention_accuracy(True, True) == 0.0


def test_abstention_correctly_rejected():
    assert abstention_accuracy(False, True) == 1.0


def test_abstention_wrongly_answered():
    assert abstention_accuracy(False, False) == 0.0


def test_abstention_invalid_type():
    with pytest.raises(TypeError):
        abstention_accuracy(1, False)
