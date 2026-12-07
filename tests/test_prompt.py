
import pytest

from src.generation.prompt import (
    SYSTEM_PROMPT,
    build_prompt
)


def test_build_prompt():

    prompt = build_prompt(
        question="How do I configure a firewall?",
        context="A firewall controls network traffic."
    )

    assert "How do I configure a firewall?" in prompt
    assert "A firewall controls network traffic." in prompt
    assert "Context:" in prompt
    assert "Question:" in prompt
    assert "Answer:" in prompt


def test_empty_question():

    with pytest.raises(ValueError):
        build_prompt("", "Some context")


def test_whitespace_question():

    with pytest.raises(ValueError):
        build_prompt("   ", "Some context")


def test_empty_context():

    prompt = build_prompt(
        "What is a firewall?",
        ""
    )

    assert "No relevant context was retrieved." in prompt


def test_invalid_context():

    with pytest.raises(TypeError):
        build_prompt("What is a firewall?", None)


def test_system_prompt():

    assert "Do not invent facts" in SYSTEM_PROMPT
    assert "provided context" in SYSTEM_PROMPT
