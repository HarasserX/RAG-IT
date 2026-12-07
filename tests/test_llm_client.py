
import pytest
from types import SimpleNamespace

from src.generation.llm import OpenAIClient


class FakeResponses:

    def __init__(self):
        self.last_request = None

    def create(self, **kwargs):

        self.last_request = kwargs

        return SimpleNamespace(
            output_text="  A firewall controls network traffic.  "
        )


class FakeClient:

    def __init__(self):
        self.responses = FakeResponses()


def test_generate_returns_text():

    fake_client = FakeClient()

    llm = OpenAIClient(
        model="test-model",
        client=fake_client
    )

    result = llm.generate(
        system_prompt="You are an IT assistant.",
        user_prompt="What is a firewall?"
    )

    assert result == "A firewall controls network traffic."


def test_generate_sends_correct_parameters():

    fake_client = FakeClient()

    llm = OpenAIClient(
        model="test-model",
        client=fake_client
    )

    llm.generate(
        system_prompt="System instructions",
        user_prompt="User question",
        max_output_tokens=300
    )

    request = fake_client.responses.last_request

    assert request["model"] == "test-model"
    assert request["instructions"] == "System instructions"
    assert request["input"] == "User question"
    assert request["max_output_tokens"] == 300


def test_empty_system_prompt():

    llm = OpenAIClient(client=FakeClient())

    with pytest.raises(ValueError):
        llm.generate(
            system_prompt=" ",
            user_prompt="Hello"
        )


def test_empty_user_prompt():

    llm = OpenAIClient(client=FakeClient())

    with pytest.raises(ValueError):
        llm.generate(
            system_prompt="System",
            user_prompt=""
        )


def test_invalid_max_output_tokens():

    llm = OpenAIClient(client=FakeClient())

    with pytest.raises(ValueError):
        llm.generate(
            system_prompt="System",
            user_prompt="Question",
            max_output_tokens=0
        )


def test_boolean_max_output_tokens_is_invalid():

    llm = OpenAIClient(client=FakeClient())

    with pytest.raises(ValueError):
        llm.generate(
            system_prompt="System",
            user_prompt="Question",
            max_output_tokens=True
        )
