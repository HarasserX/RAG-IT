
import os

from dotenv import load_dotenv
from openai import OpenAI


class OpenAIClient:

    def __init__(self, model=None, client=None):

        load_dotenv()

        self.model = (
            model
            or os.getenv("OPENAI_MODEL", "gpt-6.2-astra")
        )

        # Allow dependency injection for testing
        if client is not None:
            self.client = client

        else:
            api_key = os.getenv("OPENAI_API_KEY")

            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is not configured."
                )

            self.client = OpenAI(
                api_key=api_key
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: int = 500
    ) -> str:

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must not be empty")

        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must not be empty")

        if (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens < 16
        ):
            raise ValueError(
                "max_output_tokens must be an integer >= 16"
            )

        response = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            max_output_tokens=max_output_tokens
        )

        return response.output_text.strip()
