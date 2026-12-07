
import pytest

from src.generation.rag_pipeline import RAGPipeline


class FakeRetriever:

    def __init__(self, results):
        self.results = results
        self.last_request = None

    def retrieve(
        self,
        query,
        top_k,
        category=None,
        min_similarity=None
    ):
        self.last_request = {
            "query": query,
            "top_k": top_k,
            "category": category,
            "min_similarity": min_similarity
        }

        return self.results


class FakeLLMClient:

    def __init__(self):
        self.last_request = None

    def generate(self, system_prompt, user_prompt):
        self.last_request = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt
        }

        return "A firewall controls network traffic."


def sample_chunks():
    return [
        {
            "chunk_id": "chunk_001",
            "text": "A firewall filters incoming and outgoing traffic.",
            "metadata": {
                "source": "network_guide.txt",
                "page": None
            },
            "similarity": 0.89
        }
    ]


def test_ask_returns_answer_and_sources():

    retriever = FakeRetriever(sample_chunks())
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    result = pipeline.ask("What is a firewall?")

    assert result["answer"] == (
        "A firewall controls network traffic."
    )

    assert result["retrieved_chunks"] == 1
    assert len(result["sources"]) == 1

    assert result["sources"][0]["source"] == (
        "network_guide.txt"
    )


def test_ask_sends_question_to_retriever():

    retriever = FakeRetriever(sample_chunks())
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    pipeline.ask(
        question="What is a firewall?",
        top_k=5,
        category="network"
    )

    assert retriever.last_request == {
        "query": "What is a firewall?",
        "top_k": 5,
        "category": "network",
        "min_similarity": None
    }


def test_ask_passes_similarity_threshold():

    retriever = FakeRetriever(sample_chunks())
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    pipeline.ask(
        question="What is a firewall?",
        min_similarity=0.80
    )

    assert retriever.last_request["min_similarity"] == 0.80


def test_empty_retrieval_does_not_call_llm():

    retriever = FakeRetriever([])
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    result = pipeline.ask("What is a firewall?")

    assert result["retrieved_chunks"] == 0
    assert result["sources"] == []

    assert "enough relevant information" in (
        result["answer"]
    )

    assert llm_client.last_request is None


def test_threshold_empty_retrieval_does_not_call_llm():

    retriever = FakeRetriever([])
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    result = pipeline.ask(
        question="What is quantum computing?",
        min_similarity=0.80
    )

    assert result["retrieved_chunks"] == 0
    assert result["sources"] == []
    assert llm_client.last_request is None

    assert "enough relevant information" in (
        result["answer"]
    )


def test_empty_question():

    pipeline = RAGPipeline(
        FakeRetriever(sample_chunks()),
        FakeLLMClient()
    )

    with pytest.raises(ValueError):
        pipeline.ask("")


def test_invalid_top_k():

    pipeline = RAGPipeline(
        FakeRetriever(sample_chunks()),
        FakeLLMClient()
    )

    with pytest.raises(ValueError):
        pipeline.ask("What is a firewall?", top_k=0)


def test_boolean_top_k_is_invalid():

    pipeline = RAGPipeline(
        FakeRetriever(sample_chunks()),
        FakeLLMClient()
    )

    with pytest.raises(ValueError):
        pipeline.ask("What is a firewall?", top_k=True)


def test_invalid_similarity_threshold():

    pipeline = RAGPipeline(
        FakeRetriever(sample_chunks()),
        FakeLLMClient()
    )

    with pytest.raises(ValueError):
        pipeline.ask(
            "What is a firewall?",
            min_similarity=1.5
        )


def test_boolean_similarity_threshold_is_invalid():

    pipeline = RAGPipeline(
        FakeRetriever(sample_chunks()),
        FakeLLMClient()
    )

    with pytest.raises(ValueError):
        pipeline.ask(
            "What is a firewall?",
            min_similarity=True
        )

def test_ask_returns_context():

    retriever = FakeRetriever(sample_chunks())
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    result = pipeline.ask(
        question="How do I configure a firewall?"
    )

    assert "context" in result
    assert isinstance(result["context"], str)
    assert result["context"].strip() != ""

    assert "A firewall filters incoming and outgoing traffic." in (
        result["context"]
    )


def test_ask_returns_empty_context_when_no_chunks():

    retriever = FakeRetriever([])
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(retriever, llm_client)

    result = pipeline.ask(
        question="Unknown question"
    )

    assert result["context"] == ""
    assert result["retrieved_chunks"] == 0
    assert result["sources"] == []
    assert llm_client.last_request is None