# IT Knowledge Intelligence — RAG System

An evaluation-driven Retrieval-Augmented Generation (RAG) system for querying IT technical documentation.

This project implements an end-to-end RAG pipeline with document ingestion, text preprocessing, token-aware chunking, local semantic embeddings, vector search, and LLM-based answer generation.

Beyond basic RAG implementation, the project includes retrieval experiments, generation evaluation, and LLM-as-a-Judge to analyze system performance and answer quality.

## Key Features

- **Document Ingestion:** Load PDF and TXT technical documents.
- **Text Preprocessing:** Normalize and clean extracted text while preserving technical information such as commands, IP addresses, and file paths.
- **Token-aware Chunking:** Split documents using token-based chunking with configurable overlap.
- **Local Embeddings:** Generate semantic embeddings using `intfloat/multilingual-e5-small`.
- **Vector Database:** Store and retrieve embeddings using ChromaDB with cosine distance.
- **Semantic Retrieval:** Support top-K retrieval, category filtering, and similarity thresholds.
- **Grounded Generation:** Generate context-based answers using the OpenAI API.
- **Source Attribution:** Include document and chunk metadata in retrieved sources.
- **Abstention:** Return a fallback response when no sufficiently relevant context is retrieved.
- **Evaluation Framework:** Evaluate retrieval, generation, and answer quality using multiple metrics.
- **Unit Testing:** Automated tests covering ingestion, retrieval, generation, and evaluation components.

## Architecture

```text
                  IT Documents
                  (PDF / TXT)
                       |
                       v
               Document Loader
                       |
                       v
                Text Cleaner
                       |
                       v
                Text Chunker
              (300 tokens / 50 overlap)
                       |
                       v
               Embedding Engine
        (multilingual-e5-small)
                       |
                       v
                 ChromaDB
                       |
                       |
User Question ---------+
       |
       v
  Query Embedding
       |
       v
  Semantic Retrieval
  (Top-K / Similarity Threshold)
       |
       v
  Retrieved Context
       |
       v
  Prompt Construction
       |
       v
   OpenAI LLM
       |
       v
 Grounded Answer
 + Source Attribution
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Document Processing | PyMuPDF |
| Text Processing | Regular Expressions, Unicode Normalization |
| Tokenization | tiktoken |
| Embedding Model | intfloat/multilingual-e5-small |
| Vector Database | ChromaDB |
| Similarity Search | Cosine Distance |
| LLM | OpenAI API |
| Testing | pytest |
| Data Format | JSON, TXT, PDF |

## Project Structure

```text
it-knowledge-rag/
├── data/
│   ├── documents/
│   │   ├── database_guide.txt
│   │   ├── linux_guide.txt
│   │   ├── network_guide.txt
│   │   └── windows_server_guide.txt
│   └── evaluation/
│       ├── retrieval_dataset.json
│       ├── generation_dataset.json
│       ├── final_report.json
│       └── ...
│
├── experiments/
│   └── threshold_experiment.md
│
├── scripts/
│   ├── build_index.py
│   ├── ask_question.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_generation.py
│   ├── evaluate_with_judge.py
│   └── ...
│
├── src/
│   ├── embeddings/
│   ├── evaluation/
│   ├── generation/
│   ├── ingestion/
│   ├── retrieval/
│   └── vector_store/
│
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### Requirements

- Python 3.11
- Git
- OpenAI API key for LLM-based generation and judge evaluation

Local document processing, embeddings, and vector retrieval do not require an OpenAI API key.

### 1. Clone the repository

```bash
git clone https://github.com/HarasserX/RAG-IT.git
cd RAG-IT
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file:

```powershell
Copy-Item .env.example .env
```

Add your own API key:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
LLM_MODEL=gpt-4o-mini
```

Never commit your `.env` file or expose API credentials.

## Usage

### 1. Build the Knowledge Base

```bash
python -m scripts.build_index
```

This process:

1. Loads PDF and TXT documents from `data/documents/`.
2. Cleans and preprocesses extracted text.
3. Splits documents into overlapping chunks.
4. Generates local embeddings.
5. Stores vectors and metadata in ChromaDB.

**Note:** The index-building script resets and rebuilds the existing vector database.

### 2. Ask a Question

```bash
python -m scripts.ask_question
```

The system retrieves relevant document chunks, constructs a context-grounded prompt, and generates an answer using the configured OpenAI model.

### 3. Run Unit Tests

```bash
pytest -v
```

The test suite covers core components, including:

- Document cleaning and chunking
- Embedding and retrieval
- Prompt construction
- LLM client behavior
- RAG pipeline
- Evaluation metrics

## Evaluation

The project uses a controlled evaluation dataset containing:

| Dataset | Questions |
|---|---:|
| Answerable | 13 |
| Unanswerable | 2 |
| **Total** | **15** |

### Retrieval Evaluation

The retrieval system was evaluated using Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and unanswerable retrieval rate.

Selected configuration:

| Parameter | Value |
|---|---:|
| Top-K | 3 |
| Similarity Threshold | 0.825 |

Results:

| Metric | Score |
|---|---:|
| Precision@3 | 0.3590 |
| Recall@3 | 0.9231 |
| MRR | 1.0000 |
| Unanswerable Retrieval Rate | 0.0000 |

### Threshold Experiment

Multiple similarity thresholds were tested to examine the trade-off between retrieval coverage and irrelevant context.

The selected threshold of 0.825 achieved:

- Zero retrievals for the two unanswerable test questions.
- Recall@3 of 0.9231.
- MRR of 1.0000.

The threshold is a provisional configuration based on a small controlled dataset, not a universally optimal value.

### Generation Evaluation

Generation quality was examined using:

| Metric | Score |
|---|---:|
| Fact Coverage (Exact Match) | 0.1218 |
| Source Precision | 1.0000 |
| Abstention Accuracy | 1.0000 |

Exact-match fact coverage is a strict lexical metric and may underestimate semantically correct answers.

Source precision measures document-level source matching rather than individual chunk relevance.

### LLM-as-a-Judge

An LLM-based evaluator was used to assess generated answers across four dimensions.

| Metric | Score |
|---|---:|
| Faithfulness | 1.0000 |
| Answer Relevance | 1.0000 |
| Answer Correctness | 0.9333 |
| Abstention | 1.0000 |

These scores represent model-based judgments, not human-verified ground truth.

## Limitations

- The evaluation dataset is small and may not represent real-world IT documentation.
- Retrieval and generation metrics may vary with document content and model behavior.
- Similarity thresholds require further validation on larger datasets.
- LLM-as-a-Judge may introduce model bias.
- The current system uses a basic semantic retrieval pipeline and does not yet implement advanced techniques such as hybrid search, reranking, or query rewriting.
- Generated answers should be verified against official vendor documentation before operational use.

## Future Improvements

- Expand the evaluation dataset with more diverse IT questions.
- Implement hybrid search combining dense and sparse retrieval.
- Add a cross-encoder reranker.
- Experiment with alternative chunking strategies.
- Improve answer evaluation with human-reviewed references.
- Add retrieval and generation performance monitoring.
- Explore query rewriting and multi-query retrieval.

## Disclaimer

This project is an educational and portfolio prototype. The included IT documents are simplified reference materials and should not be treated as authoritative operational instructions.

Always validate production IT procedures against official vendor documentation.