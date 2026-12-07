# IT Knowledge Intelligence — RAG System

An evaluation-driven Retrieval-Augmented Generation (RAG) prototype for IT technical documentation.

## Goals
- Ingest PDF and TXT documents
- Clean and chunk text while preserving source metadata
- Generate local embeddings with `BAAI/bge-small-en-v1.5`
- Store and retrieve vectors with ChromaDB
- Generate context-grounded answers with source citations
- Evaluate retrieval using Recall@K and MRR, then inspect answer quality

## Requirements
- Python 3.11
- Windows, macOS, or Linux
- An LLM API key for the generation phase (not required for local embedding/retrieval)

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

## Data
Place source documents in `data/documents/`. The starter pack includes four small TXT documents. Evaluation questions and retrieval ground truth are in `data/evaluation/questions.json`.

## Project status
Phase 1: project scaffold and dataset.
Next: implement document loading, cleaning, and token-aware chunking.

## Evaluation notes
The evaluation set contains 20 questions: 16 answerable questions with source-document ground truth and 4 deliberately unanswerable questions. For retrieval metrics, use the `relevant_doc_ids` field. For answer evaluation, compare generated answers against `reference_answer` and require abstention for unanswerable questions.

## Important
The included documents and evaluation questions are a small controlled prototype dataset, not authoritative operational guidance. Validate any production IT procedure against official vendor documentation.
