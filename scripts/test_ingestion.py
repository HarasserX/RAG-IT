from pathlib import Path

from src.ingestion.loader import load_document
from src.ingestion.cleaner import clean_text
from src.ingestion.chunker import chunk_pages


def main():
    document_dir = Path("data/documents")

    for file_path in document_dir.iterdir():
        if file_path.suffix.lower() not in {".pdf", ".txt"}:
            continue

        print(f"\nProcessing: {file_path.name}")

        # 1. Load
        records = load_document(file_path)

        # 2. Clean
        for record in records:
            record["text"] = clean_text(record["text"])

        # 3. Chunk
        chunks = chunk_pages(
            records,
            chunk_size=300,
            overlap=50
        )

        print(f"Pages/Records: {len(records)}")
        print(f"Chunks: {len(chunks)}")

        if chunks:
            print("\nFirst chunk:")
            print(chunks[0]["text"][:500])
            print("\nMetadata:")
            print(chunks[0]["metadata"])


if __name__ == "__main__":
    main()